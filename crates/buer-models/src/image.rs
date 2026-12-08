//! Image generation under the scheduler.
//!
//! Two ways to plug in a model (Qwen-Image, Krea, FLUX …), set in `models.json`:
//! - `command`: a CLI run once per image, e.g. mflux. `{prompt} {negative} {out} {width}
//!   {height} {steps} {seed}` in its arguments are filled in. The memory is reserved while
//!   it runs and the job's peak memory is measured, so `cost_mb` can be set from real runs.
//! - `server`: a local HTTP server Buer starts on demand and stops when idle or when memory
//!   is needed. Buer POSTs `{endpoint}/generate` with JSON `{prompt, negative_prompt, width,
//!   height, steps, seed, out}` and expects JSON back with either `path` (a file it wrote,
//!   ideally `out`) or `image` (base64 PNG).

use crate::backends::group_pids;
use crate::config::{fill, BackendConfig, ModelsConfig};
use crate::mem::{self, MB};
use crate::sched::Scheduler;
use anyhow::{bail, Context, Result};
use base64::Engine;
use serde_json::{json, Value};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Whether a model can edit images: Buer's Qwen-Image 2.1 engine (`buer-image serve --model
/// qwen-image`).
pub fn edits_images(e: &crate::config::ModelEntry) -> bool {
    match &e.backend {
        BackendConfig::Server { cmd, .. } => cmd.iter().any(|a| a == "qwen-image"),
        _ => false,
    }
}

/// The request's condition images, as absolute paths that exist.
fn condition_images(req: &Value) -> Result<Vec<PathBuf>> {
    let Some(list) = req["images"].as_array() else { return Ok(vec![]) };
    let mut out = vec![];
    for v in list {
        let p = v.as_str().context("images: a list of file paths")?;
        let p = PathBuf::from(p.strip_prefix("~/").map(|r| format!("{}/{r}", std::env::var("HOME").unwrap_or_default())).unwrap_or_else(|| p.to_string()));
        let p = std::fs::canonicalize(&p).with_context(|| format!("condition image {} not found", p.display()))?;
        out.push(p);
    }
    if out.len() > 4 {
        bail!("at most 4 condition images");
    }
    Ok(out)
}

/// Handle `{"op":"image", "prompt":…, "model"?, "width"?, "height"?, "steps"?, "seed"?,
/// "negative"?, "out"?, "images"?, "timeout_secs"?, "job"?}`. `images` (file paths) makes it an
/// edit: the prompt is applied to those images by a model that can edit (Qwen-Image 2.1), and
/// without a size the output takes the last image's aspect ratio. With `job`, the job's progress can be read
/// meanwhile with `{"op":"job","id":job}` (see [`progress_line`]).
pub fn generate(sched: &Arc<Scheduler>, cfg: &ModelsConfig, home: &Path, req: &Value, cancel: &crate::server::Cancel) -> Result<Value> {
    let prompt = req["prompt"].as_str().filter(|p| !p.trim().is_empty()).context("prompt is required")?;
    let images = condition_images(req)?;
    let enabled = sched.of_kind("image");
    let name = match req["model"].as_str() {
        Some(m) => {
            if !enabled.iter().any(|e| e == m) {
                bail!("`{m}` is not an enabled image model (enabled: {})", if enabled.is_empty() { "none".into() } else { enabled.join(", ") });
            }
            m.to_string()
        }
        None if !images.is_empty() => enabled.iter().find(|e| cfg.entry(e).is_some_and(edits_images)).cloned().context("editing images needs Qwen-Image 2.1 (qwen-image), which is not enabled")?,
        None => enabled.first().cloned().with_context(|| format!("no image model is enabled; set one up in {}", home.join("models.json").display()))?,
    };
    let entry = cfg.entry(&name).context("model missing from models.json")?;
    if !images.is_empty() && !edits_images(entry) {
        bail!("`{name}` cannot edit images; use qwen-image");
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let out = match req["out"].as_str() {
        Some(p) => PathBuf::from(p),
        None => home.join("images").join(format!("{}-{name}.png", now.as_secs())),
    };
    if let Some(d) = out.parent() {
        std::fs::create_dir_all(d)?;
    }
    let num = |k: &str, d: u64| req[k].as_u64().unwrap_or(d);
    let vars = [
        ("prompt", prompt.to_string()),
        ("negative", req["negative"].as_str().unwrap_or("").to_string()),
        ("out", out.display().to_string()),
        ("width", num("width", 1024).to_string()),
        ("height", num("height", 1024).to_string()),
        ("steps", num("steps", 20).to_string()),
        ("seed", num("seed", now.subsec_nanos() as u64 % 1_000_000_007).to_string()),
    ];

    let t = Instant::now();
    let _progress = req["job"].as_str().map(|id| Watch::start(sched.clone(), id, &name, &entry.backend, num("steps", 0)));
    let lease = sched.acquire_cancellable(&name, Duration::from_secs(num("timeout_secs", 1800)), Some(cancel))?;
    let waited = t.elapsed();
    let seed: u64 = vars[6].1.parse().unwrap_or(0);
    let mut result = json!({"model": name, "prompt": prompt, "seed": seed, "width": num("width", 1024), "height": num("height", 1024)});
    if !images.is_empty() {
        result["images"] = json!(images);
    }
    if let Some(n) = req["negative"].as_str().filter(|n| !n.trim().is_empty()) {
        result["negative"] = json!(n);
    }
    match &entry.backend {
        BackendConfig::Command { cmd, env, cwd } => {
            if !images.is_empty() {
                bail!("`{name}` is a command-line image model; it cannot take condition images");
            }
            let args = fill(cmd, &vars);
            let log = home.join("logs").join(format!("{name}.log"));
            let peak = run_job(&args, env, cwd.as_deref(), &log, Duration::from_secs(num("job_timeout_secs", 3600)), cancel)?;
            result["peak_mb"] = json!(peak / MB);
            if peak > entry.policy.cost_mb * MB + entry.policy.cost_mb * MB / 10 {
                let msg = format!("{name} peaked at {} MB, above its cost_mb {}: raise cost_mb in models.json", peak / MB, entry.policy.cost_mb);
                sched.record(msg.clone());
                result["warning"] = json!(msg);
            }
        }
        BackendConfig::Server { .. } => {
            let ep = lease.endpoint().context("image server has no endpoint")?.trim_end_matches('/').to_string();
            let mut body = json!({
                "prompt": prompt, "negative_prompt": vars[1].1, "width": num("width", 1024), "height": num("height", 1024),
                "steps": num("steps", 20), "seed": vars[6].1.parse::<u64>().unwrap_or(0), "out": out,
            });
            if !images.is_empty() {
                body["images"] = json!(images);
                // without a size the server sizes the output from the last image
                for k in ["width", "height"] {
                    if req[k].as_u64().is_none() {
                        body.as_object_mut().unwrap().remove(k);
                    }
                }
            }
            let agent = ureq::AgentBuilder::new().timeout_read(Duration::from_secs(num("job_timeout_secs", 3600))).build();
            let (a2, url) = (agent.clone(), format!("{ep}/generate"));
            let h = std::thread::spawn(move || -> Result<Value> { Ok(a2.post(&url).send_json(body).with_context(|| format!("POST {url}"))?.into_json()?) });
            while !h.is_finished() {
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    // Stop the image at its next step; the server answers /generate with an error.
                    let _ = agent.post(&format!("{ep}/cancel")).timeout(Duration::from_secs(5)).call();
                    let _ = h.join();
                    sched.record(format!("cancelled an image on {name}: the client went away"));
                    bail!("cancelled: the client went away");
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            let v = h.join().map_err(|_| anyhow::anyhow!("the image request thread panicked"))??;
            // What the server actually used (it rounds sizes and picks its default steps).
            for k in ["width", "height", "steps"] {
                if let Some(x) = v[k].as_u64() {
                    result[k] = json!(x);
                }
            }
            if let Some(b) = v["image"].as_str() {
                let b = b.split_once("base64,").map(|x| x.1).unwrap_or(b);
                std::fs::write(&out, base64::engine::general_purpose::STANDARD.decode(b.trim())?)?;
            } else if let Some(p) = v["path"].as_str() {
                if Path::new(p) != out {
                    std::fs::copy(p, &out).with_context(|| format!("copy {p}"))?;
                }
            } else {
                bail!("image server answered without `image` or `path`: {}", v.to_string().chars().take(300).collect::<String>());
            }
        }
        other => bail!("`{name}` cannot generate images (backend {other:?})"),
    }
    drop(lease);
    let size = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    if size == 0 {
        bail!("`{name}` finished but wrote no image at {}", out.display());
    }
    result["path"] = json!(out);
    result["seconds"] = json!(((t.elapsed() - waited).as_secs_f64() * 10.0).round() / 10.0);
    result["waited_seconds"] = json!((waited.as_secs_f64() * 10.0).round() / 10.0);
    Ok(result)
}

/// Keeps a job's progress in the scheduler while it runs: what an image server reports at
/// `{endpoint}/progress`, or just the phase and elapsed time.
struct Watch {
    stop: Arc<std::sync::atomic::AtomicBool>,
    sched: Arc<Scheduler>,
    id: String,
}

impl Watch {
    fn start(sched: Arc<Scheduler>, id: &str, model: &str, backend: &BackendConfig, steps: u64) -> Watch {
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let url = match backend {
            BackendConfig::Server { endpoint, health_url, .. } => {
                let base = endpoint.clone().unwrap_or_else(|| health_url.rsplit_once('/').map(|x| x.0.to_string()).unwrap_or_default());
                Some(format!("{}/progress", base.trim_end_matches('/')))
            }
            _ => None,
        };
        let (s2, stop2, id2, model) = (sched.clone(), stop.clone(), id.to_string(), model.to_string());
        sched.set_job(id, json!({"model": model, "phase": "waiting", "elapsed": 0.0}));
        std::thread::spawn(move || {
            let t = Instant::now();
            let agent = ureq::AgentBuilder::new().timeout(Duration::from_millis(800)).build();
            let mut ran = false;
            while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
                let reported = url.as_ref().and_then(|u| agent.get(u).call().ok()?.into_json::<Value>().ok());
                let state = s2.status()["models"].as_array().and_then(|m| m.iter().find(|e| e["name"] == model.as_str()).map(|e| e["state"].as_str().unwrap_or("").to_string())).unwrap_or_default();
                let mut v = match reported {
                    Some(v) if v["phase"] != "idle" || ran => {
                        ran |= v["phase"] != "loading";
                        v
                    }
                    _ => json!({"phase": if state == "loaded" { if url.is_some() { "sending" } else { "running" } } else if state == "loading" { "starting" } else { "waiting" }, "steps": steps}),
                };
                v["model"] = json!(model);
                v["job_elapsed"] = json!((t.elapsed().as_secs_f64() * 10.0).round() / 10.0);
                if !stop2.load(std::sync::atomic::Ordering::Relaxed) {
                    s2.set_job(&id2, v);
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        });
        Watch { stop, sched, id: id.to_string() }
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.sched.end_job(&self.id);
    }
}

/// Send an image request to modeld and call `on_progress` with the job's progress record
/// about twice a second until it finishes. When `stop()` turns true, hang up: modeld cancels
/// the job, and this returns an error.
pub fn generate_watched(home: &Path, mut req: Value, on_progress: &mut dyn FnMut(&Value), stop: &dyn Fn() -> bool) -> Result<Value> {
    use crate::server::Client;
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let id = format!("{}-{}", std::process::id(), now.as_nanos() % 1_000_000_000_000);
    req["job"] = json!(id);
    let mut c = Client::connect(home).context("modeld is not running (`buer models serve`, or `buer daemon`)")?;
    let hangup = c.hangup_handle()?;
    let h = std::thread::spawn(move || c.call(req));
    let mut poll = Client::connect(home);
    let mut tick = 0u32;
    while !h.is_finished() {
        std::thread::sleep(Duration::from_millis(100));
        if stop() {
            let _ = hangup.shutdown(std::net::Shutdown::Both);
            let _ = h.join();
            bail!("image generation stopped");
        }
        tick += 1;
        if tick % 5 != 0 {
            continue;
        }
        if let Some(Ok(v)) = poll.as_mut().map(|c| c.call(json!({"op": "job", "id": id}))) {
            if !v.is_null() && !h.is_finished() {
                on_progress(&v);
            }
        }
    }
    h.join().map_err(|_| anyhow::anyhow!("the image request thread panicked"))?
}

/// One line for a job's progress record, e.g. `qwen-image · step 12/40 · 21 s · about 49 s left`.
pub fn progress_line(v: &Value) -> String {
    let model = v["model"].as_str().unwrap_or("image");
    let secs = |x: &Value| x.as_f64().map(|s| s.round() as u64);
    let left = secs(&v["eta"]).map(|s| format!(" · about {} left", dur(s))).unwrap_or_default();
    let total = secs(&v["job_elapsed"]).map(|s| format!(" · {}", dur(s))).unwrap_or_default();
    let (step, steps) = (v["step"].as_u64().unwrap_or(0), v["steps"].as_u64().unwrap_or(0));
    let what = match v["phase"].as_str().unwrap_or("") {
        "waiting" => "waiting for memory".to_string(),
        "starting" => "starting the model server".to_string(),
        "loading" => match (v["part"].as_str(), v["done"].as_u64(), v["of"].as_u64()) {
            (Some(p), Some(d), Some(n)) if n > 0 => format!("loading the {p} {d}/{n}"),
            (Some(p), ..) => format!("loading the {p}"),
            _ => "loading weights".to_string(),
        },
        "sending" => "sending the prompt".to_string(),
        "text" => "reading the prompt".to_string(),
        "denoise" => format!("step {step}/{steps}"),
        "decode" => "decoding the image".to_string(),
        "running" => "generating".to_string(),
        other => other.to_string(),
    };
    format!("{model} · {what}{total}{left}")
}

/// `49 s`, `2 min 05 s`.
pub fn dur(s: u64) -> String {
    if s < 60 {
        format!("{s} s")
    } else {
        format!("{} min {:02} s", s / 60, s % 60)
    }
}

/// Run a job in its own process group, sampling the group's memory; returns the peak.
fn run_job(args: &[String], env: &std::collections::BTreeMap<String, String>, cwd: Option<&Path>, log: &Path, timeout: Duration, cancel: &crate::server::Cancel) -> Result<u64> {
    let (prog, rest) = args.split_first().context("empty command")?;
    if let Some(d) = log.parent() {
        std::fs::create_dir_all(d)?;
    }
    let f = std::fs::OpenOptions::new().create(true).append(true).open(log)?;
    let mut c = Command::new(prog);
    if let Some(d) = cwd {
        c.current_dir(d);
    }
    let mut child = c
        .args(rest)
        .envs(env)
        .stdin(Stdio::null())
        .stdout(f.try_clone()?)
        .stderr(f)
        .process_group(0)
        .spawn()
        .with_context(|| format!("start {prog}"))?;
    let pg = child.id() as i32;
    let t = Instant::now();
    let mut peak = 0u64;
    let mut tick = 0u32;
    loop {
        if let Some(st) = child.try_wait()? {
            if !st.success() {
                let tail: String = std::fs::read_to_string(log).unwrap_or_default().lines().rev().take(8).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
                bail!("{prog} failed ({st}); last lines of {}:\n{tail}", log.display());
            }
            return Ok(peak);
        }
        // The child alone every 100 ms; its whole group (workers) every second.
        let now = if tick % 10 == 0 { group_pids(pg).iter().filter_map(|p| mem::usage(*p)).sum() } else { mem::usage(pg).unwrap_or(0) };
        peak = peak.max(now);
        tick += 1;
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            let _ = Command::new("kill").args(["-TERM", &format!("-{pg}")]).status();
            let _ = child.wait();
            bail!("cancelled: the client went away");
        }
        if t.elapsed() > timeout {
            let _ = Command::new("kill").args(["-KILL", &format!("-{pg}")]).status();
            let _ = child.wait();
            bail!("{prog} ran longer than {} s and was stopped", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_lines() {
        let v = json!({"model": "qwen-image", "phase": "denoise", "step": 12, "steps": 40, "eta": 49.4, "job_elapsed": 21.0});
        assert_eq!(progress_line(&v), "qwen-image · step 12/40 · 21 s · about 49 s left");
        let v = json!({"model": "krea2", "phase": "loading", "part": "transformer", "done": 3, "of": 28, "job_elapsed": 75.0});
        assert_eq!(progress_line(&v), "krea2 · loading the transformer 3/28 · 1 min 15 s");
        assert_eq!(progress_line(&json!({"model": "m", "phase": "waiting"})), "m · waiting for memory");
    }
}
