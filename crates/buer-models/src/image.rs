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

/// Handle `{"op":"image", "prompt":…, "model"?, "width"?, "height"?, "steps"?, "seed"?,
/// "negative"?, "out"?, "timeout_secs"?}`.
pub fn generate(sched: &Arc<Scheduler>, cfg: &ModelsConfig, home: &Path, req: &Value) -> Result<Value> {
    let prompt = req["prompt"].as_str().filter(|p| !p.trim().is_empty()).context("prompt is required")?;
    let enabled = sched.of_kind("image");
    let name = match req["model"].as_str() {
        Some(m) => {
            if !enabled.iter().any(|e| e == m) {
                bail!("`{m}` is not an enabled image model (enabled: {})", if enabled.is_empty() { "none".into() } else { enabled.join(", ") });
            }
            m.to_string()
        }
        None => enabled.first().cloned().with_context(|| format!("no image model is enabled; set one up in {}", home.join("models.json").display()))?,
    };
    let entry = cfg.entry(&name).context("model missing from models.json")?;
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
    let lease = sched.acquire(&name, Duration::from_secs(num("timeout_secs", 1800)))?;
    let waited = t.elapsed();
    let mut result = json!({"model": name});
    match &entry.backend {
        BackendConfig::Command { cmd, env, cwd } => {
            let args = fill(cmd, &vars);
            let log = home.join("logs").join(format!("{name}.log"));
            let peak = run_job(&args, env, cwd.as_deref(), &log, Duration::from_secs(num("job_timeout_secs", 3600)))?;
            result["peak_mb"] = json!(peak / MB);
            if peak > entry.policy.cost_mb * MB + entry.policy.cost_mb * MB / 10 {
                let msg = format!("{name} peaked at {} MB, above its cost_mb {}: raise cost_mb in models.json", peak / MB, entry.policy.cost_mb);
                sched.record(msg.clone());
                result["warning"] = json!(msg);
            }
        }
        BackendConfig::Server { .. } => {
            let ep = lease.endpoint().context("image server has no endpoint")?.trim_end_matches('/').to_string();
            let body = json!({
                "prompt": prompt, "negative_prompt": vars[1].1, "width": num("width", 1024), "height": num("height", 1024),
                "steps": num("steps", 20), "seed": vars[6].1.parse::<u64>().unwrap_or(0), "out": out,
            });
            let agent = ureq::AgentBuilder::new().timeout_read(Duration::from_secs(num("job_timeout_secs", 3600))).build();
            let v: Value = agent.post(&format!("{ep}/generate")).send_json(body).with_context(|| format!("POST {ep}/generate"))?.into_json()?;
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

/// Run a job in its own process group, sampling the group's memory; returns the peak.
fn run_job(args: &[String], env: &std::collections::BTreeMap<String, String>, cwd: Option<&Path>, log: &Path, timeout: Duration) -> Result<u64> {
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
        if t.elapsed() > timeout {
            let _ = Command::new("kill").args(["-KILL", &format!("-{pg}")]).status();
            let _ = child.wait();
            bail!("{prog} ran longer than {} s and was stopped", timeout.as_secs());
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}
