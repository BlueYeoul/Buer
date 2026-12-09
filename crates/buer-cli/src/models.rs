//! `buer models`: the model scheduler (modeld) and its configuration, `~/.buer/models.json`.
//!
//! modeld keeps every model Buer uses within one memory budget: it loads a model when a
//! request needs it, unloads idle ones (least recently used, lowest priority first) to make
//! room, frees models left idle too long, and backs off when the system runs low on memory.

use crate::voice::Voice;
use anyhow::{bail, Context, Result};
use buer_agent::config::Config;
use buer_models::backends::InProcess;
use buer_models::config::{BackendConfig, ModelsConfig};
use buer_models::server::{self, Client, Handler};
use buer_models::{mem, Backend, Scheduler};
use buer_voice::wav;
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub const HELP: &str = "buer models — keep Buer's models within a memory budget

  buer models                  status: budget, memory in use, each model's state and size
  buer models serve            run the scheduler (`buer daemon` also runs it)
  buer models preload NAME     load a model now
  buer models unload NAME      free a model now
  buer models image \"PROMPT\" [--image IN.png ...] [--model M] [--out F.png] [--width W --height H --steps N --seed S]
                               (--image: edit that image with the prompt; Qwen-Image 2.1)
  buer models enable NAME | disable NAME
  buer models manage NAME      let Buer stop and restart a model you started by hand
                               (takes its exact command line from the running process)
  buer models prepare-qwen    prepare the installed Qwen expert format chosen for this Mac
  buer models budget GB|auto   memory the models may use together
  buer models path             print the path of models.json (edit it to add models)

Model types in models.json: builtin (voice engines), lfm (LFM3-VL/d1 daemon), server (a
process Buer starts and stops; HTTP health check), external (counted, never stopped),
command (an image CLI run per job; {prompt} {out} {width} {height} {steps} {seed} are filled).
qwen-image (Qwen-Image 2.1) and krea2 (Krea 2 Turbo) run on buer-image; they are enabled\nwhen their weights are in the Hugging Face cache (hf download Qwen/Qwen-Image-2.1, krea/Krea-2-Turbo).";

/// The models.json Buer would use (written with defaults on first use).
pub fn config(cfg: &Config) -> Result<ModelsConfig> {
    ModelsConfig::load(&cfg.home, &cfg.model.base_url)
}

pub fn running(cfg: &Config) -> bool {
    Client::connect(&cfg.home).is_some()
}

/// Start modeld in this process (threads): the scheduler, its reaper and the socket.
/// Ok(None) when another modeld already serves this home.
pub fn start(cfg: &Config) -> Result<Option<Arc<Scheduler>>> {
    if running(cfg) {
        return Ok(None);
    }
    let mc = config(cfg)?;
    let voice = Voice::local(cfg.clone());
    let v = voice.clone();
    let builtin = move |name: &str| -> Option<Arc<dyn Backend>> {
        let (a, b) = (v.clone(), v.clone());
        match name {
            "tts" => Some(Arc::new(InProcess::new(move || a.tts().map(|_| ()), move || Ok(b.unload_tts())))),
            "stt" => Some(Arc::new(InProcess::new(move || a.stt().map(|_| ()), move || Ok(b.unload_stt())))),
            _ => None,
        }
    };
    let sched = mc.build(&cfg.home, &builtin);
    sched.spawn_reaper(Duration::from_secs(15));
    let home = cfg.home.clone();
    let extra: Handler = Arc::new(move |req: &Value, s: &Arc<Scheduler>, cancel: &server::Cancel| {
        let op = req["op"].as_str()?;
        let str_ = |k: &str| req[k].as_str();
        Some(match op {
            "tts" => (|| {
                let _l = s.acquire("tts", Duration::from_secs(600))?;
                let sp = voice.synthesize_here(str_("text").context("text")?, str_("voice"), str_("lang"))?;
                wav::write_wav(str_("out").context("out")?, &sp.samples, sp.sample_rate)?;
                Ok(json!({"seconds": sp.seconds}))
            })(),
            "stt" => (|| {
                let _l = s.acquire("stt", Duration::from_secs(600))?;
                let t = voice.transcribe_here(std::path::Path::new(str_("path").context("path")?), str_("language"))?;
                Ok(json!({"text": t.text, "language": t.language}))
            })(),
            "image" => buer_models::image::generate(s, &mc, &home, req, cancel),
            _ => return None,
        })
    });
    let (s2, sock) = (sched.clone(), server::socket_path(&cfg.home));
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::Builder::new().name("modeld".into()).spawn(move || {
        if let Err(e) = server::serve(s2, &sock, extra) {
            let _ = tx.send(e);
        }
    })?;
    if let Ok(e) = rx.recv_timeout(Duration::from_millis(300)) {
        return Err(e.context("start modeld"));
    }
    stop_models_on_exit(sched.clone(), server::socket_path(&cfg.home));
    Ok(Some(sched))
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_: i32) {
    STOP.store(true, Ordering::SeqCst);
}

extern "C" {
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
}

/// On Ctrl-C / SIGTERM / SIGHUP: stop the servers modeld started (they run in their own
/// process groups, so they would otherwise outlive it), then exit.
fn stop_models_on_exit(sched: Arc<Scheduler>, socket: PathBuf) {
    // SAFETY: the handler only stores to an atomic.
    unsafe {
        for sig in [1, 2, 15] {
            signal(sig, on_signal);
        }
    }
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_millis(200));
        if STOP.load(Ordering::SeqCst) {
            eprintln!("buer: stopping models…");
            sched.shutdown();
            let _ = std::fs::remove_file(&socket);
            std::process::exit(0);
        }
    });
}

fn gb(mb: u64) -> String {
    if mb >= 1024 {
        format!("{:.1} GB", mb as f64 / 1024.0)
    } else {
        format!("{mb} MB")
    }
}

fn print_status(st: &Value, live: bool, mc: &ModelsConfig) {
    let n = |k: &str| st[k].as_u64().unwrap_or(0);
    println!(
        "modeld  {} · budget {} · in use {} · system available {} of {} (keeps {} free)",
        if live { "\x1b[32mrunning\x1b[0m" } else { "\x1b[33mnot running\x1b[0m (`buer models serve` or `buer daemon`)" },
        gb(n("budget_mb")),
        gb(n("used_mb")),
        gb(n("system_available_mb")),
        gb(n("physical_mb")),
        gb(n("reserve_mb"))
    );
    println!("{:<12} {:<7} {:<10} {:>9} {:>6} {:>7}  {}", "MODEL", "KIND", "STATE", "MEMORY", "IN USE", "IDLE", "");
    for m in st["models"].as_array().into_iter().flatten() {
        let state = m["state"].as_str().unwrap_or("?");
        let colored = match state {
            "loaded" => format!("\x1b[32m{state:<10}\x1b[0m"),
            "loading" | "unloading" => format!("\x1b[33m{state:<10}\x1b[0m"),
            _ => format!("{state:<10}"),
        };
        let mem = match m["measured_mb"].as_u64() {
            Some(x) if state == "loaded" => gb(x),
            _ => format!("~{}", gb(m["estimate_mb"].as_u64().unwrap_or(0))),
        };
        let mut notes = vec![];
        if m["managed"] == json!(false) {
            notes.push("external".to_string());
        }
        if m["pinned"] == json!(true) {
            notes.push("pinned".into());
        }
        if m["transient"] == json!(true) {
            notes.push("per job".into());
        }
        match m["released_mb"].as_u64() {
            Some(r) if r > 0 && state == "loaded" => notes.push(format!("{} of weights released", gb(r))),
            _ if m["partial"] == json!(true) => notes.push("partial unload".into()),
            _ => {}
        }
        if let Some(e) = m["error"].as_str() {
            notes.push(format!("\x1b[31m{}\x1b[0m", e.chars().take(80).collect::<String>()));
        }
        let idle = if state == "loaded" && live { format!("{}s", m["idle_s"]) } else { "".into() };
        println!("{:<12} {:<7} {} {:>9} {:>6} {:>7}  {}", m["name"].as_str().unwrap_or(""), m["kind"].as_str().unwrap_or(""), colored, mem, m["leases"], idle, notes.join(", "));
    }
    let disabled: Vec<&str> = mc.models.iter().filter(|m| !m.enabled).map(|m| m.name.as_str()).collect();
    if !disabled.is_empty() {
        println!("disabled: {} (`buer models enable NAME` after setting them up)", disabled.join(", "));
    }
    if live {
        let log: Vec<&str> = st["log"].as_array().into_iter().flatten().filter_map(|l| l.as_str()).take(6).collect();
        if !log.is_empty() {
            println!("recent:");
            for l in log.iter().rev() {
                println!("  {l}");
            }
        }
    }
}

fn call(cfg: &Config, req: Value) -> Result<Value> {
    Client::connect(&cfg.home).context("modeld is not running (`buer models serve`, or `buer daemon`)")?.call(req)
}

fn arg(args: &[String], k: &str) -> Option<String> {
    args.iter().position(|a| a == k).and_then(|i| args.get(i + 1)).cloned()
}

pub fn cmd(cfg: Config, args: &[String]) -> Result<()> {
    let sub = args.first().map(String::as_str).unwrap_or("status");
    let name = || args.get(1).cloned().context("model name");
    match sub {
        "status" | "ls" | "list" => {
            let mc = config(&cfg)?;
            match Client::connect(&cfg.home) {
                Some(mut c) => print_status(&c.call(json!({"op": "status"}))?, true, &mc),
                None => {
                    // Not running: probe what is up right now without starting anything.
                    let idle = |_: &str| -> Option<Arc<dyn Backend>> { Some(Arc::new(InProcess::new(|| bail!("modeld is not running"), || Ok(())))) };
                    let s = mc.build(&cfg.home, &idle);
                    print_status(&s.status(), false, &mc);
                }
            }
        }
        "prepare-qwen" => {
            let mut mc = if cfg.home.join("models.json").is_file() { config(&cfg)? }
                else { ModelsConfig::defaults_in(&cfg.model.base_url, Some(&cfg.home)) };
            if mc.entry("qwen").and_then(|m| m.qwen_command()).is_none() {
                let (bin, model) = buer_models::config::fastqwen_install(&cfg.home)
                    .context("FastQwen or its model is missing; run install.sh or set FASTQWEN_MODEL")?;
                mc.models.retain(|m| m.name != "qwen");
                mc.models.push(buer_models::config::managed_fastqwen(&bin, &model, &cfg.model.base_url));
            }
            let qwen = mc.entry("qwen").context("no Qwen model")?;
            let (cmd, cwd) = qwen.qwen_command().context("expected managed FastQwen")?;
            let mut cmd = cmd.to_vec();
            let mut cost = qwen.policy.cost_mb;
            if let Some(prepare) = buer_models::qwen::configure(&mut cmd, &mut cost, mc.qwen_budget(), qwen.qwen_model_env()) {
                prepare.run(cwd)?;
            } else {
                println!("Using the original Qwen experts");
            }
        }
        "serve" => {
            std::env::set_var("BUER_MODELS_LOG", "1");
            let Some(s) = start(&cfg)? else { bail!("modeld is already running for {}", cfg.home.display()) };
            eprintln!("buer modeld: {} · budget {} · socket {}", s.names().join(", "), gb(s.budget() / mem::MB), server::socket_path(&cfg.home).display());
            loop {
                std::thread::sleep(Duration::from_secs(3600));
            }
        }
        "preload" | "load" => {
            let n = name()?;
            call(&cfg, json!({"op": "preload", "model": n, "timeout_secs": 600}))?;
            println!("{n} loaded");
        }
        "unload" => {
            let n = name()?;
            call(&cfg, json!({"op": "unload", "model": n}))?;
            println!("{n} unloaded");
        }
        "image" => {
            let prompt = args.get(1).context("prompt")?;
            let mut req = json!({"op": "image", "prompt": prompt});
            if let Some(m) = arg(args, "--model") {
                req["model"] = json!(m);
            }
            if let Some(o) = arg(args, "--out") {
                req["out"] = json!(std::path::absolute(o)?);
            }
            let images = args.windows(2).filter(|p| p[0] == "--image").map(|p| std::path::absolute(&p[1])).collect::<std::io::Result<Vec<_>>>()?;
            if !images.is_empty() {
                req["images"] = json!(images);
            }
            for k in ["width", "height", "steps", "seed"] {
                if let Some(v) = arg(args, &format!("--{k}")) {
                    req[k] = json!(v.parse::<u64>().with_context(|| format!("--{k}"))?);
                }
            }
            let tty = std::io::IsTerminal::is_terminal(&std::io::stderr());
            let mut last = String::new();
            let r = buer_models::image::generate_watched(&cfg.home, req, &mut |v| {
                let line = buer_models::image::progress_line(v);
                if tty {
                    eprint!("\r\x1b[2K{line}");
                } else {
                    // Logs: one line per phase (and every tenth step).
                    let key = format!("{}{}{}", v["phase"], v["part"], v["step"].as_u64().unwrap_or(0) / 10);
                    if key != last {
                        eprintln!("{line}");
                        last = key;
                    }
                }
            }, &|| false);
            if tty {
                eprint!("\r\x1b[2K");
            }
            let r = r?;
            println!("{}  ({}, {} s{})", r["path"].as_str().unwrap_or(""), r["model"].as_str().unwrap_or(""), r["seconds"], r["peak_mb"].as_u64().map(|p| format!(", peak {}", gb(p))).unwrap_or_default());
            println!("prompt: {}", r["prompt"].as_str().unwrap_or(""));
            if let Some(n) = r["negative"].as_str() {
                println!("negative: {n}");
            }
            println!("seed {} · {}×{}{}", r["seed"], r["width"], r["height"], r["steps"].as_u64().map(|s| format!(" · {s} steps")).unwrap_or_default());
            if let Some(w) = r["warning"].as_str() {
                println!("note: {w}");
            }
        }
        "enable" | "disable" => {
            let n = name()?;
            let mut mc = config(&cfg)?;
            let e = mc.models.iter_mut().find(|m| m.name == n).with_context(|| format!("no model `{n}` in models.json"))?;
            e.enabled = sub == "enable";
            if let (true, BackendConfig::Command { cmd, .. }) = (e.enabled, &e.backend) {
                let prog = cmd.first().cloned().unwrap_or_default();
                if buer_models::backends::which(&prog).is_none() {
                    println!("warning: `{prog}` is not on PATH yet; jobs will fail until it is installed");
                }
            }
            mc.save(&cfg.home)?;
            println!("{n} {}d{}", sub, if running(&cfg) { "; restart modeld (`buer daemon` / `buer models serve`) to apply" } else { "" });
        }
        "manage" => manage(&cfg, &name()?)?,
        "budget" => {
            let mut mc = config(&cfg)?;
            mc.budget_gb = match args.get(1).map(String::as_str) {
                Some("auto") => None,
                Some(g) => Some(g.parse().context("budget in GB, or auto")?),
                None => bail!("buer models budget GB|auto"),
            };
            mc.save(&cfg.home)?;
            println!("budget {}", gb(mc.budget_bytes() / mem::MB));
        }
        "path" => println!("{}", cfg.home.join("models.json").display()),
        "help" | "-h" | "--help" => println!("{HELP}"),
        other => bail!("unknown `buer models {other}`\n\n{HELP}"),
    }
    Ok(())
}

/// Turn an external model into a server Buer may stop and restart, using the exact command
/// line, working directory and port of the copy running now. A fastqwen that can release part
/// of its weights stays a fastqwen: Buer releases layers first and stops it only when that is
/// not enough.
fn manage(cfg: &Config, name: &str) -> Result<()> {
    let mut mc = config(cfg)?;
    let e = mc.models.iter_mut().find(|m| m.name == name).with_context(|| format!("no model `{name}` in models.json"))?;
    let (pat, health, endpoint, fq) = match e.backend.clone() {
        BackendConfig::External { health_url, process, endpoint } => {
            let base = endpoint.clone().or_else(|| health_url.clone()).unwrap_or_default();
            let base = base.trim_end_matches('/').trim_end_matches("/models").trim_end_matches("/v1").to_string();
            let fq = (!base.is_empty() && buer_models::backends::Fastqwen::supported(&base)).then(|| (base, 4, false));
            (process.context("no `process` pattern to find it by")?, health_url, endpoint, fq)
        }
        BackendConfig::Fastqwen { url, keep_layers, drop, cmd: None, .. } => ("fastqwen serve".to_string(), None, None, Some((url, keep_layers, drop))),
        _ => bail!("`{name}` is already managed by Buer"),
    };
    let out = std::process::Command::new("pgrep").args(["-f", &pat]).output()?;
    let pids: Vec<i32> = String::from_utf8_lossy(&out.stdout).lines().filter_map(|l| l.trim().parse().ok()).collect();
    // Not running, but install.sh put fastqwen and its weights in place: use those.
    if pids.is_empty() && pat.contains("fastqwen") {
        if let Some((bin, model)) = buer_models::config::fastqwen_install(&cfg.home) {
            let base = match &e.backend {
                BackendConfig::External { endpoint, health_url, .. } => endpoint.clone().or_else(|| health_url.clone()).unwrap_or_default().trim_end_matches("/models").to_string(),
                BackendConfig::Fastqwen { url, .. } => url.clone(),
                _ => String::new(),
            };
            let base = if base.is_empty() { cfg.model.base_url.clone() } else { base };
            *e = buer_models::config::managed_fastqwen(&bin, &model, &base);
            mc.save(&cfg.home)?;
            println!("{name} is now managed: Buer starts {} with {}, and restarts it if it crashes", bin.display(), model.display());
            if running(cfg) {
                println!("restart modeld (`buer daemon` / `buer models serve`) to apply");
            }
            return Ok(());
        }
    }
    let pid = match pids[..] {
        [p] => p,
        [] => bail!("`{name}` is not running; start it once by hand so Buer can copy its command line"),
        _ => bail!("several processes match `{pat}`: {pids:?}"),
    };
    let mut argv = mem::proc_args(pid).context("cannot read its command line")?;
    // The daemon may run with a shorter PATH (launchd): record the program's full path.
    if let Some(p) = argv.first().filter(|a| !a.contains('/')).and_then(|a| buer_models::backends::which(a)) {
        argv[0] = p.display().to_string();
    }
    let cwd = std::process::Command::new("lsof").args(["-a", "-p", &pid.to_string(), "-d", "cwd", "-Fn"]).output().ok().and_then(|o| String::from_utf8_lossy(&o.stdout).lines().find_map(|l| l.strip_prefix('n').map(PathBuf::from)));
    let partial = fq.is_some();
    e.backend = match fq {
        Some((url, keep_layers, drop)) => BackendConfig::Fastqwen { url, keep_layers, drop, cmd: Some(argv.clone()), cwd },
        None => BackendConfig::Server { cmd: argv.clone(), health_url: health.context("no health_url")?, endpoint, env: Default::default(), cwd, ready_timeout_secs: 600, adopt: true },
    };
    e.note = Some(if partial {
        format!("Managed by Buer since {}: deepest layers' weights released when memory is needed (restored on the next request), stopped only when that is not enough.", chrono::Local::now().format("%Y-%m-%d"))
    } else {
        format!("Managed by Buer since {}: stopped when idle or when memory is needed, restarted on the next request.", chrono::Local::now().format("%Y-%m-%d"))
    });
    mc.save(&cfg.home)?;
    if partial {
        println!("{name} is now managed: Buer releases its deepest layers first, and may stop it (pid {pid}) only if that is not enough. It restarts it with:\n  {}", argv.join(" "));
    } else {
        println!("{name} is now managed: Buer may stop it (pid {pid}) to make room and restarts it with:\n  {}", argv.join(" "));
    }
    if running(cfg) {
        println!("restart modeld (`buer daemon` / `buer models serve`) to apply");
    }
    Ok(())
}
