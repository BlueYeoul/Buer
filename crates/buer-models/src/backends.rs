//! Backends for the scheduler.

use crate::mem::{self, MB};
use crate::sched::Backend;
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// An engine inside this process (Supertonic, Whisper): load and unload are closures.
pub struct InProcess {
    load: Box<dyn Fn() -> Result<()> + Send + Sync>,
    unload: Box<dyn Fn() -> Result<()> + Send + Sync>,
}

impl InProcess {
    pub fn new(load: impl Fn() -> Result<()> + Send + Sync + 'static, unload: impl Fn() -> Result<()> + Send + Sync + 'static) -> InProcess {
        InProcess { load: Box::new(load), unload: Box::new(unload) }
    }
}

impl Backend for InProcess {
    fn load(&self) -> Result<()> {
        (self.load)()
    }
    fn unload(&self) -> Result<()> {
        (self.unload)()
    }
}

/// One-shot jobs (an image-generation command): nothing stays resident; the lease only
/// reserves memory while the job runs. `load` checks that the program exists.
pub struct Job {
    pub program: String,
}

impl Backend for Job {
    fn load(&self) -> Result<()> {
        which(&self.program).map(|_| ()).with_context(|| format!("`{}` is not installed (not on PATH)", self.program))
    }
    fn unload(&self) -> Result<()> {
        Ok(())
    }
}

pub fn which(program: &str) -> Option<PathBuf> {
    if program.contains('/') {
        let p = PathBuf::from(program);
        return p.is_file().then_some(p);
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(program)).find(|p| p.is_file())
}

fn http_ok(url: &str, timeout: Duration) -> bool {
    ureq::AgentBuilder::new().timeout(timeout).build().get(url).call().is_ok()
}

/// Process IDs listening on a local TCP port.
fn port_pids(port: u16) -> Vec<i32> {
    Command::new("lsof")
        .args(["-nP", "-t", &format!("-iTCP:{port}"), "-sTCP:LISTEN"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.trim().parse().ok()).collect())
        .unwrap_or_default()
}

/// Members of a process group (a server and the workers it started).
pub(crate) fn group_pids(pgid: i32) -> Vec<i32> {
    let out = Command::new("pgrep").args(["-g", &pgid.to_string()]).output();
    let mut v: Vec<i32> = out.map(|o| String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.trim().parse().ok()).collect()).unwrap_or_default();
    if !v.contains(&pgid) && mem::pid_alive(pgid) {
        v.push(pgid);
    }
    v
}

fn port_of(url: &str) -> Option<u16> {
    let rest = url.split("://").nth(1)?;
    let host = rest.split('/').next()?;
    host.rsplit(':').next()?.parse().ok()
}

fn kill(pid: i32, sig: &str) {
    let _ = Command::new("kill").args([sig, &pid.to_string()]).status();
}

/// A model server process (an OpenAI-compatible LLM, an image server …), started on demand
/// and stopped to free memory. With `adopt`, a server already answering at `health_url`
/// (started by hand) is taken over: counted as loaded and stopped through its port.
pub struct Server {
    pub cmd: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: Option<PathBuf>,
    pub health_url: String,
    pub endpoint: Option<String>,
    pub ready_timeout: Duration,
    pub log: Option<PathBuf>,
    pub adopt: bool,
    /// Where the running server's process group is recorded, so a restarted modeld finds
    /// (and can stop) a server it started before.
    pub pidfile: Option<PathBuf>,
    pub(crate) prepare_qwen: Option<crate::qwen::Prepare>,
    child: Mutex<Option<Child>>,
}

impl Server {
    pub fn new(cmd: Vec<String>, health_url: String) -> Server {
        Server { cmd, env: vec![], cwd: None, health_url, endpoint: None, ready_timeout: Duration::from_secs(300), log: None, adopt: false, pidfile: None, prepare_qwen: None, child: Mutex::new(None) }
    }

    /// A server group this scheduler started earlier (before a restart) that is still alive.
    fn recorded_group(&self) -> Option<i32> {
        let pg: i32 = std::fs::read_to_string(self.pidfile.as_ref()?).ok()?.trim().parse().ok()?;
        mem::pid_alive(pg).then_some(pg)
    }

    /// The process(es) serving: our child's group, or whoever listens on the port.
    fn pids(&self) -> Vec<i32> {
        let mut c = self.child.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ch) = c.as_mut() {
            if matches!(ch.try_wait(), Ok(None)) {
                return group_pids(ch.id() as i32);
            }
            *c = None;
        }
        drop(c);
        if let Some(pg) = self.recorded_group() {
            return group_pids(pg);
        }
        if self.adopt {
            if let Some(port) = port_of(&self.health_url) {
                return port_pids(port);
            }
        }
        vec![]
    }
}

impl Backend for Server {
    fn load(&self) -> Result<()> {
        if http_ok(&self.health_url, Duration::from_secs(2)) {
            if self.adopt || self.recorded_group().is_some() {
                return Ok(());
            }
            bail!("something else already answers at {}; set adopt to take it over", self.health_url);
        }
        let (prog, args) = self.cmd.split_first().context("empty server command")?;
        // A server we started earlier (before modeld restarted) that is still loading:
        // wait for it instead of starting a second copy next to it.
        if let Some(pg) = self.recorded_group() {
            let deadline = Instant::now() + self.ready_timeout;
            while mem::pid_alive(pg) && Instant::now() < deadline {
                if http_ok(&self.health_url, Duration::from_secs(2)) {
                    return Ok(());
                }
                std::thread::sleep(Duration::from_millis(250));
            }
            if mem::pid_alive(pg) {
                kill(-pg, "-KILL");
                bail!("{prog} (started earlier, process group {pg}) did not become ready within {} s", self.ready_timeout.as_secs());
            }
        }
        if let Some(prepare) = &self.prepare_qwen { prepare.run(self.cwd.as_deref())?; }
        let mut c = Command::new(prog);
        c.args(args).stdin(Stdio::null()).process_group(0);
        for (k, v) in &self.env {
            c.env(k, v);
        }
        if let Some(d) = &self.cwd {
            c.current_dir(d);
        }
        match &self.log {
            Some(p) => {
                let f = std::fs::OpenOptions::new().create(true).append(true).open(p)?;
                c.stdout(f.try_clone()?).stderr(f);
            }
            None => {
                c.stdout(Stdio::null()).stderr(Stdio::null());
            }
        }
        let mut child = c.spawn().with_context(|| format!("start {prog}"))?;
        // Record the process group at once, so a modeld restarted while this loads finds it
        // (and adopts or stops it) rather than leaving it running unaccounted.
        if let Some(p) = &self.pidfile {
            let _ = std::fs::create_dir_all(p.parent().unwrap_or(Path::new("/")));
            let _ = std::fs::write(p, child.id().to_string());
        }
        let deadline = Instant::now() + self.ready_timeout;
        loop {
            if let Ok(Some(st)) = child.try_wait() {
                bail!("{prog} exited during startup ({st}){}", self.log.as_ref().map(|p| format!("; see {}", p.display())).unwrap_or_default());
            }
            if http_ok(&self.health_url, Duration::from_secs(2)) {
                break;
            }
            if Instant::now() > deadline {
                kill(-(child.id() as i32), "-KILL");
                let _ = child.wait();
                if let Some(p) = &self.pidfile {
                    let _ = std::fs::remove_file(p);
                }
                bail!("{prog} did not become ready within {} s", self.ready_timeout.as_secs());
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        *self.child.lock().unwrap_or_else(|e| e.into_inner()) = Some(child);
        Ok(())
    }

    fn unload(&self) -> Result<()> {
        let mut guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
        let targets: Vec<i32> = match guard.as_ref() {
            Some(ch) => vec![-(ch.id() as i32)], // the whole process group
            None => {
                drop(guard);
                let pids = match self.recorded_group() {
                    Some(pg) => vec![-pg],
                    None => self.pids(),
                };
                guard = self.child.lock().unwrap_or_else(|e| e.into_inner());
                pids
            }
        };
        for t in &targets {
            kill(*t, "-TERM");
        }
        let deadline = Instant::now() + Duration::from_secs(15);
        let gone = |g: &mut Option<Child>| match g.as_mut() {
            Some(ch) => matches!(ch.try_wait(), Ok(Some(_))),
            None => targets.iter().all(|p| !mem::pid_alive(p.abs())),
        };
        while !gone(&mut guard) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(100));
        }
        if !gone(&mut guard) {
            for t in &targets {
                kill(*t, "-KILL");
            }
        }
        if let Some(mut ch) = guard.take() {
            let _ = ch.wait();
        }
        if let Some(p) = &self.pidfile {
            let _ = std::fs::remove_file(p);
        }
        Ok(())
    }

    /// Down when its process is gone; a process that is alive but does not answer its health
    /// check in time (busy with a long request) is not known to be down.
    fn probe(&self) -> Option<bool> {
        if self.pids().is_empty() {
            return Some(false);
        }
        http_ok(&self.health_url, Duration::from_secs(2)).then_some(true)
    }

    fn footprint(&self) -> Option<u64> {
        let pids = self.pids();
        (!pids.is_empty()).then(|| pids.iter().filter_map(|p| mem::usage(*p)).sum())
    }

    fn endpoint(&self) -> Option<String> {
        self.endpoint.clone()
    }
}

/// A model someone else runs (a server started in a terminal): observed, counted, never
/// started or stopped by Buer.
pub struct External {
    pub health_url: Option<String>,
    /// `pgrep -f` pattern for its process, used for the footprint.
    pub process: Option<String>,
    pub endpoint: Option<String>,
}

impl External {
    fn pids(&self) -> Vec<i32> {
        if let Some(pat) = &self.process {
            let out = Command::new("pgrep").args(["-f", pat]).output();
            return out.map(|o| String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.trim().parse().ok()).collect()).unwrap_or_default();
        }
        self.health_url.as_deref().and_then(port_of).map(port_pids).unwrap_or_default()
    }
}

impl Backend for External {
    fn load(&self) -> Result<()> {
        bail!("external model: start it yourself")
    }
    fn unload(&self) -> Result<()> {
        bail!("external model: Buer does not stop it")
    }
    fn probe(&self) -> Option<bool> {
        Some(match &self.health_url {
            Some(u) => http_ok(u, Duration::from_secs(2)),
            None => !self.pids().is_empty(),
        })
    }
    fn footprint(&self) -> Option<u64> {
        let pids = self.pids();
        (!pids.is_empty()).then(|| pids.iter().filter_map(|p| mem::usage(*p)).sum())
    }
    fn endpoint(&self) -> Option<String> {
        self.endpoint.clone()
    }
    fn managed(&self) -> bool {
        false
    }
}

/// The `lfm` daemon (LFM3-VL and d1 on Core AI): warm-up loads, `unload` frees both models.
pub struct Lfm {
    pub socket: PathBuf,
    pub lfm_binary: Option<PathBuf>,
    /// lfm3, d1 or all.
    pub warm: String,
}

impl Lfm {
    fn call(&self, req: &Value, timeout: Duration) -> Result<Value> {
        let mut s = UnixStream::connect(&self.socket).with_context(|| format!("connect {}", self.socket.display()))?;
        s.set_read_timeout(Some(timeout))?;
        let body = serde_json::to_vec(req)?;
        s.write_all(&(body.len() as u32).to_be_bytes())?;
        s.write_all(&body)?;
        let mut last = None;
        loop {
            let mut len = [0u8; 4];
            if s.read_exact(&mut len).is_err() {
                break;
            }
            let mut buf = vec![0u8; u32::from_be_bytes(len) as usize];
            s.read_exact(&mut buf)?;
            last = Some(serde_json::from_slice::<Value>(&buf)?);
        }
        let v = last.context("no reply from the lfm daemon")?;
        if v["ok"] != json!(true) {
            bail!("lfm daemon: {}", v["error"].as_str().unwrap_or("error"));
        }
        Ok(v)
    }

    fn status(&self) -> Option<Value> {
        self.call(&json!({"method": "status"}), Duration::from_secs(5)).ok().map(|v| v["status"].clone())
    }
}

impl Backend for Lfm {
    fn load(&self) -> Result<()> {
        if UnixStream::connect(&self.socket).is_err() {
            let bin = self.lfm_binary.clone().context("the lfm daemon is not running and `lfm` was not found")?;
            Command::new(bin).args(["daemon", "start"]).stdout(Stdio::null()).stderr(Stdio::null()).status()?;
            let deadline = Instant::now() + Duration::from_secs(20);
            while UnixStream::connect(&self.socket).is_err() {
                if Instant::now() > deadline {
                    bail!("the lfm daemon did not start");
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        }
        self.call(&json!({"method": "warmup", "model": self.warm}), Duration::from_secs(300)).map(|_| ())
    }
    fn unload(&self) -> Result<()> {
        if UnixStream::connect(&self.socket).is_err() {
            return Ok(());
        }
        self.call(&json!({"method": "unload"}), Duration::from_secs(60)).map(|_| ())
    }
    fn probe(&self) -> Option<bool> {
        Some(self.status().is_some_and(|s| s["vlLoaded"] == json!(true) || s["d1Loaded"] == json!(true)))
    }
    fn footprint(&self) -> Option<u64> {
        let s = self.status()?;
        let pids = [s["pid"].as_i64(), s["vlWorkerPID"].as_i64(), s["d1WorkerPID"].as_i64()];
        let measured: u64 = pids.iter().flatten().filter_map(|p| mem::usage(*p as i32)).sum();
        let reported = ((s["rssMB"].as_f64().unwrap_or(0.0) + s["workerRSSMB"].as_f64().unwrap_or(0.0)) * MB as f64) as u64;
        Some(measured.max(reported))
    }
    fn endpoint(&self) -> Option<String> {
        Some(format!("lfm://{}", self.socket.display()))
    }
}

/// fastqwen with partial unload (`/admin/weights`): to make room, Buer releases its deepest
/// layers' weights (the KV and prompt caches stay); the next request restores them while it
/// computes the layers still in memory. Started by hand unless `server` is given.
pub struct Fastqwen {
    /// Base URL, e.g. http://127.0.0.1:23546 (no /v1).
    pub url: String,
    pub keep_layers: u32,
    /// Discard released pages at once (else they stay as reclaimable file cache: a restore
    /// that finds them is nearly free).
    pub drop: bool,
    /// Start/stop it too (a full unload), when set.
    pub server: Option<Server>,
}

impl Fastqwen {
    fn agent(timeout: Duration) -> ureq::Agent {
        ureq::AgentBuilder::new().timeout(timeout).build()
    }

    fn get(&self, path: &str) -> Option<Value> {
        Self::agent(Duration::from_secs(3)).get(&format!("{}{path}", self.url)).call().ok()?.into_json().ok()
    }

    /// One gauge from /metrics.
    fn metrics(&self) -> Option<std::collections::HashMap<String, f64>> {
        let text = Self::agent(Duration::from_secs(5)).get(&format!("{}/metrics", self.url)).call().ok()?.into_string().ok()?;
        Some(
            text.lines()
                .filter(|l| !l.starts_with('#'))
                .filter_map(|l| {
                    let (k, v) = l.split_once(' ')?;
                    Some((k.trim_start_matches("fastqwen_").to_string(), v.trim().parse().ok()?))
                })
                .collect(),
        )
    }

    /// Whether a server at `url` supports partial unload.
    pub fn supported(url: &str) -> bool {
        Self::agent(Duration::from_secs(2)).get(&format!("{}/admin/weights", url.trim_end_matches('/'))).call().is_ok()
    }
}

impl Backend for Fastqwen {
    fn load(&self) -> Result<()> {
        match &self.server {
            Some(s) => s.load(),
            None => bail!("fastqwen at {} is not running, and Buer does not start it", self.url),
        }
    }
    fn unload(&self) -> Result<()> {
        match &self.server {
            Some(s) => s.unload(),
            None => bail!("Buer does not stop this fastqwen (it only releases part of its weights)"),
        }
    }
    fn probe(&self) -> Option<bool> {
        match &self.server {
            // Ours: down only when the process is gone (see `Server::probe`).
            Some(s) => s.probe(),
            None => Some(http_ok(&format!("{}/health", self.url), Duration::from_secs(2))),
        }
    }
    /// The full size: process footprint plus all its GPU weights (resident or released).
    fn footprint(&self) -> Option<u64> {
        let m = self.metrics()?;
        let g = |k: &str| m.get(k).copied().unwrap_or(0.0);
        let weights = if m.contains_key("weights_resident_bytes") { g("weights_resident_bytes") + g("weights_released_bytes") } else { g("memory_weights_gpu_mapped_bytes") };
        Some((g("memory_process_footprint_bytes") + weights) as u64)
    }
    fn endpoint(&self) -> Option<String> {
        Some(format!("{}/v1", self.url))
    }
    fn managed(&self) -> bool {
        self.server.is_some()
    }
    fn can_release(&self) -> bool {
        !self.server.as_ref().is_some_and(|s| s.cmd.windows(2).any(|w|
            w[0] == "--expert-cache" && w[1].parse::<f64>().is_ok_and(|v| v > 0.0)))
    }
    fn release(&self, bytes: u64) -> Result<u64> {
        let v: Value = Self::agent(Duration::from_secs(600))
            .post(&format!("{}/admin/weights/release", self.url))
            .send_json(json!({"bytes": bytes, "keep_layers": self.keep_layers, "drop": self.drop}))
            .with_context(|| format!("release weights of fastqwen at {}", self.url))?
            .into_json()?;
        Ok(v["released_bytes"].as_f64().unwrap_or(0.0) as u64)
    }
    fn restore(&self) -> Result<()> {
        Self::agent(Duration::from_secs(10)).post(&format!("{}/admin/weights/restore", self.url)).send_json(json!({})).context("restore fastqwen weights")?;
        Ok(())
    }
    fn released(&self) -> Option<u64> {
        self.get("/admin/weights")?["released_bytes"].as_f64().map(|b| b as u64)
    }
}
