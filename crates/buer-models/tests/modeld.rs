//! modeld end to end: the socket protocol, leases by endpoint, image jobs through a command
//! and through a server, all with real processes (this test binary re-run as fake models).

use base64::Engine;
use buer_models::config::{BackendConfig, ModelEntry, ModelsConfig};
use buer_models::server::{self, Client, Handler};
use buer_models::Policy;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nfake image";

/// Fake model: with MEMHOG_PORT a server (POST /generate returns a base64 image), with
/// MEMHOG_OUT a one-shot job that writes the file and exits.
#[test]
fn fake_model_main() {
    let Ok(mb) = std::env::var("MEMHOG_MB") else { return };
    let mb: usize = mb.parse().unwrap();
    let mut weights = vec![0u8; mb << 20];
    for i in (0..weights.len()).step_by(4096) {
        weights[i] = 1;
    }
    std::hint::black_box(&mut weights);
    if let Ok(out) = std::env::var("MEMHOG_OUT") {
        std::thread::sleep(Duration::from_millis(600)); // "denoising"
        let _ = out;
        std::fs::write(std::env::var("JOB_OUT").unwrap(), PNG).unwrap();
        return;
    }
    let port = std::env::var("MEMHOG_PORT").unwrap();
    let l = TcpListener::bind(format!("127.0.0.1:{port}")).unwrap();
    for c in l.incoming() {
        let Ok(mut c) = c else { continue };
        let req = read_request(&mut c);
        let body = if req.starts_with("POST /generate") {
            assert!(req.contains("\"prompt\":\"a red fox\""), "{req}");
            if let Ok(log) = std::env::var("MEMHOG_REQ_LOG") {
                std::fs::write(log, req.split("\r\n\r\n").nth(1).unwrap_or("")).unwrap();
            }
            json!({"image": base64::engine::general_purpose::STANDARD.encode(PNG)}).to_string()
        } else {
            "{}".into()
        };
        let _ = write!(c, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
    }
}

/// Read one HTTP request, headers and the Content-Length body.
fn read_request(c: &mut TcpStream) -> String {
    let mut buf = vec![];
    let mut chunk = [0u8; 8192];
    loop {
        let Ok(n) = c.read(&mut chunk) else { break };
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        let text = String::from_utf8_lossy(&buf).to_string();
        if let Some(end) = text.find("\r\n\r\n") {
            let len = text[..end].lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0))).unwrap_or(0);
            if buf.len() >= end + 4 + len {
                break;
            }
        }
    }
    String::from_utf8_lossy(&buf).to_string()
}

fn exe() -> String {
    std::env::current_exe().unwrap().display().to_string()
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn server_entry(name: &str, kind: &str, port: u16, mb: u64, endpoint: String) -> ModelEntry {
    ModelEntry {
        name: name.into(),
        kind: kind.into(),
        enabled: true,
        note: None,
        policy: Policy { cost_mb: mb, ..Policy::default() },
        backend: BackendConfig::Server {
            cmd: vec![exe(), "--exact".into(), "fake_model_main".into(), "--test-threads=1".into()],
            health_url: format!("http://127.0.0.1:{port}/health"),
            endpoint: Some(endpoint),
            env: BTreeMap::from([("MEMHOG_PORT".into(), port.to_string()), ("MEMHOG_MB".into(), mb.to_string())]),
            cwd: None,
            ready_timeout_secs: 30,
            adopt: false,
        },
    }
}

struct Daemon {
    home: PathBuf,
    sched: Arc<buer_models::Scheduler>,
}

impl Drop for Daemon {
    fn drop(&mut self) {
        self.sched.shutdown();
        let _ = std::fs::remove_dir_all(&self.home);
    }
}

fn start(cfg: ModelsConfig) -> (Daemon, Arc<buer_models::Scheduler>) {
    let home = std::env::temp_dir().join(format!("buer-modeld-test-{}-{}", std::process::id(), free_port()));
    std::fs::create_dir_all(&home).unwrap();
    let sched = cfg.build(&home, &|_| None);
    let (h2, c2) = (home.clone(), cfg.clone());
    let extra: Handler = Arc::new(move |req: &Value, s: &Arc<buer_models::Scheduler>, cancel: &server::Cancel| match req["op"].as_str() {
        Some("image") => Some(buer_models::image::generate(s, &c2, &h2, req, cancel)),
        _ => None,
    });
    let (s2, sock) = (sched.clone(), server::socket_path(&home));
    std::thread::spawn(move || server::serve(s2, &sock, extra).unwrap());
    let t = Instant::now();
    while Client::connect(&home).is_none() {
        assert!(t.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(20));
    }
    (Daemon { home, sched: sched.clone() }, sched)
}

fn call(home: &Path, req: Value) -> anyhow::Result<Value> {
    Client::connect(home).unwrap().call(req)
}

fn state(home: &Path, name: &str) -> Value {
    let st = call(home, json!({"op": "status"})).unwrap();
    st["models"].as_array().unwrap().iter().find(|m| m["name"] == name).unwrap().clone()
}

#[test]
fn image_edits_go_to_a_model_that_can_edit_with_their_images() {
    let (pk, pq) = (free_port(), free_port());
    let log = std::env::temp_dir().join(format!("buer-edit-req-{}-{pq}.json", std::process::id()));
    let mut q = server_entry("qwen-image", "image", pq, 64, format!("http://127.0.0.1:{pq}"));
    if let BackendConfig::Server { cmd, env, .. } = &mut q.backend {
        cmd.push("qwen-image".into()); // what marks the Qwen-Image engine (one more test filter here)
        env.insert("MEMHOG_REQ_LOG".into(), log.display().to_string());
    }
    // krea2 is listed first, so it is the default for plain prompts
    let cfg = ModelsConfig { budget_gb: Some(4.0), reserve_gb: 0.0, models: vec![server_entry("krea2", "image", pk, 64, format!("http://127.0.0.1:{pk}")), q] };
    let (d, _sched) = start(cfg);
    let home = d.home.clone();
    let input = home.join("in.png");
    std::fs::write(&input, PNG).unwrap();

    let r = call(&home, json!({"op": "image", "prompt": "a red fox", "images": [input], "timeout_secs": 60})).unwrap();
    assert_eq!(r["model"], "qwen-image");
    assert_eq!(r["images"][0].as_str().unwrap(), std::fs::canonicalize(&input).unwrap().display().to_string());
    let sent: Value = serde_json::from_str(&std::fs::read_to_string(&log).unwrap()).unwrap();
    assert_eq!(sent["images"][0], r["images"][0]);
    // no size given: the server sizes the output from the image
    assert!(sent.get("width").is_none() && sent.get("height").is_none(), "{sent}");

    let e = call(&home, json!({"op": "image", "model": "krea2", "prompt": "a red fox", "images": [input]})).unwrap_err().to_string();
    assert!(e.contains("cannot edit"), "{e}");
    let e = call(&home, json!({"op": "image", "prompt": "a red fox", "images": [home.join("missing.png")]})).unwrap_err().to_string();
    assert!(e.contains("not found"), "{e}");
    let _ = std::fs::remove_file(log);
}

#[test]
fn llm_leases_and_image_jobs_share_the_budget() {
    let (pl, pi) = (free_port(), free_port());
    let job = ModelEntry {
        name: "img-cmd".into(),
        kind: "image".into(),
        enabled: true,
        note: None,
        policy: Policy { cost_mb: 200, transient: true, ..Policy::default() },
        // A shell wrapper, as real image CLIs often need: $1 is the output path.
        backend: BackendConfig::Command {
            cmd: vec!["/bin/sh".into(), "-c".into(), "JOB_OUT=\"$1\" exec \"$0\" --exact fake_model_main --test-threads=1".into(), exe(), "{out}".into()],
            env: BTreeMap::from([("MEMHOG_OUT".into(), "unused".into()), ("MEMHOG_MB".into(), "250".into())]),
            cwd: None,
        },
    };
    let cfg = ModelsConfig {
        budget_gb: Some(1000.0 / 1024.0),
        reserve_gb: 0.0,
        models: vec![server_entry("llm", "llm", pl, 600, format!("http://127.0.0.1:{pl}/v1")), server_entry("img-srv", "image", pi, 600, format!("http://127.0.0.1:{pi}")), job],
    };
    let (d, _sched) = start(cfg);
    let home = d.home.clone();

    // No modeld for another home, and endpoints nobody serves: callers fall back.
    assert!(server::lease_endpoint(&home.join("nope"), "http://127.0.0.1:1/v1", Duration::from_secs(1)).unwrap().is_none());
    assert!(server::lease_endpoint(&home, "http://127.0.0.1:1/v1", Duration::from_secs(1)).unwrap().is_none());

    // The agent's LLM client leases by its base URL, written differently.
    let l = server::lease_endpoint(&home, &format!("http://localhost:{pl}/v1/"), Duration::from_secs(30)).unwrap().expect("served");
    assert_eq!(l.endpoint.as_deref(), Some(format!("http://127.0.0.1:{pl}/v1").as_str()));
    assert_eq!(state(&home, "llm")["leases"], 1);

    // While the LLM is in use, a 600 MB image server cannot fit: the job waits, then says why.
    let e = call(&home, json!({"op": "image", "model": "img-srv", "prompt": "a red fox", "timeout_secs": 1})).unwrap_err().to_string();
    assert!(e.contains("timed out") && e.contains("llm (60") && e.contains("MB, 1 in use)"), "{e}");

    // Once the turn ends, the image job stops the idle LLM server and runs.
    drop(l);
    std::thread::sleep(Duration::from_millis(100));
    let out = home.join("fox.png");
    let r = call(&home, json!({"op": "image", "model": "img-srv", "prompt": "a red fox", "out": out})).unwrap();
    assert_eq!(std::fs::read(&out).unwrap(), PNG);
    assert_eq!(r["model"], "img-srv");
    assert_eq!(state(&home, "llm")["state"], "unloaded");
    assert_eq!(state(&home, "img-srv")["state"], "loaded");
    assert!(TcpStream::connect(("127.0.0.1", pl)).is_err(), "the LLM server process was stopped");

    // A command job: memory reserved while it runs, peak measured, nothing left behind.
    let r = call(&home, json!({"op": "image", "model": "img-cmd", "prompt": "a red fox", "steps": 4})).unwrap();
    let path = PathBuf::from(r["path"].as_str().unwrap());
    assert!(path.starts_with(home.join("images")), "{r}");
    assert_eq!(std::fs::read(&path).unwrap(), PNG);
    let peak = r["peak_mb"].as_u64().unwrap();
    assert!((230..400).contains(&peak), "peak {peak} MB for a 250 MB job");
    assert!(r["warning"].as_str().unwrap().contains("raise cost_mb"), "250 MB job declared as 200: {r}");
    assert_eq!(state(&home, "img-cmd")["state"], "unloaded");

    // The next LLM turn brings its server back (evicting the idle image server).
    let l = server::lease_endpoint(&home, &format!("http://127.0.0.1:{pl}/v1"), Duration::from_secs(30)).unwrap().unwrap();
    assert!(TcpStream::connect(("127.0.0.1", pl)).is_ok());
    assert_eq!(state(&home, "img-srv")["state"], "unloaded");

    // A client that dies keeps nothing pinned: its connection closing returns the lease.
    let mut c = Client::connect(&home).unwrap();
    c.call(json!({"op": "acquire", "model": "llm"})).unwrap();
    assert_eq!(state(&home, "llm")["leases"], 2);
    drop(c);
    drop(l);
    let t = Instant::now();
    while state(&home, "llm")["leases"] != 0 {
        assert!(t.elapsed() < Duration::from_secs(5), "lease not returned");
        std::thread::sleep(Duration::from_millis(20));
    }

    // Errors come back as errors.
    let e = call(&home, json!({"op": "image", "model": "llm", "prompt": "x"})).unwrap_err().to_string();
    assert!(e.contains("not an enabled image model"), "{e}");
    assert!(call(&home, json!({"op": "bogus"})).unwrap_err().to_string().contains("unknown op"));
    call(&home, json!({"op": "unload", "model": "llm"})).unwrap();
    assert!(TcpStream::connect(("127.0.0.1", pl)).is_err());
}

#[test]
fn a_second_modeld_refuses_to_start() {
    let (d, s) = start(ModelsConfig { budget_gb: Some(1.0), reserve_gb: 0.0, models: vec![] });
    let e = server::serve(s, &server::socket_path(&d.home), Arc::new(|_: &Value, _: &Arc<buer_models::Scheduler>, _: &server::Cancel| None)).unwrap_err();
    assert!(e.to_string().contains("already serving"), "{e}");
}

/// Send one request on a raw connection and hang up after `wait` without reading the reply.
fn send_and_hang_up(home: &Path, req: Value, wait: Duration) {
    let mut s = std::os::unix::net::UnixStream::connect(server::socket_path(home)).unwrap();
    writeln!(s, "{req}").unwrap();
    std::thread::sleep(wait);
}

fn alive(pid: i32) -> bool {
    std::process::Command::new("kill").args(["-0", &pid.to_string()]).status().map(|s| s.success()).unwrap_or(false)
}

#[test]
fn a_client_that_hangs_up_cancels_its_request() {
    let pl = free_port();
    let dir = std::env::temp_dir().join(format!("buer-cancel-{}-{}", std::process::id(), free_port()));
    std::fs::create_dir_all(&dir).unwrap();
    let pidfile = dir.join("job.pid");
    // A long one-shot "image" job that records its pid.
    let job = ModelEntry {
        name: "slow".into(),
        kind: "image".into(),
        enabled: true,
        note: None,
        policy: Policy { cost_mb: 100, transient: true, ..Policy::default() },
        backend: BackendConfig::Command { cmd: vec!["/bin/sh".into(), "-c".into(), format!("echo $$ > {}; exec sleep 60", pidfile.display())], env: BTreeMap::new(), cwd: None },
    };
    let pi = free_port();
    let cfg = ModelsConfig {
        budget_gb: Some(1000.0 / 1024.0),
        reserve_gb: 0.0,
        models: vec![server_entry("llm", "llm", pl, 600, format!("http://127.0.0.1:{pl}/v1")), server_entry("img", "image", pi, 600, format!("http://127.0.0.1:{pi}")), job],
    };
    let (d, sched) = start(cfg);
    let home = d.home.clone();

    // 1. Waiting for memory: the LLM is leased, so the 600 MB image server cannot fit. The
    //    client hangs up; the request leaves the queue instead of waiting out its 30 minutes.
    let lease = server::lease_endpoint(&home, &format!("http://127.0.0.1:{pl}/v1"), Duration::from_secs(30)).unwrap().expect("served");
    let h = {
        let home = home.clone();
        std::thread::spawn(move || send_and_hang_up(&home, json!({"op": "image", "model": "img", "prompt": "a red fox"}), Duration::from_millis(500)))
    };
    let t0 = Instant::now();
    while sched.status()["waiting"] != 1 {
        assert!(t0.elapsed() < Duration::from_secs(5), "never queued");
        std::thread::sleep(Duration::from_millis(20));
    }
    h.join().unwrap();
    let t1 = Instant::now();
    while sched.status()["waiting"] != 0 {
        assert!(t1.elapsed() < Duration::from_secs(3), "still queued after the client hung up");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(sched.status()["log"].as_array().unwrap().iter().any(|l| l.as_str().unwrap_or("").contains("gave up on img")));
    assert_eq!(state(&home, "img")["state"], "unloaded");
    drop(lease);

    // 2. A running job: the client hangs up mid-job and the job's process is stopped.
    send_and_hang_up(&home, json!({"op": "image", "model": "slow", "prompt": "a red fox"}), Duration::from_millis(800));
    let pid: i32 = std::fs::read_to_string(&pidfile).unwrap().trim().parse().unwrap();
    let t2 = Instant::now();
    while alive(pid) {
        assert!(t2.elapsed() < Duration::from_secs(3), "the job outlived its client");
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
