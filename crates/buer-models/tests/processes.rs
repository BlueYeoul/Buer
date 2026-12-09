//! Real processes under the scheduler: the test binary re-runs itself as a "model server"
//! that holds N MB of touched memory and answers HTTP on 127.0.0.1.

use buer_models::backends::Server;
use buer_models::mem::{self, MB};
use buer_models::{MacMemory, Policy, Scheduler};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The fake model server. Runs only when the test binary is re-executed with MEMHOG_PORT.
#[test]
fn memhog_main() {
    let Ok(port) = std::env::var("MEMHOG_PORT") else { return };
    let mb: usize = std::env::var("MEMHOG_MB").unwrap().parse().unwrap();
    if std::env::var("MEMHOG_WORKER").is_ok() {
        // A worker in the same process group, like a Python server's subprocesses.
        let _ = Command::new("sleep").arg("600").spawn();
    }
    std::thread::sleep(Duration::from_millis(300)); // "loading weights"
    let mut weights = vec![0u8; mb * MB as usize];
    for i in (0..weights.len()).step_by(4096) {
        weights[i] = (i % 251) as u8 + 1;
    }
    std::hint::black_box(&mut weights);
    let l = TcpListener::bind(format!("127.0.0.1:{port}")).unwrap();
    for c in l.incoming() {
        let Ok(mut c) = c else { continue };
        let mut buf = [0u8; 1024];
        let _ = c.read(&mut buf);
        let _ = c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
    }
}

fn free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn hog_cmd(port: u16, mb: u64) -> (Vec<String>, Vec<(String, String)>) {
    let exe = std::env::current_exe().unwrap().display().to_string();
    let cmd = vec![exe, "--exact".into(), "memhog_main".into(), "--nocapture".into(), "--test-threads=1".into()];
    let env = vec![("MEMHOG_PORT".into(), port.to_string()), ("MEMHOG_MB".into(), mb.to_string())];
    (cmd, env)
}

fn server(port: u16, mb: u64) -> Arc<Server> {
    let (cmd, env) = hog_cmd(port, mb);
    let mut s = Server::new(cmd, format!("http://127.0.0.1:{port}/health"));
    s.env = env;
    s.endpoint = Some(format!("http://127.0.0.1:{port}"));
    s.ready_timeout = Duration::from_secs(30);
    Arc::new(s)
}

fn up(port: u16) -> bool {
    TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn listener_pid(port: u16) -> Option<i32> {
    let o = Command::new("lsof").args(["-nP", "-t", &format!("-iTCP:{port}"), "-sTCP:LISTEN"]).output().ok()?;
    String::from_utf8_lossy(&o.stdout).lines().next()?.trim().parse().ok()
}

fn model<'a>(st: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    st["models"].as_array().unwrap().iter().find(|m| m["name"] == name).unwrap()
}

fn wait_until(what: &str, f: impl Fn() -> bool) {
    let t = Instant::now();
    while !f() {
        assert!(t.elapsed() < Duration::from_secs(20), "timed out: {what}");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn servers_start_measure_evict_and_stop() {
    let (pa, pb) = (free_port(), free_port());
    // Room for one 600 MB server at a time.
    let s = Scheduler::new(1000 * MB, 0, Box::new(MacMemory));
    let p = Policy { cost_mb: 600, ..Policy::default() };
    s.register("a", "image", p.clone(), server(pa, 600));
    s.register("b", "image", p, server(pb, 600));

    let la = s.acquire("a", Duration::from_secs(30)).unwrap();
    assert_eq!(la.endpoint(), Some(format!("http://127.0.0.1:{pa}").as_str()));
    assert!(up(pa));
    let pid_a = listener_pid(pa).unwrap();
    let st = s.status();
    let measured = model(&st, "a")["measured_mb"].as_u64().unwrap();
    assert!((580..700).contains(&measured), "measured {measured} MB for a 600 MB server");
    println!("a: pid {pid_a}, measured {measured} MB, load {} ms", model(&st, "a")["load_ms"]);
    drop(la);

    // b needs the room: a is stopped (its process is gone), then b starts.
    let lb = s.acquire("b", Duration::from_secs(30)).unwrap();
    assert!(!mem::pid_alive(pid_a), "a's process must be gone");
    assert!(!up(pa) && up(pb));
    let st = s.status();
    assert_eq!(model(&st, "a")["state"], "unloaded");
    assert_eq!(model(&st, "a")["evictions"], 1);
    drop(lb);

    // A crash is noticed on the next tick and the memory is counted as free again.
    let pid_b = listener_pid(pb).unwrap();
    let _ = Command::new("kill").args(["-KILL", &pid_b.to_string()]).status();
    wait_until("b to die", || !mem::pid_alive(pid_b));
    s.tick();
    let st = s.status();
    assert_eq!(model(&st, "b")["state"], "unloaded");
    assert_eq!(st["used_mb"], 0);

    // And it comes back on demand.
    drop(s.acquire("b", Duration::from_secs(30)).unwrap());
    assert!(up(pb));
    s.unload("b").unwrap();
    assert!(!up(pb));
}

#[test]
fn unload_stops_the_whole_process_group() {
    let port = free_port();
    let (cmd, mut env) = hog_cmd(port, 64);
    env.push(("MEMHOG_WORKER".into(), "1".into()));
    let mut sv = Server::new(cmd, format!("http://127.0.0.1:{port}/"));
    sv.env = env;
    let s = Scheduler::new(1000 * MB, 0, Box::new(MacMemory));
    s.register("g", "image", Policy { cost_mb: 64, ..Policy::default() }, Arc::new(sv));
    drop(s.acquire("g", Duration::from_secs(30)).unwrap());
    let pid = listener_pid(port).unwrap();
    let group = |pg: i32| -> Vec<i32> {
        let o = Command::new("pgrep").args(["-g", &pg.to_string()]).output().unwrap();
        String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| l.trim().parse().ok()).collect()
    };
    let members = group(pid);
    assert!(members.len() >= 2, "server and its worker: {members:?}");
    s.unload("g").unwrap();
    wait_until("the group to exit", || group(pid).is_empty());
}

#[test]
fn adopted_server_is_counted_and_stopped_through_its_port() {
    let port = free_port();
    let (cmd, env) = hog_cmd(port, 300);
    // Started by hand, outside the scheduler.
    let mut c = Command::new(&cmd[0]);
    c.args(&cmd[1..]).envs(env.iter().cloned()).stdout(std::process::Stdio::null());
    let mut child = c.spawn().unwrap();
    wait_until("the hand-started server", || up(port));

    let mut sv = Server::new(vec!["/nonexistent".into()], format!("http://127.0.0.1:{port}/"));
    sv.adopt = true;
    let s = Scheduler::new(2000 * MB, 0, Box::new(MacMemory));
    s.register("adopted", "llm", Policy { cost_mb: 100, ..Policy::default() }, Arc::new(sv));
    s.tick();
    let st = s.status();
    assert_eq!(model(&st, "adopted")["state"], "loaded", "{st}");
    let m = model(&st, "adopted")["measured_mb"].as_u64().unwrap();
    assert!(m >= 280, "measured {m} MB");
    assert!(st["used_mb"].as_u64().unwrap() >= 280, "cost follows the measurement");
    s.unload("adopted").unwrap();
    let t = Instant::now();
    while child.try_wait().unwrap().is_none() {
        assert!(t.elapsed() < Duration::from_secs(20), "adopted server still running");
        std::thread::sleep(Duration::from_millis(100));
    }
}

#[test]
fn server_that_dies_during_startup_is_reported() {
    let port = free_port();
    let mut sv = Server::new(vec!["/bin/sh".into(), "-c".into(), "echo bad weights >&2; exit 3".into()], format!("http://127.0.0.1:{port}/"));
    let log = std::env::temp_dir().join(format!("buer-models-test-{port}.log"));
    sv.log = Some(log.clone());
    let s = Scheduler::new(1000 * MB, 0, Box::new(MacMemory));
    s.register("bad", "image", Policy { cost_mb: 10, ..Policy::default() }, Arc::new(sv));
    let e = format!("{:#}", s.acquire("bad", Duration::from_secs(10)).err().unwrap());
    assert!(e.contains("exited during startup") && e.contains(&log.display().to_string()), "{e}");
    assert!(std::fs::read_to_string(&log).unwrap().contains("bad weights"));
    let _ = std::fs::remove_file(log);
}

#[test]
fn a_restarted_scheduler_takes_back_its_server() {
    let port = free_port();
    let pidfile = std::env::temp_dir().join(format!("buer-models-test-{port}.pgid"));
    let make = || {
        let (cmd, env) = hog_cmd(port, 64);
        let mut sv = Server::new(cmd, format!("http://127.0.0.1:{port}/"));
        sv.env = env;
        sv.pidfile = Some(pidfile.clone());
        Arc::new(sv)
    };
    let s1 = Scheduler::new(1000 * MB, 0, Box::new(MacMemory));
    s1.register("m", "image", Policy { cost_mb: 64, ..Policy::default() }, make());
    drop(s1.acquire("m", Duration::from_secs(30)).unwrap());
    let pid = listener_pid(port).unwrap();
    std::mem::forget(s1); // modeld killed: its server keeps running

    // A new scheduler sees the server as its own: loaded, measured, and stoppable.
    let s2 = Scheduler::new(1000 * MB, 0, Box::new(MacMemory));
    s2.register("m", "image", Policy { cost_mb: 64, ..Policy::default() }, make());
    let st = s2.status();
    assert_eq!(model(&st, "m")["state"], "loaded", "{st}");
    assert!(model(&st, "m")["measured_mb"].as_u64().unwrap() >= 60);
    drop(s2.acquire("m", Duration::from_secs(5)).unwrap());
    s2.unload("m").unwrap();
    wait_until("the old server to stop", || !mem::pid_alive(pid));
    assert!(!pidfile.exists());
}

#[test]
fn an_always_on_server_that_crashes_is_restarted_until_it_crash_loops() {
    let port = free_port();
    let s = Scheduler::new(1000 * MB, 0, Box::new(MacMemory));
    s.register("main", "llm", Policy { cost_mb: 100, idle_secs: 0, ..Policy::default() }, server(port, 100));
    s.preload("main", Duration::from_secs(30)).unwrap();
    for round in 1..=4 {
        let pid = listener_pid(port).unwrap();
        let _ = Command::new("kill").args(["-KILL", &pid.to_string()]).status();
        wait_until("the server to die", || !mem::pid_alive(pid));
        s.tick();
        let st = s.status();
        assert_eq!(model(&st, "main")["crashes"], round);
        if round <= 3 {
            // Restarted in the background, without anyone asking for it.
            wait_until("the restart", || up(port) && model(&s.status(), "main")["state"] == "loaded");
            assert_ne!(listener_pid(port), Some(pid));
        } else {
            // A fourth crash within ten minutes: left down (it still starts on demand).
            std::thread::sleep(Duration::from_millis(500));
            assert!(!up(port), "a crash-looping server is not restarted by itself");
            assert_eq!(model(&st, "main")["state"], "unloaded");
            assert!(model(&st, "main")["error"].as_str().unwrap().contains("not restarting"));
        }
    }
    drop(s.acquire("main", Duration::from_secs(30)).unwrap());
    assert!(up(port));
    s.unload("main").unwrap();
}
