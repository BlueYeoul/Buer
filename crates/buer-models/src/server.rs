//! The `modeld` wire protocol: newline-delimited JSON over a Unix socket.
//!
//! Requests: `{"op":"status"}`, `{"op":"acquire","model":M,"timeout_secs":S}`,
//! `{"op":"release","model":M}`, `{"op":"preload","model":M}`, `{"op":"unload","model":M}`,
//! plus operations the host adds (speech, transcription, images). A lease taken with
//! `acquire` lasts until `release` or until the connection closes, so a client that dies
//! never leaves a model pinned.

use crate::sched::{Lease, Scheduler};
use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Set when the client that sent a request goes away: long operations (waiting for memory,
/// generating an image) stop instead of finishing for nobody.
pub type Cancel = Arc<AtomicBool>;

/// Extra operations: return None for ops it does not know.
pub type Handler = Arc<dyn Fn(&Value, &Arc<Scheduler>, &Cancel) -> Option<Result<Value>> + Send + Sync>;

pub fn socket_path(home: &Path) -> PathBuf {
    home.join("modeld.sock")
}

pub fn serve(sched: Arc<Scheduler>, socket: &Path, extra: Handler) -> Result<()> {
    if socket.exists() {
        if UnixStream::connect(socket).is_ok() {
            bail!("another modeld is already serving {}", socket.display());
        }
        std::fs::remove_file(socket)?;
    }
    let listener = UnixListener::bind(socket).with_context(|| format!("bind {}", socket.display()))?;
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(socket, std::fs::Permissions::from_mode(0o600))?;
    for conn in listener.incoming() {
        let Ok(conn) = conn else { continue };
        let (sched, extra) = (sched.clone(), extra.clone());
        std::thread::spawn(move || session(conn, sched, extra));
    }
    Ok(())
}

fn session(conn: UnixStream, sched: Arc<Scheduler>, extra: Handler) {
    let Ok(mut out) = conn.try_clone() else { return };
    let mut leases: Vec<Lease> = vec![];
    for line in BufReader::new(conn).lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let cancel: Cancel = Default::default();
        let watch = watch_hangup(&out, &cancel);
        let reply = match serde_json::from_str::<Value>(&line) {
            Err(e) => json!({"ok": false, "error": format!("bad request: {e}")}),
            Ok(req) => match handle(&req, &sched, &extra, &mut leases, &cancel) {
                Ok(mut v) => {
                    if !v.is_object() {
                        v = json!({"result": v});
                    }
                    v["ok"] = json!(true);
                    v
                }
                Err(e) => json!({"ok": false, "error": format!("{e:#}")}),
            },
        };
        if let Some((done, h)) = watch {
            done.store(true, Ordering::Relaxed);
            let _ = h.join();
        }
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        if writeln!(out, "{reply}").is_err() {
            break;
        }
    }
    // Connection closed: every lease it held is returned here.
    drop(leases);
}

/// Watch a connection while its request is handled: when the client hangs up (EOF, seen
/// with a non-consuming peek), set `cancel`. Returns the stop flag and the thread.
fn watch_hangup(conn: &UnixStream, cancel: &Cancel) -> Option<(Arc<AtomicBool>, std::thread::JoinHandle<()>)> {
    use std::os::fd::AsRawFd;
    let conn = conn.try_clone().ok()?;
    let (done, c2) = (Arc::new(AtomicBool::new(false)), cancel.clone());
    let done2 = done.clone();
    let h = std::thread::spawn(move || {
        let mut b = [0u8; 1];
        while !done2.load(Ordering::Relaxed) {
            let n = unsafe { libc::recv(conn.as_raw_fd(), b.as_mut_ptr().cast(), 1, libc::MSG_PEEK | libc::MSG_DONTWAIT) };
            if n == 0 || (n < 0 && !matches!(std::io::Error::last_os_error().raw_os_error(), Some(libc::EAGAIN) | Some(libc::EINTR))) {
                c2.store(true, Ordering::Relaxed);
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
    });
    Some((done, h))
}

fn handle(req: &Value, sched: &Arc<Scheduler>, extra: &Handler, leases: &mut Vec<Lease>, cancel: &Cancel) -> Result<Value> {
    let op = req["op"].as_str().unwrap_or("");
    let model = || req["model"].as_str().context("model is required");
    let timeout = Duration::from_secs(req["timeout_secs"].as_u64().unwrap_or(600));
    match op {
        "ping" => Ok(json!({"pid": std::process::id()})),
        "status" => Ok(sched.status()),
        "job" => Ok(sched.job(req["id"].as_str().context("id is required")?)),
        "acquire" => {
            let name = match req["endpoint"].as_str() {
                Some(ep) => sched.find_endpoint(ep).with_context(|| format!("unknown model: nothing registered serves {ep}"))?,
                None => model()?.to_string(),
            };
            let l = sched.acquire_cancellable(&name, timeout, Some(cancel))?;
            let ep = l.endpoint().map(String::from);
            leases.push(l);
            Ok(json!({"model": name, "endpoint": ep}))
        }
        "release" => {
            let m = model()?;
            match leases.iter().position(|l| l.name() == m) {
                Some(i) => {
                    leases.remove(i);
                    Ok(json!({}))
                }
                None => bail!("no lease on `{m}` in this connection"),
            }
        }
        "preload" => sched.acquire_cancellable(model()?, timeout, Some(cancel)).map(|_| json!({})),
        "unload" => sched.unload(model()?).map(|_| json!({})),
        _ => extra(req, sched, cancel).unwrap_or_else(|| bail!("unknown op `{op}`")),
    }
}

pub struct Client {
    out: UnixStream,
    inp: BufReader<UnixStream>,
}

impl Client {
    /// Connect to a running modeld, or None.
    pub fn connect(home: &Path) -> Option<Client> {
        let s = UnixStream::connect(socket_path(home)).ok()?;
        let inp = BufReader::new(s.try_clone().ok()?);
        Some(Client { out: s, inp })
    }

    /// A handle that can hang up this connection from another thread (modeld then cancels
    /// the request in flight).
    pub fn hangup_handle(&self) -> Result<UnixStream> {
        Ok(self.out.try_clone()?)
    }

    pub fn call(&mut self, req: Value) -> Result<Value> {
        writeln!(self.out, "{req}")?;
        let mut line = String::new();
        self.inp.read_line(&mut line)?;
        if line.is_empty() {
            bail!("modeld closed the connection");
        }
        let v: Value = serde_json::from_str(&line)?;
        if v["ok"] != json!(true) {
            bail!("{}", v["error"].as_str().unwrap_or("modeld error"));
        }
        Ok(v)
    }
}

/// A lease held through modeld. Dropping it closes the connection, which returns the lease.
pub struct RemoteLease {
    _client: Client,
    pub endpoint: Option<String>,
}

/// Lease `model` through modeld. Ok(None) when modeld is not running or does not manage
/// that model, so callers fall back to using it directly.
pub fn lease(home: &Path, model: &str, timeout: Duration) -> Result<Option<RemoteLease>> {
    lease_by(home, json!({"op": "acquire", "model": model, "timeout_secs": timeout.as_secs()}))
}

/// Lease whatever model serves `endpoint` (an LLM base URL, or `lfm:`).
pub fn lease_endpoint(home: &Path, endpoint: &str, timeout: Duration) -> Result<Option<RemoteLease>> {
    lease_by(home, json!({"op": "acquire", "endpoint": endpoint, "timeout_secs": timeout.as_secs()}))
}

fn lease_by(home: &Path, req: Value) -> Result<Option<RemoteLease>> {
    let Some(mut c) = Client::connect(home) else { return Ok(None) };
    match c.call(req) {
        Ok(v) => Ok(Some(RemoteLease { endpoint: v["endpoint"].as_str().map(String::from), _client: c })),
        Err(e) if e.to_string().starts_with("unknown model") => Ok(None),
        Err(e) => Err(e),
    }
}
