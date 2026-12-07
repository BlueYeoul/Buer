//! Buer's side of modeld, the model scheduler (`buer models serve`): every model call holds a
//! lease so the scheduler never unloads a model mid-request and can make room for others
//! between requests. Without a running modeld everything works as before, unscheduled.

use anyhow::Result;
use buer_models::server::{lease_endpoint, RemoteLease};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

static HOME: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Set by `Config::load_from`: modeld's socket lives in Buer's home.
pub fn set_home(home: &Path) {
    *HOME.lock().unwrap_or_else(|e| e.into_inner()) = Some(home.to_path_buf());
}

pub fn home() -> Option<PathBuf> {
    HOME.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Hold whatever model serves `endpoint` (an LLM base URL, or `lfm:`) until the lease drops,
/// loading it first if the scheduler had unloaded it. None when modeld is not running or
/// does not know the endpoint.
pub fn hold(endpoint: &str) -> Result<Option<RemoteLease>> {
    let Some(h) = home() else { return Ok(None) };
    let up = || std::os::unix::net::UnixStream::connect(buer_models::server::socket_path(&h)).is_ok();
    if !up() && autostart(&h, endpoint) {
        // modeld was not running (after a reboot, say) but it is the one that starts this
        // model: start it, then lease as usual (which waits for the model to load).
        let t = std::time::Instant::now();
        while t.elapsed() < Duration::from_secs(20) && !up() {
            std::thread::sleep(Duration::from_millis(200));
        }
    }
    lease_endpoint(&h, endpoint, Duration::from_secs(1800))
}

/// Whether `endpoint` is served by a model modeld starts itself (a fastqwen or server entry
/// with a command in models.json).
pub fn managed_by_modeld(home: &Path, endpoint: &str) -> bool {
    let Ok(b) = std::fs::read(home.join("models.json")) else { return false };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&b) else { return false };
    let norm = |u: &str| u.trim_end_matches('/').trim_end_matches("/v1").trim_end_matches('/').replace("localhost", "127.0.0.1");
    let want = norm(endpoint);
    v["models"].as_array().into_iter().flatten().filter(|m| m["enabled"].as_bool().unwrap_or(true)).any(|m| {
        let b = &m["backend"];
        let has_cmd = b["cmd"].as_array().is_some_and(|c| !c.is_empty());
        let url = b["url"].as_str().or_else(|| b["endpoint"].as_str()).map(norm);
        match b["type"].as_str() {
            Some("fastqwen") | Some("server") => has_cmd && url.as_deref() == Some(want.as_str()),
            Some("lfm") => endpoint.starts_with("lfm:"),
            _ => false,
        }
    })
}

/// Start `buer models serve` in the background, detached from this terminal (its own process
/// group, so Ctrl+C in chat does not stop it), logging to `<home>/logs/modeld.log`.
fn autostart(home: &Path, endpoint: &str) -> bool {
    if std::env::var_os("BUER_NO_AUTOSTART").is_some() || !managed_by_modeld(home, endpoint) {
        return false;
    }
    let Ok(exe) = std::env::current_exe() else { return false };
    if exe.file_name().and_then(|n| n.to_str()) != Some("buer") {
        return false; // a test binary or another embedding: never spawn
    }
    static ONCE: Mutex<bool> = Mutex::new(false);
    let mut started = ONCE.lock().unwrap_or_else(|e| e.into_inner());
    if *started {
        return true;
    }
    let logs = home.join("logs");
    let _ = std::fs::create_dir_all(&logs);
    let Ok(log) = std::fs::OpenOptions::new().create(true).append(true).open(logs.join("modeld.log")) else { return false };
    let Ok(log2) = log.try_clone() else { return false };
    use std::os::unix::process::CommandExt;
    let ok = std::process::Command::new(exe)
        .args(["models", "serve"])
        .env("BUER_HOME", home)
        .stdin(std::process::Stdio::null())
        .stdout(log)
        .stderr(log2)
        .process_group(0)
        .spawn()
        .is_ok();
    *started = ok;
    ok
}

/// Enabled image models in `<home>/models.json`: (name, note).
pub fn image_models(home: &Path) -> Vec<(String, Option<String>)> {
    let Ok(b) = std::fs::read(home.join("models.json")) else { return vec![] };
    let Ok(c) = serde_json::from_slice::<buer_models::config::ModelsConfig>(&b) else { return vec![] };
    c.models.into_iter().filter(|m| m.enabled && m.kind == "image").map(|m| (m.name, m.note)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_which_endpoints_modeld_starts() {
        let home = std::env::temp_dir().join(format!("buer-models-auto-{}", std::process::id()));
        std::fs::create_dir_all(&home).unwrap();
        std::fs::write(home.join("models.json"), serde_json::json!({"models": [
            {"name": "qwen", "kind": "llm", "backend": {"type": "fastqwen", "url": "http://127.0.0.1:23546", "cmd": ["fastqwen", "serve"]}},
            {"name": "other", "kind": "llm", "backend": {"type": "external", "endpoint": "http://127.0.0.1:9000/v1"}},
            {"name": "img", "kind": "image", "enabled": false, "backend": {"type": "server", "cmd": ["x"], "health_url": "h", "endpoint": "http://127.0.0.1:7000"}}
        ]}).to_string()).unwrap();
        assert!(managed_by_modeld(&home, "http://127.0.0.1:23546/v1"));
        assert!(managed_by_modeld(&home, "http://localhost:23546/v1/"));
        assert!(!managed_by_modeld(&home, "http://127.0.0.1:9000/v1"), "external: never started by Buer");
        assert!(!managed_by_modeld(&home, "http://127.0.0.1:7000"), "disabled");
        assert!(!managed_by_modeld(&home, "lfm:"));
        assert!(!autostart(&home, "http://127.0.0.1:23546/v1"), "a test binary never spawns modeld");
        let _ = std::fs::remove_dir_all(home);
    }
}
