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
    match home() {
        Some(h) => lease_endpoint(&h, endpoint, Duration::from_secs(1800)),
        None => Ok(None),
    }
}

/// Enabled image models in `<home>/models.json`: (name, note).
pub fn image_models(home: &Path) -> Vec<(String, Option<String>)> {
    let Ok(b) = std::fs::read(home.join("models.json")) else { return vec![] };
    let Ok(c) = serde_json::from_slice::<buer_models::config::ModelsConfig>(&b) else { return vec![] };
    c.models.into_iter().filter(|m| m.enabled && m.kind == "image").map(|m| (m.name, m.note)).collect()
}
