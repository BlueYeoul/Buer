//! `<home>/models.json`: the memory budget and the models Buer may load.

use crate::backends::{which, External, Fastqwen, Job, Lfm, Server};
use crate::mem::{self, MB};
use crate::qwen;
use crate::sched::{Backend, Policy, Scheduler};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelsConfig {
    /// Automatic budgets keep the system reserve and an app allowance of up to 8 GiB.
    #[serde(default)]
    pub budget_gb: Option<f64>,
    /// System memory the scheduler keeps free (it unloads idle models below this).
    #[serde(default = "default_reserve")]
    pub reserve_gb: f64,
    pub models: Vec<ModelEntry>,
}

fn default_reserve() -> f64 {
    4.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub kind: String,
    #[serde(default = "yes")]
    pub enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(flatten)]
    pub policy: Policy,
    pub backend: BackendConfig,
}

fn yes() -> bool {
    true
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum BackendConfig {
    /// An engine built into the process that runs the scheduler (Supertonic TTS, Whisper STT).
    Builtin,
    /// The lfm daemon (LFM3-VL / d1).
    Lfm {
        #[serde(default)]
        socket: Option<PathBuf>,
        #[serde(default = "default_warm")]
        warm: String,
    },
    /// A server process Buer starts and stops.
    Server {
        cmd: Vec<String>,
        health_url: String,
        #[serde(default)]
        endpoint: Option<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
        #[serde(default)]
        cwd: Option<PathBuf>,
        #[serde(default = "default_ready")]
        ready_timeout_secs: u64,
        /// Take over a server that is already running (started by hand).
        #[serde(default)]
        adopt: bool,
    },
    /// Something you run yourself: counted, never started or stopped.
    External {
        #[serde(default)]
        health_url: Option<String>,
        #[serde(default)]
        process: Option<String>,
        #[serde(default)]
        endpoint: Option<String>,
    },
    /// fastqwen with partial unload: Buer releases its deepest layers' weights to make room
    /// (caches kept) and the next request restores them. `cmd` lets Buer also start/stop it.
    Fastqwen {
        url: String,
        #[serde(default = "default_keep")]
        keep_layers: u32,
        #[serde(default)]
        drop: bool,
        /// Set to let Buer stop and restart it too (`buer models manage`), not only release layers.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cmd: Option<Vec<String>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cwd: Option<PathBuf>,
    },
    /// A command run per job ({prompt} {out} {width} {height} {steps} {seed} are filled in).
    Command {
        cmd: Vec<String>,
        #[serde(default)]
        env: BTreeMap<String, String>,
        #[serde(default)]
        cwd: Option<PathBuf>,
    },
}

fn default_keep() -> u32 {
    4
}
fn default_warm() -> String {
    "all".into()
}
fn default_ready() -> u64 {
    300
}

/// A program installed next to this one (`buer-image` beside `buer`), else its bare name.
fn sibling_bin(name: &str) -> String {
    std::env::current_exe()
        .ok()
        .and_then(|e| std::fs::canonicalize(e).ok())
        .and_then(|e| e.parent().map(|d| d.join(name)))
        .filter(|p| p.exists())
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| name.to_string())
}

/// A diffusers snapshot in the Hugging Face cache (`org--name`), if its transformer is there.
fn hf_snapshot(repo: &str) -> Option<PathBuf> {
    let hf = std::env::var_os("HF_HOME").map(PathBuf::from).or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface")))?;
    let repo = hf.join(format!("hub/models--{repo}"));
    let rev = std::fs::read_to_string(repo.join("refs/main")).ok()?;
    let p = repo.join("snapshots").join(rev.trim());
    p.join("transformer").is_dir().then_some(p)
}

/// The Krea 2 Turbo snapshot in the Hugging Face cache, if downloaded.
pub fn krea2_weights() -> Option<PathBuf> {
    hf_snapshot("krea--Krea-2-Turbo")
}

/// The Qwen-Image 2.1 snapshot in the Hugging Face cache, if downloaded (complete: the
/// transformer's weight files are present, not only its index).
pub fn qwen_image_weights() -> Option<PathBuf> {
    hf_snapshot("Qwen--Qwen-Image-2.1").filter(|p| std::fs::read_dir(p.join("transformer")).map(|d| d.filter_map(|e| e.ok()).filter(|e| e.path().extension().is_some_and(|x| x == "safetensors")).count() >= 2).unwrap_or(false))
}

/// Image models that buer-image serves: (models.json name, weights).
pub fn image_engine_weights(name: &str) -> Option<PathBuf> {
    match name {
        "krea2" => krea2_weights(),
        "qwen-image" => qwen_image_weights(),
        _ => None,
    }
}

/// fastqwen installed by install.sh (`~/.buer/bin/fastqwen`) and its weights: the first of
/// `$FASTQWEN_MODEL`, `~/.buer/models/Qwen4-35B-A3B-FP8` and `~/Models/Qwen4-35B-A3B-FP8`
/// that holds a config.json.
pub fn fastqwen_install(home: &Path) -> Option<(PathBuf, PathBuf)> {
    let bin = home.join("bin/fastqwen");
    if !bin.is_file() {
        return None;
    }
    let user = std::env::var_os("HOME").map(PathBuf::from)?;
    let model = std::env::var_os("FASTQWEN_MODEL")
        .map(PathBuf::from)
        .into_iter()
        .chain([home.join("models/Qwen4-35B-A3B-FP8"), user.join("Models/Qwen4-35B-A3B-FP8")])
        .find(|d| d.join("config.json").is_file())?;
    Some((bin, model))
}

/// The managed qwen entry: modeld starts fastqwen, releases its deepest layers when memory
/// is short, stops it only if that is not enough, and restarts it if it crashes. It runs with
/// the multilingual output head (`--lm-head-fix`) and, when `<buer home>/adapters/qwen` holds
/// an adapter set (adapter.json), with that LoRA (`--lora`).
pub fn managed_fastqwen(bin: &Path, model: &Path, base: &str) -> ModelEntry {
    let url = base.trim_end_matches('/').trim_end_matches("/v1").to_string();
    let port = url.rsplit(':').next().filter(|p| p.chars().all(|c| c.is_ascii_digit())).unwrap_or("23546").to_string();
    let mut cmd = vec![bin.display().to_string(), "serve".into(), "-m".into(), model.display().to_string(), "--draft".into(), "mtp".into(), "--port".into(), port, "--pin-weights".into(), "--lm-head-fix".into()];
    if let Some(adapter) = bin.parent().and_then(Path::parent).map(|home| home.join("adapters/qwen")).filter(|d| d.join("adapter.json").is_file()) {
        cmd.extend(["--lora".into(), adapter.display().to_string()]);
    }
    ModelEntry {
        name: "qwen".into(),
        kind: "llm".into(),
        enabled: true,
        note: Some("Main LLM (fastqwen, installed by install.sh). Buer starts it, releases its deepest layers when memory is needed (restored on the next request), stops it only if that is not enough, and restarts it if it crashes.".into()),
        policy: Policy { cost_mb: qwen::FP8_MB, priority: 10, idle_secs: 0, pinned: false, transient: false },
        backend: BackendConfig::Fastqwen {
            url,
            keep_layers: default_keep(),
            drop: false,
            cmd: Some(cmd),
            cwd: None,
        },
    }
}

pub fn lfm_socket() -> PathBuf {
    if let Some(p) = std::env::var_os("LFM_SOCKET_PATH") {
        return PathBuf::from(p);
    }
    use std::os::unix::fs::MetadataExt;
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"));
    let uid = std::fs::metadata(home).map(|m| m.uid()).unwrap_or(501);
    PathBuf::from(format!("/tmp/lfmd-{uid}.sock"))
}

impl ModelEntry {
    pub fn qwen_model_env(&self) -> Option<&str> {
        match &self.backend {
            BackendConfig::Server { env, .. } => env.get("FASTQWEN_MODEL").map(String::as_str),
            _ => None,
        }
    }

    pub fn qwen_command(&self) -> Option<(&[String], Option<&Path>)> {
        if self.name != "qwen" { return None; }
        match &self.backend {
            BackendConfig::Fastqwen { cmd: Some(cmd), cwd, .. } | BackendConfig::Server { cmd, cwd, .. }
                if qwen::is_serve(cmd) => Some((cmd, cwd.as_deref())),
            _ => None,
        }
    }
}

impl ModelsConfig {
    /// Defaults for this machine: the local Qwen server (observed), the lfm daemon, the
    /// built-in voice engines, and disabled templates for image models.
    pub fn defaults(llm_base: &str) -> ModelsConfig {
        Self::defaults_in(llm_base, None)
    }

    /// Defaults; with `home`, a fastqwen that install.sh put there (and its weights) becomes
    /// a model Buer starts itself, unless a server already answers at `llm_base`.
    pub fn defaults_in(llm_base: &str, home: Option<&Path>) -> ModelsConfig {
        let base = llm_base.trim_end_matches('/');
        let p = |cost_mb, priority, idle_secs| Policy { cost_mb, priority, idle_secs, pinned: false, transient: false };
        let running = Fastqwen::supported(base.trim_end_matches("/v1"));
        let installed = if running { None } else { home.and_then(fastqwen_install) };
        ModelsConfig {
            budget_gb: None,
            reserve_gb: default_reserve(),
            models: vec![
                if let Some((bin, model)) = installed {
                    managed_fastqwen(&bin, &model, base)
                } else if running {
                    ModelEntry {
                        name: "qwen".into(),
                        kind: "llm".into(),
                        enabled: true,
                        note: Some("Main LLM (fastqwen, started by hand). To make room Buer releases its deepest layers' weights; the next request restores them.".into()),
                        policy: p(40_000, 10, 0),
                        backend: BackendConfig::Fastqwen { url: base.trim_end_matches("/v1").into(), keep_layers: default_keep(), drop: false, cmd: None, cwd: None },
                    }
                } else {
                    ModelEntry {
                        name: "qwen".into(),
                        kind: "llm".into(),
                        enabled: true,
                        note: Some("Main LLM, started by hand: Buer counts it but does not stop it. Switch with `buer models manage qwen`.".into()),
                        policy: p(36_000, 10, 0),
                        backend: BackendConfig::External { health_url: Some(format!("{base}/models")), process: Some("fastqwen serve".into()), endpoint: Some(base.into()) },
                    }
                },
                ModelEntry { name: "lfm".into(), kind: "vision".into(), enabled: true, note: None, policy: p(2_550, 2, 300), backend: BackendConfig::Lfm { socket: None, warm: "lfm3".into() } },
                ModelEntry { name: "tts".into(), kind: "tts".into(), enabled: true, note: None, policy: p(1_150, 3, 900), backend: BackendConfig::Builtin },
                ModelEntry { name: "stt".into(), kind: "stt".into(), enabled: true, note: None, policy: p(4_700, 3, 900), backend: BackendConfig::Builtin },
                ModelEntry {
                    name: "qwen-image".into(),
                    kind: "image".into(),
                    enabled: qwen_image_weights().is_some(),
                    note: Some("Qwen-Image 2.1 on Buer's own Metal engine (buer-image): 40 steps, text keys and values cached once per prompt, DiT in int8; about 70 s for 1024x1024 on an M5 Pro once loaded (36 GB resident, 45 GB peak). Also edits images (pass images): about 2 minutes at 1024x1024, 47 GB peak with two images. Weights: hf download Qwen/Qwen-Image-2.1 (33 GB).".into()),
                    policy: Policy { cost_mb: 46_000, priority: 0, idle_secs: 600, pinned: false, transient: false },
                    backend: BackendConfig::Server {
                        cmd: vec![sibling_bin("buer-image"), "serve".into(), "--model".into(), "qwen-image".into(), "--port".into(), "7862".into(), "--int8".into()],
                        health_url: "http://127.0.0.1:7862/health".into(),
                        endpoint: Some("http://127.0.0.1:7862".into()),
                        env: BTreeMap::new(),
                        cwd: None,
                        ready_timeout_secs: 900,
                        adopt: false,
                    },
                },
                ModelEntry {
                    name: "krea2".into(),
                    kind: "image".into(),
                    enabled: krea2_weights().is_some(),
                    note: Some("Krea 2 Turbo on Buer's own Metal engine (buer-image): 8 steps, about 35 s for 1024x1024 on an M5 Pro once loaded. Weights: hf download krea/Krea-2-Turbo (33 GB).".into()),
                    policy: Policy { cost_mb: 36_000, priority: 0, idle_secs: 600, pinned: false, transient: false },
                    backend: BackendConfig::Server {
                        cmd: vec![sibling_bin("buer-image"), "serve".into(), "--model".into(), "krea2".into(), "--port".into(), "7861".into()],
                        health_url: "http://127.0.0.1:7861/health".into(),
                        endpoint: Some("http://127.0.0.1:7861".into()),
                        env: BTreeMap::new(),
                        cwd: None,
                        ready_timeout_secs: 900,
                        adopt: false,
                    },
                },
            ],
        }
    }

    /// Load `<home>/models.json`, writing the defaults on first use.
    pub fn load(home: &Path, llm_base: &str) -> Result<ModelsConfig> {
        let path = home.join("models.json");
        if path.exists() {
            return serde_json::from_slice(&std::fs::read(&path)?).with_context(|| format!("parse {}", path.display()));
        }
        let c = ModelsConfig::defaults_in(llm_base, Some(home));
        std::fs::create_dir_all(home)?;
        std::fs::write(&path, serde_json::to_string_pretty(&c)?)?;
        Ok(c)
    }

    pub fn save(&self, home: &Path) -> Result<()> {
        std::fs::write(home.join("models.json"), serde_json::to_string_pretty(self)?)?;
        Ok(())
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_for(mem::physical_bytes())
    }

    fn budget_for(&self, physical: u64) -> u64 {
        match self.budget_gb {
            Some(g) => (g * 1024.0) as u64 * MB,
            None => {
                let usable = physical.saturating_sub(self.reserve_bytes());
                let normal = usable.saturating_sub(8192 * MB);
                if self.models.iter().any(|m| m.enabled && m.qwen_command().is_some()) {
                    normal.max(usable.min(qwen::MIN_STREAM_MB * MB))
                } else { normal }
            }
        }
    }

    pub fn qwen_budget(&self) -> u64 {
        let physical = mem::physical_bytes();
        self.budget_for(physical).min(physical.saturating_sub(self.reserve_bytes()))
    }

    pub fn reserve_bytes(&self) -> u64 {
        (self.reserve_gb * 1024.0) as u64 * MB
    }

    pub fn entry(&self, name: &str) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.name == name)
    }

    /// Build the scheduler. `builtin` supplies backends for `type: builtin` entries.
    pub fn build(&self, home: &Path, builtin: &dyn Fn(&str) -> Option<Arc<dyn Backend>>) -> Arc<Scheduler> {
        let budget = self.budget_bytes();
        let qwen_budget = self.qwen_budget();
        let s = Scheduler::new(budget, self.reserve_bytes(), Box::new(crate::MacMemory));
        let logs = home.join("logs");
        let _ = std::fs::create_dir_all(&logs);
        for m in self.models.iter().filter(|m| m.enabled) {
            let mut policy = m.policy.clone();
            let configure = |sv: &mut Server, cost: &mut u64| {
                if m.qwen_command().is_some() { sv.prepare_qwen = qwen::configure(&mut sv.cmd, cost, qwen_budget, m.qwen_model_env()); }
            };
            let backend: Option<Arc<dyn Backend>> = match &m.backend {
                BackendConfig::Builtin => builtin(&m.name),
                BackendConfig::Lfm { socket, warm } => Some(Arc::new(Lfm {
                    socket: socket.clone().unwrap_or_else(lfm_socket),
                    lfm_binary: which("lfm").or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/bin/lfm")).filter(|p| p.exists())),
                    warm: warm.clone(),
                })),
                BackendConfig::Server { cmd, health_url, endpoint, env, cwd, ready_timeout_secs, adopt } => {
                    let mut sv = Server::new(cmd.clone(), health_url.clone());
                    sv.endpoint = endpoint.clone();
                    sv.env = env.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                    sv.cwd = cwd.clone();
                    sv.ready_timeout = Duration::from_secs(*ready_timeout_secs);
                    sv.log = Some(logs.join(format!("{}.log", m.name)));
                    sv.adopt = *adopt;
                    sv.pidfile = Some(home.join("run").join(format!("{}.pgid", m.name)));
                    configure(&mut sv, &mut policy.cost_mb);
                    Some(Arc::new(sv))
                }
                BackendConfig::External { health_url, process, endpoint } => Some(Arc::new(External { health_url: health_url.clone(), process: process.clone(), endpoint: endpoint.clone() })),
                BackendConfig::Fastqwen { url, keep_layers, drop, cmd, cwd } => {
                    let url = url.trim_end_matches('/').trim_end_matches("/v1").to_string();
                    let server = cmd.as_ref().map(|cmd| {
                        let mut sv = Server::new(cmd.clone(), format!("{url}/health"));
                        sv.endpoint = Some(format!("{url}/v1"));
                        sv.ready_timeout = Duration::from_secs(600);
                        sv.log = Some(logs.join(format!("{}.log", m.name)));
                        sv.adopt = true;
                        sv.cwd = cwd.clone();
                        sv.pidfile = Some(home.join("run").join(format!("{}.pgid", m.name)));
                        configure(&mut sv, &mut policy.cost_mb);
                        sv
                    });
                    Some(Arc::new(Fastqwen { url, keep_layers: *keep_layers, drop: *drop, server }) as Arc<dyn Backend>)
                }
                BackendConfig::Command { cmd, .. } => Some(Arc::new(Job { program: cmd.first().cloned().unwrap_or_default() })),
            };
            if let Some(b) = backend {
                s.register(&m.name, &m.kind, policy, b);
            }
        }
        s
    }
}

/// Fill a command template's placeholders.
pub fn fill(cmd: &[String], vars: &[(&str, String)]) -> Vec<String> {
    cmd.iter()
        .map(|a| {
            let mut a = a.clone();
            for (k, v) in vars {
                a = a.replace(&format!("{{{k}}}"), v);
            }
            a
        })
        .collect()
}

#[cfg(test)]
mod install_tests {
    use super::*;

    #[test]
    fn automatic_budget_preserves_the_reserve_and_fits_streaming_on_a_16_gib_mac() {
        let qwen = managed_fastqwen(Path::new("/bin/fastqwen"), Path::new("weights"), "http://localhost:9");
        let mut cfg = ModelsConfig { budget_gb: None, reserve_gb: 4.0, models: vec![qwen] };
        let gib = 1024 * MB;
        for (ram, budget) in [(8, 4), (16, 10), (32, 20), (48, 36), (64, 52)] {
            assert_eq!(cfg.budget_for(ram * gib), budget * gib);
        }
        cfg.budget_gb = Some(3.0);
        assert_eq!(cfg.budget_for(16 * gib), 3 * gib);
    }

    #[test]
    fn an_installed_fastqwen_becomes_a_managed_model() {
        let home = std::env::temp_dir().join(format!("buer-fq-install-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&home);
        let base = "http://127.0.0.1:9/v1"; // nothing answers here
        std::fs::create_dir_all(home.join("bin")).unwrap();
        std::fs::write(home.join("bin/fastqwen"), "").unwrap();
        let model = home.join("models/Qwen4-35B-A3B-FP8");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::write(model.join("config.json"), "{}").unwrap();
        let c = ModelsConfig::defaults_in(base, Some(&home));
        let q = &c.models[0];
        assert_eq!((q.name.as_str(), q.policy.idle_secs), ("qwen", 0), "always on, so a crash is restarted");
        match &q.backend {
            BackendConfig::Fastqwen { url, cmd: Some(cmd), .. } => {
                assert_eq!(url, "http://127.0.0.1:9");
                assert_eq!(cmd[0], home.join("bin/fastqwen").display().to_string());
                assert!(cmd.windows(2).any(|w| w[0] == "-m" && w[1] == model.display().to_string()));
                assert!(cmd.windows(2).any(|w| w[0] == "--port" && w[1] == "9"));
                assert!(cmd.contains(&"--lm-head-fix".to_string()));
                assert!(!cmd.contains(&"--lora".to_string()), "no adapter installed");
            }
            b => panic!("expected a managed fastqwen, got {b:?}"),
        }
        // an adapter set in <home>/adapters/qwen is applied
        std::fs::create_dir_all(home.join("adapters/qwen")).unwrap();
        std::fs::write(home.join("adapters/qwen/adapter.json"), "{}").unwrap();
        let c = ModelsConfig::defaults_in(base, Some(&home));
        match &c.models[0].backend {
            BackendConfig::Fastqwen { cmd: Some(cmd), .. } => {
                assert!(cmd.windows(2).any(|w| w[0] == "--lora" && w[1] == home.join("adapters/qwen").display().to_string()));
            }
            b => panic!("expected a managed fastqwen, got {b:?}"),
        }
        let _ = std::fs::remove_dir_all(&home);
    }
}
