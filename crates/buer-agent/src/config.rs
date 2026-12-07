//! Buer configuration (`~/.buer/config.json`), with defaults for the local Qwen server.

use crate::llm::ModelConfig;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SubagentSpec {
    pub name: String,
    pub description: String,
    pub prompt: String,
    /// Tool names this subagent may use (empty = all except `task`).
    #[serde(default)]
    pub tools: Vec<String>,
    #[serde(default)]
    pub model: Option<ModelConfig>,
    #[serde(default)]
    pub max_steps: Option<usize>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VoiceConfig {
    pub tts_dir: PathBuf,
    pub whisper_dir: PathBuf,
    pub voice: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_speed")]
    pub speed: f32,
}

fn default_steps() -> usize {
    8
}
fn default_speed() -> f32 {
    1.05
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    #[serde(skip)]
    pub home: PathBuf,
    #[serde(skip)]
    pub workspace: PathBuf,
    pub model: ModelConfig,
    /// Fast local model for subagents doing narrow, repetitive work (LFM3-VL via the lfm daemon).
    #[serde(default = "default_fast_model")]
    pub fast_model: ModelConfig,
    #[serde(default)]
    pub subagents: Vec<SubagentSpec>,
    /// Directories Buer may write without asking (the workspace and ~/.buer are always allowed).
    #[serde(default)]
    pub writable_roots: Vec<PathBuf>,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    /// Prompt tokens above which older turns are summarised.
    #[serde(default = "default_compact")]
    pub compact_tokens: u64,
    pub voice: VoiceConfig,
    /// Path of the Swift helper used for GUI control and audio.
    #[serde(default)]
    pub mac_helper: Option<PathBuf>,
    #[serde(default)]
    pub discord: DiscordConfig,
    /// What Buer may do without asking in an interactive session (`buer setup`).
    #[serde(default)]
    pub approvals: Approvals,
}

/// `ask`: the front end asks each time (y/N). `allow`: go ahead without asking. Unattended runs
/// (cron) never get either: they refuse what would need asking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Ask {
    #[default]
    Ask,
    Allow,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Approvals {
    /// Shell commands that match the risky list (rm -rf, sudo, git push, …).
    #[serde(default)]
    pub risky_commands: Ask,
    /// Writes outside the workspace and `writable_roots`.
    #[serde(default)]
    pub outside_writes: Ask,
}

/// Discord bot settings. The bot token is not stored here: it comes from BUER_DISCORD_TOKEN
/// or `<home>/discord_token` (mode 600).
#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct DiscordConfig {
    /// User IDs whose messages Buer acts on. Everyone else is ignored.
    #[serde(default)]
    pub allowed_users: Vec<String>,
    /// Guild channels where Buer answers without being mentioned (DMs always work).
    #[serde(default)]
    pub free_channels: Vec<String>,
    /// Channel that receives scheduled-job results.
    #[serde(default)]
    pub notify_channel: Option<String>,
}

pub fn default_fast_model() -> ModelConfig {
    ModelConfig { base_url: "lfm:".into(), model: "LFM3-VL-2B".into(), api_key: None, max_tokens: 1024, temperature: None, timeout_secs: 300 }
}

fn default_max_steps() -> usize {
    40
}
fn default_compact() -> u64 {
    40_000
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"))
}

fn hf_snapshot(repo: &str) -> Option<PathBuf> {
    let d = home_dir().join(".cache/huggingface/hub").join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    std::fs::read_dir(d).ok()?.flatten().map(|e| e.path()).find(|p| p.join("config.json").exists())
}

impl Config {
    pub fn default_for(home: PathBuf) -> Config {
        let h = home_dir();
        let models = std::env::var_os("BUER_MODELS").map(PathBuf::from).unwrap_or_else(|| home.join("models"));
        let tts_dir = [models.join("supertonic-3"), PathBuf::from("/Volumes/Osaka/Buer/models/supertonic-3")].into_iter().find(|p| p.join("onnx").exists()).unwrap_or(models.join("supertonic-3"));
        let whisper_dir = hf_snapshot("openai/whisper-large-v3-turbo").or_else(|| hf_snapshot("openai/whisper-small")).unwrap_or(models.join("whisper"));
        Config {
            workspace: home.join("workspace"),
            model: ModelConfig {
                base_url: std::env::var("BUER_API_BASE").unwrap_or_else(|_| "http://127.0.0.1:23546/v1".into()),
                model: std::env::var("BUER_MODEL").unwrap_or_else(|_| "Qwen4-35B-A3B-FP8".into()),
                api_key: std::env::var("BUER_API_KEY").ok(),
                max_tokens: 8192,
                temperature: Some(0.6),
                timeout_secs: 900,
            },
            fast_model: default_fast_model(),
            subagents: vec![],
            writable_roots: vec![h.join("Documents"), h.join("Desktop"), h.join("Downloads"), std::env::temp_dir()],
            max_steps: default_max_steps(),
            compact_tokens: default_compact(),
            voice: VoiceConfig { tts_dir, whisper_dir, voice: "F1".into(), language: None, steps: 8, speed: 1.05 },
            mac_helper: None,
            discord: DiscordConfig::default(),
            approvals: Approvals::default(),
            home,
        }
    }

    /// Load `<home>/config.json`, writing defaults on first run. `BUER_HOME` overrides the home.
    pub fn load() -> Result<Config> {
        let home = std::env::var_os("BUER_HOME").map(PathBuf::from).unwrap_or_else(|| home_dir().join(".buer"));
        Config::load_from(&home)
    }

    pub fn load_from(home: &Path) -> Result<Config> {
        std::fs::create_dir_all(home).with_context(|| format!("create {}", home.display()))?;
        let path = home.join("config.json");
        let mut cfg = if path.exists() {
            let mut c: Config = serde_json::from_slice(&std::fs::read(&path)?).with_context(|| format!("parse {}", path.display()))?;
            c.home = home.to_path_buf();
            c
        } else {
            let c = Config::default_for(home.to_path_buf());
            std::fs::write(&path, serde_json::to_string_pretty(&c)?)?;
            c
        };
        if let Ok(b) = std::env::var("BUER_API_BASE") {
            cfg.model.base_url = b;
        }
        if let Ok(m) = std::env::var("BUER_MODEL") {
            cfg.model.model = m;
        }
        cfg.workspace = home.join("workspace");
        crate::models::set_home(home);
        for d in ["workspace", "memory", "journal", "inbox", "sessions", "skills"] {
            std::fs::create_dir_all(home.join(d))?;
        }
        Ok(cfg)
    }

    /// Subagent types: configured ones plus those the agent defined at runtime (subagents.json).
    pub fn subagent_types(&self) -> Vec<SubagentSpec> {
        let mut all = self.subagents.clone();
        if let Ok(b) = std::fs::read(self.home.join("subagents.json")) {
            if let Ok(defined) = serde_json::from_slice::<Vec<SubagentSpec>>(&b) {
                for d in defined {
                    if !all.iter().any(|s| s.name == d.name) {
                        all.push(d);
                    }
                }
            }
        }
        all
    }

    /// The approval settings and writable folders as `config.json` has them now, so that a
    /// change made in `buer setup` applies to sessions that are already running.
    pub fn live_policy(&self) -> (Approvals, Vec<PathBuf>) {
        let v: Option<serde_json::Value> = std::fs::read(self.home.join("config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok());
        let approvals = v.as_ref().and_then(|v| serde_json::from_value(v["approvals"].clone()).ok()).unwrap_or_else(|| self.approvals.clone());
        let roots = v.as_ref().and_then(|v| serde_json::from_value(v["writable_roots"].clone()).ok()).unwrap_or_else(|| self.writable_roots.clone());
        (approvals, roots)
    }

    /// Change keys of `config.json` in place (other keys, and values that came from the
    /// environment, are left as they are in the file).
    pub fn patch_file(home: &Path, f: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>)) -> Result<()> {
        let path = home.join("config.json");
        let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("read {}", path.display()))?)?;
        let obj = v.as_object_mut().context("config.json is not an object")?;
        f(obj);
        let tmp = home.join("config.json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(&v)?)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn memory_dir(&self) -> PathBuf {
        self.home.join("memory")
    }
}
