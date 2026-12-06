//! Voice I/O for the CLI: lazily loaded Supertonic TTS and Whisper STT, playback and
//! microphone capture through the Swift helper, and the agent's `speak` tool.

use anyhow::{Context, Result};
use buer_agent::config::Config;
use buer_agent::tools::{arg_str, gui::helper, Cx, Tool, ToolOutput};
use buer_voice::{tts, wav, whisper};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

pub struct Voice {
    cfg: Config,
    tts: OnceLock<Result<tts::Supertonic, String>>,
    stt: OnceLock<Result<whisper::Whisper, String>>,
}

impl Voice {
    pub fn new(cfg: Config) -> Arc<Voice> {
        Arc::new(Voice { cfg, tts: OnceLock::new(), stt: OnceLock::new() })
    }

    pub fn tts(&self) -> Result<&tts::Supertonic> {
        self.tts.get_or_init(|| tts::Supertonic::load(&self.cfg.voice.tts_dir).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("TTS unavailable: {e}"))
    }

    pub fn stt(&self) -> Result<&whisper::Whisper> {
        self.stt.get_or_init(|| whisper::Whisper::load(&self.cfg.voice.whisper_dir).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow::anyhow!("STT unavailable: {e}"))
    }

    pub fn synthesize(&self, text: &str, voice: Option<&str>, lang: Option<&str>) -> Result<tts::Speech> {
        let opts = tts::Options {
            voice: voice.unwrap_or(&self.cfg.voice.voice).to_string(),
            lang: lang.map(String::from).or(self.cfg.voice.language.clone()),
            steps: self.cfg.voice.steps,
            speed: self.cfg.voice.speed,
            ..Default::default()
        };
        self.tts()?.synthesize(text, &opts)
    }

    pub fn speak(&self, text: &str) -> Result<f32> {
        let s = self.synthesize(&strip_markdown(text), None, None)?;
        let path = self.cfg.home.join("scratch").join(format!("say-{}.wav", std::process::id()));
        std::fs::create_dir_all(path.parent().unwrap())?;
        wav::write_wav(&path, &s.samples, s.sample_rate)?;
        play(&path)?;
        let _ = std::fs::remove_file(&path);
        Ok(s.seconds)
    }

    pub fn transcribe_file(&self, path: &std::path::Path, lang: Option<&str>) -> Result<whisper::Transcript> {
        let (x, rate) = wav::read_wav(path)?;
        let audio = wav::resample(&x, rate, whisper::SAMPLE_RATE);
        self.stt()?.transcribe(&audio, &whisper::DecodeOptions { language: lang.map(String::from), ..Default::default() })
    }

    /// Record one utterance from the microphone (stops after trailing silence).
    pub fn record(&self, max_secs: f32) -> Result<Option<PathBuf>> {
        let path = self.cfg.home.join("scratch").join(format!("mic-{}.wav", chrono::Local::now().format("%H%M%S%3f")));
        std::fs::create_dir_all(path.parent().unwrap())?;
        let p = path.to_string_lossy().to_string();
        let r = helper(&["record", "--out", &p, "--max", &max_secs.to_string(), "--silence", "1.0", "--wait", "10"])?;
        Ok(r["speech"].as_bool().unwrap_or(false).then_some(path))
    }
}

pub fn play(path: &std::path::Path) -> Result<()> {
    let st = std::process::Command::new("/usr/bin/afplay").arg(path).status().context("afplay")?;
    anyhow::ensure!(st.success(), "audio playback failed");
    Ok(())
}

/// Remove markdown decoration and code blocks before reading text aloud.
pub fn strip_markdown(s: &str) -> String {
    let mut out = String::new();
    let mut in_code = false;
    for line in s.lines() {
        if line.trim_start().starts_with("```") {
            in_code = !in_code;
            if in_code {
                out.push_str(" (code omitted) ");
            }
            continue;
        }
        if in_code {
            continue;
        }
        let l = line.trim_start_matches(['#', '>', '-', '*', ' ']).replace("**", "").replace('`', "").replace('*', "");
        if !l.trim().is_empty() {
            out.push_str(l.trim());
            out.push('\n');
        }
    }
    out
}

pub struct SpeakTool(pub Arc<Voice>);
impl Tool for SpeakTool {
    fn name(&self) -> &str {
        "speak"
    }
    fn description(&self) -> String {
        "Say something aloud through the speakers with Buer's voice (local Supertonic TTS). Use for announcements and reminders; keep it short.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]})
    }
    fn run(&self, args: &Value, _: &Cx) -> Result<ToolOutput> {
        let secs = self.0.speak(arg_str(args, "text")?)?;
        Ok(ToolOutput::text(format!("Spoke {secs:.1}s of audio.")))
    }
}

pub struct TranscribeTool(pub Arc<Voice>);
impl Tool for TranscribeTool {
    fn name(&self) -> &str {
        "transcribe"
    }
    fn description(&self) -> String {
        "Transcribe an audio file (wav) to text with local Whisper.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"path": {"type": "string"}, "language": {"type": "string"}}, "required": ["path"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let t = self.0.transcribe_file(&cx.resolve(arg_str(args, "path")?), args.get("language").and_then(|v| v.as_str()))?;
        Ok(ToolOutput::text(format!("[{}] {}", t.language, t.text)))
    }
}
