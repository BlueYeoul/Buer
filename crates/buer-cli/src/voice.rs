//! Voice I/O for the CLI: lazily loaded Supertonic TTS and Whisper STT, playback and
//! microphone capture through the Swift helper, and the agent's `speak` tool.

use anyhow::{Context, Result};
use buer_agent::config::Config;
use buer_agent::tools::{arg_str, gui::helper, Cx, Tool, ToolOutput};
use buer_voice::{tts, wav, whisper};
use serde_json::{json, Value};
use std::path::PathBuf;
use buer_models::server::Client;
use std::sync::{Arc, Mutex};

pub struct Voice {
    cfg: Config,
    tts: Mutex<Option<Arc<tts::Supertonic>>>,
    stt: Mutex<Option<Arc<whisper::Whisper>>>,
    /// Send work to modeld when it runs (false inside modeld itself).
    remote: bool,
}

impl Voice {
    pub fn new(cfg: Config) -> Arc<Voice> {
        Arc::new(Voice { cfg, tts: Mutex::default(), stt: Mutex::default(), remote: true })
    }

    /// Engines in this process only (modeld's own).
    pub fn local(cfg: Config) -> Arc<Voice> {
        Arc::new(Voice { cfg, tts: Mutex::default(), stt: Mutex::default(), remote: false })
    }

    pub fn tts(&self) -> Result<Arc<tts::Supertonic>> {
        let mut g = self.tts.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(Arc::new(tts::Supertonic::load(&self.cfg.voice.tts_dir).context("TTS unavailable")?));
        }
        Ok(g.clone().unwrap())
    }

    pub fn stt(&self) -> Result<Arc<whisper::Whisper>> {
        let mut g = self.stt.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(Arc::new(whisper::Whisper::load(&self.cfg.voice.whisper_dir).context("STT unavailable")?));
        }
        Ok(g.clone().unwrap())
    }

    /// Drop the engine; its memory is freed once no call is using it.
    pub fn unload_tts(&self) {
        self.tts.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    pub fn unload_stt(&self) {
        self.stt.lock().unwrap_or_else(|e| e.into_inner()).take();
    }

    /// Run `req` in modeld when it is running and serves `model`; None means do it here.
    fn via_modeld(&self, model: &str, req: Value) -> Option<Result<Value>> {
        if !self.remote {
            return None;
        }
        let mut c = Client::connect(&self.cfg.home)?;
        match c.call(req) {
            Err(e) if e.to_string().starts_with(&format!("unknown model `{model}`")) => None,
            r => Some(r),
        }
    }

    /// Load both engines now (voice conversation start), in modeld when it runs.
    pub fn warm(&self) -> Result<()> {
        for m in ["stt", "tts"] {
            if let Some(r) = self.via_modeld(m, json!({"op": "preload", "model": m})) {
                r?;
                continue;
            }
            if m == "stt" { self.stt().map(|_| ())? } else { self.tts().map(|_| ())? }
        }
        Ok(())
    }

    fn scratch(&self, stem: &str, ext: &str) -> Result<PathBuf> {
        let d = self.cfg.home.join("scratch");
        std::fs::create_dir_all(&d)?;
        Ok(d.join(format!("{stem}-{}-{}.{ext}", std::process::id(), chrono::Local::now().format("%H%M%S%6f"))))
    }

    pub fn synthesize(&self, text: &str, voice: Option<&str>, lang: Option<&str>) -> Result<tts::Speech> {
        let out = self.scratch("tts", "wav")?;
        if let Some(r) = self.via_modeld("tts", json!({"op": "tts", "text": text, "voice": voice, "lang": lang, "out": out})) {
            r?;
            let (samples, sample_rate) = wav::read_wav(&out)?;
            let _ = std::fs::remove_file(&out);
            let seconds = samples.len() as f32 / sample_rate as f32;
            return Ok(tts::Speech { samples, sample_rate, seconds });
        }
        self.synthesize_here(text, voice, lang)
    }

    pub fn synthesize_here(&self, text: &str, voice: Option<&str>, lang: Option<&str>) -> Result<tts::Speech> {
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
        let abs = std::path::absolute(path)?;
        if let Some(r) = self.via_modeld("stt", json!({"op": "stt", "path": abs, "language": lang})) {
            let v = r?;
            return Ok(whisper::Transcript { text: v["text"].as_str().unwrap_or("").into(), language: v["language"].as_str().unwrap_or("").into(), tokens: vec![] });
        }
        self.transcribe_here(path, lang)
    }

    pub fn transcribe_here(&self, path: &std::path::Path, lang: Option<&str>) -> Result<whisper::Transcript> {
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
