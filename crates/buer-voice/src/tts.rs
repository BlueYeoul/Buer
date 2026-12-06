//! Supertonic-3 text-to-speech: text normalisation, duration prediction, text encoding,
//! flow-matching denoising and vocoding, all executed by `buer-onnx`.

use anyhow::{bail, ensure, Context, Result};
use buer_onnx::{Model, Tensor};
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

pub const LANGUAGES: &[&str] = &[
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt",
    "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
];

pub struct Style {
    pub ttl: Tensor,
    pub dp: Tensor,
}

fn json_tensor(v: &serde_json::Value) -> Result<Tensor> {
    let dims: Vec<usize> = v["dims"].as_array().context("dims")?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
    let mut data = Vec::new();
    fn flat(v: &serde_json::Value, out: &mut Vec<f32>) {
        match v {
            serde_json::Value::Array(a) => a.iter().for_each(|x| flat(x, out)),
            serde_json::Value::Number(n) => out.push(n.as_f64().unwrap_or(0.0) as f32),
            _ => {}
        }
    }
    flat(&v["data"], &mut data);
    Tensor::f32(dims, data)
}

impl Style {
    pub fn load(path: impl AsRef<Path>) -> Result<Style> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path.as_ref()).with_context(|| format!("read {}", path.as_ref().display()))?)?;
        Ok(Style { ttl: json_tensor(&v["style_ttl"])?, dp: json_tensor(&v["style_dp"])? })
    }
}

/// Reproduces the reference SDK's text clean-up so the model sees the characters it was trained on.
pub fn preprocess(text: &str, lang: &str) -> String {
    let mut t: String = text.nfkd().collect();
    t = t.chars().filter(|&c| !is_emoji(c)).collect();
    for (a, b) in [("\u{2013}", "-"), ("\u{2011}", "-"), ("\u{2014}", "-"), ("\u{00af}", " "), ("_", " "), ("\u{201c}", "\""), ("\u{201d}", "\""),
        ("\u{2018}", "'"), ("\u{2019}", "'"), ("\u{00b4}", "'"), ("`", "'"), ("[", " "), ("]", " "), ("|", " "), ("/", " "), ("#", " "), ("→", " "), ("←", " ")] {
        t = t.replace(a, b);
    }
    t = t.chars().filter(|c| !matches!(c, '♥' | '☆' | '♡' | '©' | '\\')).collect();
    for (a, b) in [("@", " at "), ("e.g.,", "for example, "), ("i.e.,", "that is, ")] {
        t = t.replace(a, b);
    }
    for p in [",", ".", "!", "?", ";", ":", "'"] {
        t = t.replace(&format!(" {p}"), p);
    }
    // collapse repeated quotes
    let mut out = String::with_capacity(t.len());
    let mut prev = None;
    for c in t.chars() {
        if matches!(c, '"' | '\'' | '`') && prev == Some(c) {
            continue;
        }
        out.push(c);
        prev = Some(c);
    }
    let mut t = out.split_whitespace().collect::<Vec<_>>().join(" ");
    if !t.ends_with(['.', '!', '?', ';', ':', ',', '\'', '"', ')', ']', '}', '…', '。', '」', '』', '】', '〉', '》', '›', '»']) {
        t.push('.');
    }
    format!("<{lang}>{t}</{lang}>")
}

fn is_emoji(c: char) -> bool {
    let u = c as u32;
    matches!(u, 0x1F600..=0x1F64F | 0x1F300..=0x1F5FF | 0x1F680..=0x1F6FF | 0x1F700..=0x1F77F | 0x1F780..=0x1F7FF | 0x1F800..=0x1F8FF
        | 0x1F900..=0x1F9FF | 0x1FA00..=0x1FA6F | 0x1FA70..=0x1FAFF | 0x2600..=0x26FF | 0x2700..=0x27BF | 0x1F1E6..=0x1F1FF)
}

/// Guess a language code from the script of the text.
pub fn detect_language(text: &str) -> &'static str {
    let (mut hangul, mut kana, mut cyr, mut latin) = (0, 0, 0, 0);
    for c in text.chars() {
        match c as u32 {
            0xAC00..=0xD7A3 | 0x1100..=0x11FF | 0x3130..=0x318F => hangul += 1,
            0x3040..=0x30FF | 0x4E00..=0x9FFF => kana += 1,
            0x0400..=0x04FF => cyr += 1,
            _ if c.is_ascii_alphabetic() => latin += 1,
            _ => {}
        }
    }
    let m = *[hangul, kana, cyr, latin].iter().max().unwrap();
    if m == 0 || m == latin {
        "en"
    } else if m == hangul {
        "ko"
    } else if m == kana {
        "ja"
    } else {
        "ru"
    }
}

/// Split text into chunks on paragraph and sentence boundaries.
pub fn chunk_text(text: &str, max_len: usize) -> Vec<String> {
    let mut chunks = vec![];
    for para in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        let mut sentences = vec![];
        let mut cur = String::new();
        let chars: Vec<char> = para.chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            cur.push(c);
            let end = matches!(c, '.' | '!' | '?' | '。' | '！' | '？') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
            let abbrev = ["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "St.", "vs.", "etc."].iter().any(|a| cur.ends_with(a));
            if end && !abbrev {
                sentences.push(std::mem::take(&mut cur));
            }
        }
        sentences.push(cur);
        let mut chunk = String::new();
        for s in sentences.iter().map(|s| s.trim()).filter(|s| !s.is_empty()) {
            if chunk.chars().count() + s.chars().count() < max_len {
                if !chunk.is_empty() {
                    chunk.push(' ');
                }
                chunk.push_str(s);
            } else {
                if !chunk.is_empty() {
                    chunks.push(std::mem::take(&mut chunk));
                }
                // hard-wrap a single overlong sentence at spaces
                let mut piece = String::new();
                for w in s.split(' ') {
                    if !piece.is_empty() && piece.chars().count() + w.chars().count() + 1 > max_len {
                        chunks.push(std::mem::take(&mut piece));
                    }
                    if !piece.is_empty() {
                        piece.push(' ');
                    }
                    piece.push_str(w);
                }
                chunk = piece;
            }
        }
        if !chunk.is_empty() {
            chunks.push(chunk);
        }
    }
    chunks
}

/// Deterministic standard-normal generator (SplitMix64 + Box–Muller).
pub struct Gaussian(u64, Option<f32>);
impl Gaussian {
    pub fn new(seed: u64) -> Self {
        Gaussian(seed, None)
    }
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn sample(&mut self) -> f32 {
        if let Some(v) = self.1.take() {
            return v;
        }
        let (a, b) = (self.u(), self.u());
        let r = (-2.0 * a.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * b;
        self.1 = Some((r * th.sin()) as f32);
        (r * th.cos()) as f32
    }
}

pub struct Options {
    pub voice: String,
    pub lang: Option<String>,
    pub steps: usize,
    pub speed: f32,
    pub seed: u64,
    pub silence: f32,
}

impl Default for Options {
    fn default() -> Self {
        Options { voice: "F1".into(), lang: None, steps: 8, speed: 1.05, seed: 7, silence: 0.3 }
    }
}

pub struct Supertonic {
    dir: PathBuf,
    indexer: Vec<i64>,
    dp: Model,
    te: Model,
    ve: Model,
    vocoder: Model,
    pub sample_rate: u32,
    chunk: usize,
    latent_dim: usize,
}

pub struct Speech {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub seconds: f32,
}

impl Supertonic {
    pub fn load(dir: impl AsRef<Path>) -> Result<Supertonic> {
        let t = std::time::Instant::now();
        let m = Supertonic::load_inner(dir.as_ref());
        if buer_onnx::profiling() {
            eprintln!("[profile] supertonic load {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
        m
    }

    fn load_inner(dir: &Path) -> Result<Supertonic> {
        let dir = dir.to_path_buf();
        let onnx = dir.join("onnx");
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(onnx.join("tts.json")).context("tts.json")?)?;
        let indexer: Vec<i64> = serde_json::from_slice(&std::fs::read(onnx.join("unicode_indexer.json"))?)?;
        let sample_rate = cfg["ae"]["sample_rate"].as_u64().context("sample_rate")? as u32;
        let chunk = (cfg["ae"]["base_chunk_size"].as_u64().context("base_chunk_size")? * cfg["ttl"]["chunk_compress_factor"].as_u64().context("ccf")?) as usize;
        let latent_dim = (cfg["ttl"]["latent_dim"].as_u64().context("latent_dim")? * cfg["ttl"]["chunk_compress_factor"].as_u64().unwrap()) as usize;
        let (dp, te, ve, vocoder) = std::thread::scope(|s| {
            let a = s.spawn(|| Model::load(onnx.join("duration_predictor.onnx")));
            let b = s.spawn(|| Model::load(onnx.join("text_encoder.onnx")));
            let c = s.spawn(|| Model::load(onnx.join("vector_estimator.onnx")));
            let d = s.spawn(|| Model::load(onnx.join("vocoder.onnx")));
            (a.join().unwrap(), b.join().unwrap(), c.join().unwrap(), d.join().unwrap())
        });
        Ok(Supertonic { dir, indexer, dp: dp?, te: te?, ve: ve?, vocoder: vocoder?, sample_rate, chunk, latent_dim })
    }

    pub fn voices(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(self.dir.join("voice_styles"))
            .map(|d| d.flatten().filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".json")).map(String::from)).filter(|n| !n.starts_with("._")).collect())
            .unwrap_or_default();
        v.sort();
        v
    }

    pub fn style(&self, voice: &str) -> Result<Style> {
        let p = if voice.ends_with(".json") { PathBuf::from(voice) } else { self.dir.join("voice_styles").join(format!("{voice}.json")) };
        Style::load(&p).with_context(|| format!("voice style {voice}"))
    }

    pub fn encode_text(&self, text: &str, lang: &str) -> Result<(Tensor, Tensor)> {
        let pre = preprocess(text, lang);
        let ids: Vec<i64> = pre
            .chars()
            .map(|c| {
                let i = self.indexer.get(c as usize).copied().unwrap_or(-1);
                if i < 0 { self.indexer.get(' ' as usize).copied().unwrap_or(0) } else { i }
            })
            .collect();
        let n = ids.len();
        Ok((Tensor::i64(vec![1, n], ids)?, Tensor::f32(vec![1, 1, n], vec![1.0; n])?))
    }

    /// Synthesize one chunk with explicit initial noise (used for parity tests).
    pub fn synthesize_chunk(&self, text: &str, lang: &str, style: &Style, steps: usize, speed: f32, noise: &mut dyn FnMut(usize) -> Vec<f32>) -> Result<(Vec<f32>, f32)> {
        ensure!((0.7..=2.0).contains(&speed), "speed must be between 0.7 and 2.0");
        ensure!(steps >= 1, "steps must be positive");
        let (ids, mask) = self.encode_text(text, lang)?;
        let dur = self.dp.run(&[("text_ids", ids.clone()), ("style_dp", style.dp.clone()), ("text_mask", mask.clone())])?;
        let seconds = dur[0].as_f32()?[0] / speed;
        let emb = self.te.run(&[("text_ids", ids), ("style_ttl", style.ttl.clone()), ("text_mask", mask.clone())])?.remove(0);
        let wav_len = (seconds * self.sample_rate as f32) as usize;
        let lat_len = (seconds * self.sample_rate as f32 / self.chunk as f32).ceil().max(1.0) as usize;
        let valid = wav_len.div_ceil(self.chunk);
        let lmask: Vec<f32> = (0..lat_len).map(|i| if i < valid { 1.0 } else { 0.0 }).collect();
        let mut x = noise(self.latent_dim * lat_len);
        ensure!(x.len() == self.latent_dim * lat_len, "noise length");
        for c in 0..self.latent_dim {
            for t in 0..lat_len {
                x[c * lat_len + t] *= lmask[t];
            }
        }
        let lmask = Tensor::f32(vec![1, 1, lat_len], lmask)?;
        let total = Tensor::f32(vec![1], vec![steps as f32])?;
        let mut xt = Tensor::f32(vec![1, self.latent_dim, lat_len], x)?;
        for step in 0..steps {
            xt = self
                .ve
                .run(&[("noisy_latent", xt), ("text_emb", emb.clone()), ("style_ttl", style.ttl.clone()), ("latent_mask", lmask.clone()), ("text_mask", mask.clone()),
                    ("current_step", Tensor::f32(vec![1], vec![step as f32])?), ("total_step", total.clone())])?
                .remove(0);
        }
        let wav = self.vocoder.run(&[("latent", xt)])?.remove(0);
        let mut samples = wav.as_f32()?.to_vec();
        samples.truncate(wav_len.min(samples.len()));
        Ok((samples, seconds))
    }

    pub fn synthesize(&self, text: &str, opts: &Options) -> Result<Speech> {
        let lang = opts.lang.clone().unwrap_or_else(|| detect_language(text).to_string());
        if !LANGUAGES.contains(&lang.as_str()) {
            bail!("unsupported language {lang}");
        }
        let style = self.style(&opts.voice)?;
        let max_len = if lang == "ko" || lang == "ja" { 120 } else { 300 };
        let chunks = chunk_text(text, max_len);
        ensure!(!chunks.is_empty(), "nothing to say");
        let mut rng = Gaussian::new(opts.seed);
        let mut samples = vec![];
        let gap = (opts.silence * self.sample_rate as f32) as usize;
        for (i, c) in chunks.iter().enumerate() {
            if i > 0 {
                samples.extend(std::iter::repeat_n(0.0, gap));
            }
            let (w, _) = self.synthesize_chunk(c, &lang, &style, opts.steps, opts.speed, &mut |n| (0..n).map(|_| rng.sample()).collect())?;
            samples.extend(w);
        }
        let seconds = samples.len() as f32 / self.sample_rate as f32;
        Ok(Speech { samples, sample_rate: self.sample_rate, seconds })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preprocessing_matches_reference_rules() {
        // expected strings were produced by the reference Supertonic SDK
        let cases: Vec<(String, String, String)> = serde_json::from_str(include_str!("../tests/data/preprocess_cases.json")).unwrap();
        for (text, lang, want) in cases {
            assert_eq!(preprocess(&text, &lang), want, "input {text:?}");
        }
        assert_eq!(detect_language("오늘 날씨 어때?"), "ko");
        assert_eq!(detect_language("Hello there"), "en");
        assert_eq!(chunk_text("Dr. Kim came. He sat down! Then left.", 15), vec!["Dr. Kim came.", "He sat down!", "Then left."]);
    }
    #[test]
    fn gaussian_moments() {
        let mut g = Gaussian::new(1);
        let v: Vec<f32> = (0..100000).map(|_| g.sample()).collect();
        let m = v.iter().sum::<f32>() / v.len() as f32;
        let s = v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32;
        assert!(m.abs() < 0.02 && (s - 1.0).abs() < 0.02);
    }
}
