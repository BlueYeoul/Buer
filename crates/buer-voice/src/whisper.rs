//! Whisper speech recognition implemented directly on `buer-kernels`:
//! log-mel front end, convolutional stem, transformer encoder, and a KV-cached
//! greedy decoder with Whisper's token suppression rules.

use crate::safetensors::SafeTensors;
use anyhow::{bail, ensure, Context, Result};
use buer_kernels::{self as k, PackedB};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const SAMPLE_RATE: u32 = 16000;
const N_FFT: usize = 400;
const HOP: usize = 160;
const CHUNK_SAMPLES: usize = 480_000;

/// A linear layer: packed for many-row products, a GEMV weight for one-row (decoder) steps, or both.
struct Linear {
    w: Option<PackedB>,
    v: Option<k::Gemv>,
    b: Option<Vec<f32>>,
}

impl Linear {
    fn load(st: &SafeTensors, name: &str, bias: bool) -> Result<Linear> {
        let (s, w) = st.get(&format!("{name}.weight"))?;
        ensure!(s.len() == 2, "{name}: weight rank");
        let b = if bias && st.contains(&format!("{name}.bias")) { Some(st.get(&format!("{name}.bias"))?.1) } else { None };
        Ok(Linear { w: Some(PackedB::new(s[1], s[0], &w, s[1], true)), v: None, b })
    }
    /// Only ever applied to one row at a time (decoder steps).
    fn load_gemv(st: &SafeTensors, name: &str, bias: bool) -> Result<Linear> {
        let b = if bias && st.contains(&format!("{name}.bias")) { Some(st.get(&format!("{name}.bias"))?.1) } else { None };
        Ok(Linear { w: None, v: Some(st.gemv(&format!("{name}.weight"))?), b })
    }
    /// y[rows, out] = x[rows, in] · Wᵀ + b
    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let (Some(w), true) = (&self.w, rows > 1 || self.v.is_none()) else {
            let v = self.v.as_ref().expect("linear has no weights");
            let mut y = vec![0f32; rows * v.n];
            for r in 0..rows {
                v.forward_into(&x[r * v.k..(r + 1) * v.k], &mut y[r * v.n..(r + 1) * v.n]);
                if let Some(b) = &self.b {
                    for (y, b) in y[r * v.n..(r + 1) * v.n].iter_mut().zip(b) {
                        *y += b;
                    }
                }
            }
            return y;
        };
        let n = w.n;
        let mut y = vec![0f32; rows * n];
        if let Some(b) = &self.b {
            for r in 0..rows {
                y[r * n..(r + 1) * n].copy_from_slice(b);
            }
            k::gemm_packed(rows, x, w.k, false, w, &mut y, n, 1.0, 1.0);
        } else {
            k::gemm_packed(rows, x, w.k, false, w, &mut y, n, 1.0, 0.0);
        }
        y
    }
}

struct Norm {
    g: Vec<f32>,
    b: Vec<f32>,
}

impl Norm {
    fn load(st: &SafeTensors, name: &str) -> Result<Norm> {
        Ok(Norm { g: st.get(&format!("{name}.weight"))?.1, b: st.get(&format!("{name}.bias"))?.1 })
    }
    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        k::layernorm(rows, self.g.len(), x, Some(&self.g), Some(&self.b), 1e-5)
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
}

impl Attention {
    fn load(st: &SafeTensors, p: &str) -> Result<Attention> {
        Ok(Attention { q: Linear::load(st, &format!("{p}.q_proj"), true)?, k: Linear::load(st, &format!("{p}.k_proj"), false)?, v: Linear::load(st, &format!("{p}.v_proj"), true)?, o: Linear::load(st, &format!("{p}.out_proj"), true)? })
    }
    /// Decoder attention: queries and output run one token at a time; cross-attention keys and
    /// values are computed once over all audio frames, so they stay packed.
    fn load_decoder(st: &SafeTensors, p: &str, cross: bool) -> Result<Attention> {
        let kv = |name: &str, bias: bool| if cross { Linear::load(st, name, bias) } else { Linear::load_gemv(st, name, bias) };
        Ok(Attention {
            q: Linear::load_gemv(st, &format!("{p}.q_proj"), true)?,
            k: kv(&format!("{p}.k_proj"), false)?,
            v: kv(&format!("{p}.v_proj"), true)?,
            o: Linear::load_gemv(st, &format!("{p}.out_proj"), true)?,
        })
    }
}

struct EncoderLayer {
    ln1: Norm,
    attn: Attention,
    ln2: Norm,
    fc1: Linear,
    fc2: Linear,
}

struct DecoderLayer {
    ln1: Norm,
    self_attn: Attention,
    ln2: Norm,
    cross: Attention,
    ln3: Norm,
    fc1: Linear,
    fc2: Linear,
}

struct Conv {
    w: PackedB,
    b: Vec<f32>,
    cin: usize,
    ks: usize,
}

impl Conv {
    fn load(st: &SafeTensors, name: &str) -> Result<Conv> {
        let (s, w) = st.get(&format!("{name}.weight"))?;
        ensure!(s.len() == 3, "{name}: conv weight rank");
        let (cout, cin, ks) = (s[0], s[1], s[2]);
        Ok(Conv { w: PackedB::new(cin * ks, cout, &w, cin * ks, true), b: st.get(&format!("{name}.bias"))?.1, cin, ks })
    }
    /// Padding-1 conv; `x(t, c)` reads the input; output is time-major [t_out, cout].
    fn forward(&self, t_in: usize, stride: usize, x: impl Fn(usize, usize) -> f32 + Sync) -> (usize, Vec<f32>) {
        let pad = self.ks / 2;
        let t_out = (t_in + 2 * pad - self.ks) / stride + 1;
        let kk = self.cin * self.ks;
        let mut col = vec![0f32; t_out * kk];
        col.par_chunks_mut(kk).enumerate().for_each(|(t, row)| {
            for c in 0..self.cin {
                for j in 0..self.ks {
                    let src = (t * stride + j) as isize - pad as isize;
                    row[c * self.ks + j] = if src >= 0 && (src as usize) < t_in { x(src as usize, c) } else { 0.0 };
                }
            }
        });
        let n = self.w.n;
        let mut y = vec![0f32; t_out * n];
        for r in 0..t_out {
            y[r * n..(r + 1) * n].copy_from_slice(&self.b);
        }
        k::gemm_packed(t_out, &col, kk, false, &self.w, &mut y, n, 1.0, 1.0);
        (t_out, k::unary(k::Unary::Gelu, &y))
    }
}

pub struct Tokens {
    pub sot: u32,
    pub eot: u32,
    pub transcribe: u32,
    pub translate: u32,
    pub no_timestamps: u32,
    pub languages: Vec<(String, u32)>,
    pub suppress: Vec<u32>,
    pub begin_suppress: Vec<u32>,
    decoder: HashMap<u32, Vec<u8>>,
    special_start: u32,
}

fn byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter().zip(&cs).map(|(&b, &c)| (char::from_u32(c).unwrap(), b as u8)).collect()
}

impl Tokens {
    fn load(dir: &Path) -> Result<Tokens> {
        let vocab: HashMap<String, u32> = serde_json::from_slice(&std::fs::read(dir.join("vocab.json")).context("vocab.json")?)?;
        let added: HashMap<String, u32> = serde_json::from_slice(&std::fs::read(dir.join("added_tokens.json")).context("added_tokens.json")?)?;
        let gen: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("generation_config.json")).context("generation_config.json")?)?;
        let bd = byte_decoder();
        let mut decoder = HashMap::new();
        for (s, &id) in &vocab {
            decoder.insert(id, s.chars().map(|c| bd.get(&c).copied().unwrap_or(b'?')).collect());
        }
        let get = |n: &str| added.get(n).copied().or_else(|| vocab.get(n).copied()).with_context(|| format!("special token {n}"));
        let mut languages: Vec<(String, u32)> = gen["lang_to_id"]
            .as_object()
            .context("lang_to_id")?
            .iter()
            .map(|(k, v)| (k.trim_start_matches("<|").trim_end_matches("|>").to_string(), v.as_u64().unwrap_or(0) as u32))
            .collect();
        languages.sort_by_key(|x| x.1);
        let list = |k: &str| gen[k].as_array().map(|a| a.iter().filter_map(|v| v.as_u64()).map(|v| v as u32).collect()).unwrap_or_default();
        let eot = get("<|endoftext|>")?;
        Ok(Tokens {
            sot: get("<|startoftranscript|>")?,
            eot,
            transcribe: get("<|transcribe|>")?,
            translate: get("<|translate|>")?,
            no_timestamps: get("<|notimestamps|>")?,
            languages,
            suppress: list("suppress_tokens"),
            begin_suppress: list("begin_suppress_tokens"),
            decoder,
            special_start: eot,
        })
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().filter(|&&i| i < self.special_start).flat_map(|i| self.decoder.get(i).cloned().unwrap_or_default()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn language_id(&self, code: &str) -> Option<u32> {
        self.languages.iter().find(|(c, _)| c == code).map(|x| x.1)
    }
}

pub struct Whisper {
    pub dir: PathBuf,
    d: usize,
    heads: usize,
    n_mels: usize,
    mel_filters: Vec<f32>,
    dft: PackedB,
    conv1: Conv,
    conv2: Conv,
    enc_pos: Vec<f32>,
    enc_layers: Vec<EncoderLayer>,
    enc_ln: Norm,
    tok_emb: Vec<f32>,
    logits: k::Gemv,
    dec_pos: Vec<f32>,
    dec_layers: Vec<DecoderLayer>,
    dec_ln: Norm,
    max_target: usize,
    pub tokens: Tokens,
}

#[derive(Clone, Debug)]
pub struct Transcript {
    pub text: String,
    pub language: String,
    pub tokens: Vec<u32>,
}

pub struct DecodeOptions {
    pub language: Option<String>,
    pub translate: bool,
    pub max_tokens: usize,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        DecodeOptions { language: None, translate: false, max_tokens: 224 }
    }
}

fn hz_to_mel(f: f64) -> f64 {
    let (f_sp, min_hz, min_mel, step) = (200.0 / 3.0, 1000.0, 15.0, (6.4f64).ln() / 27.0);
    if f >= min_hz { min_mel + (f / min_hz).ln() / step } else { f / f_sp }
}

fn mel_to_hz(m: f64) -> f64 {
    let (f_sp, min_hz, min_mel, step) = (200.0 / 3.0, 1000.0, 15.0, (6.4f64).ln() / 27.0);
    if m >= min_mel { min_hz * (step * (m - min_mel)).exp() } else { m * f_sp }
}

/// Slaney-normalised triangular mel filters, [n_mels, n_fft/2+1] (librosa's default).
pub fn slaney_mel_filters(n_mels: usize, sr: f64, n_fft: usize) -> Vec<f32> {
    let bins = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..bins).map(|i| i as f64 * sr / n_fft as f64).collect();
    let (lo, hi) = (hz_to_mel(0.0), hz_to_mel(sr / 2.0));
    let pts: Vec<f64> = (0..n_mels + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64)).collect();
    let mut w = vec![0f32; n_mels * bins];
    for m in 0..n_mels {
        let enorm = 2.0 / (pts[m + 2] - pts[m]);
        for (f, &hz) in freqs.iter().enumerate() {
            let lower = (hz - pts[m]) / (pts[m + 1] - pts[m]);
            let upper = (pts[m + 2] - hz) / (pts[m + 2] - pts[m + 1]);
            w[m * bins + f] = (lower.min(upper).max(0.0) * enorm) as f32;
        }
    }
    w
}

fn hann(n: usize) -> Vec<f32> {
    (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect()
}

impl Whisper {
    pub fn load(dir: impl AsRef<Path>) -> Result<Whisper> {
        let t = std::time::Instant::now();
        let w = Whisper::load_inner(dir.as_ref());
        if buer_onnx::profiling() {
            eprintln!("[profile] whisper load {:.0}ms", t.elapsed().as_secs_f64() * 1e3);
        }
        w
    }

    fn load_inner(dir: &Path) -> Result<Whisper> {
        let dir = dir.to_path_buf();
        let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json")?)?;
        let pre: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("preprocessor_config.json")).context("preprocessor_config.json")?)?;
        let d = cfg["d_model"].as_u64().context("d_model")? as usize;
        let heads = cfg["encoder_attention_heads"].as_u64().context("heads")? as usize;
        ensure!(cfg["decoder_attention_heads"].as_u64() == Some(heads as u64), "different encoder/decoder head counts are not supported");
        let n_mels = cfg["num_mel_bins"].as_u64().context("num_mel_bins")? as usize;
        let bins = N_FFT / 2 + 1;
        let mel_filters: Vec<f32> = match pre["mel_filters"].as_array() {
            Some(rows) => rows.iter().flat_map(|r| r.as_array().into_iter().flatten().map(|v| v.as_f64().unwrap_or(0.0) as f32)).collect(),
            None => slaney_mel_filters(n_mels, SAMPLE_RATE as f64, N_FFT),
        };
        ensure!(mel_filters.len() == n_mels * bins, "mel filter shape");
        // Windowed DFT basis: columns [cos | sin] for each of the 201 frequency bins.
        let win = hann(N_FFT);
        let mut basis = vec![0f32; N_FFT * 2 * bins];
        for t in 0..N_FFT {
            for f in 0..bins {
                let ph = 2.0 * std::f64::consts::PI * (t * f % N_FFT) as f64 / N_FFT as f64;
                basis[t * 2 * bins + f] = win[t] * ph.cos() as f32;
                basis[t * 2 * bins + bins + f] = -win[t] * ph.sin() as f32;
            }
        }
        let dft = PackedB::new(N_FFT, 2 * bins, &basis, 2 * bins, false);
        let st = SafeTensors::open(dir.join("model.safetensors"))?;
        let enc_n = cfg["encoder_layers"].as_u64().context("encoder_layers")? as usize;
        let dec_n = cfg["decoder_layers"].as_u64().context("decoder_layers")? as usize;
        let enc_layers = (0..enc_n)
            .into_par_iter()
            .map(|i| {
                let p = format!("model.encoder.layers.{i}");
                Ok(EncoderLayer {
                    ln1: Norm::load(&st, &format!("{p}.self_attn_layer_norm"))?,
                    attn: Attention::load(&st, &format!("{p}.self_attn"))?,
                    ln2: Norm::load(&st, &format!("{p}.final_layer_norm"))?,
                    fc1: Linear::load(&st, &format!("{p}.fc1"), true)?,
                    fc2: Linear::load(&st, &format!("{p}.fc2"), true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let dec_layers = (0..dec_n)
            .into_par_iter()
            .map(|i| {
                let p = format!("model.decoder.layers.{i}");
                Ok(DecoderLayer {
                    ln1: Norm::load(&st, &format!("{p}.self_attn_layer_norm"))?,
                    self_attn: Attention::load_decoder(&st, &format!("{p}.self_attn"), false)?,
                    ln2: Norm::load(&st, &format!("{p}.encoder_attn_layer_norm"))?,
                    cross: Attention::load_decoder(&st, &format!("{p}.encoder_attn"), true)?,
                    ln3: Norm::load(&st, &format!("{p}.final_layer_norm"))?,
                    fc1: Linear::load_gemv(&st, &format!("{p}.fc1"), true)?,
                    fc2: Linear::load_gemv(&st, &format!("{p}.fc2"), true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let (ts, tok_emb) = st.get("model.decoder.embed_tokens.weight")?;
        let logits = st.gemv(if st.contains("proj_out.weight") { "proj_out.weight" } else { "model.decoder.embed_tokens.weight" })?;
        let _ = &ts;
        Ok(Whisper {
            d,
            heads,
            n_mels,
            mel_filters,
            dft,
            conv1: Conv::load(&st, "model.encoder.conv1")?,
            conv2: Conv::load(&st, "model.encoder.conv2")?,
            enc_pos: st.get("model.encoder.embed_positions.weight")?.1,
            enc_layers,
            enc_ln: Norm::load(&st, "model.encoder.layer_norm")?,
            tok_emb,
            logits,
            dec_pos: st.get("model.decoder.embed_positions.weight")?.1,
            dec_layers,
            dec_ln: Norm::load(&st, "model.decoder.layer_norm")?,
            max_target: cfg["max_target_positions"].as_u64().unwrap_or(448) as usize,
            tokens: Tokens::load(&dir)?,
            dir,
        })
    }

    /// Log-mel spectrogram [n_mels, 3000] for (up to) 30 s of 16 kHz audio.
    pub fn log_mel(&self, audio: &[f32]) -> Vec<f32> {
        let mut x = audio[..audio.len().min(CHUNK_SAMPLES)].to_vec();
        x.resize(CHUNK_SAMPLES, 0.0);
        let pad = N_FFT / 2;
        let n = x.len();
        let padded: Vec<f32> = (0..n + 2 * pad)
            .map(|i| {
                let j = i as isize - pad as isize;
                let j = if j < 0 { -j } else if j as usize >= n { 2 * (n as isize - 1) - j } else { j };
                x[j as usize]
            })
            .collect();
        let frames = (padded.len() - N_FFT) / HOP; // drops the final frame, as Whisper does
        let mut fr = vec![0f32; frames * N_FFT];
        fr.par_chunks_mut(N_FFT).enumerate().for_each(|(i, row)| row.copy_from_slice(&padded[i * HOP..i * HOP + N_FFT]));
        let bins = N_FFT / 2 + 1;
        let mut spec = vec![0f32; frames * 2 * bins];
        k::gemm_packed(frames, &fr, N_FFT, false, &self.dft, &mut spec, 2 * bins, 1.0, 0.0);
        let power: Vec<f32> = spec.par_chunks(2 * bins).flat_map_iter(|r| (0..bins).map(move |f| r[f] * r[f] + r[bins + f] * r[bins + f])).collect();
        // mel[m, t] = Σ_f filters[m, f] · power[t, f]
        let mut mel = vec![0f32; self.n_mels * frames];
        k::sgemm(self.n_mels, frames, bins, &self.mel_filters, bins, false, &power, bins, true, &mut mel, frames);
        let mut lg: Vec<f32> = mel.iter().map(|&v| v.max(1e-10).log10()).collect();
        let mx = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for v in &mut lg {
            *v = ((*v).max(mx - 8.0) + 4.0) / 4.0;
        }
        lg
    }

    fn self_attention(&self, a: &Attention, x: &[f32], t: usize) -> Vec<f32> {
        let (d, h) = (self.d, self.heads);
        let hd = d / h;
        let scale = (hd as f32).powf(-0.5);
        let mut q = a.q.forward(x, t);
        for v in &mut q {
            *v *= scale;
        }
        let kk = a.k.forward(x, t);
        let vv = a.v.forward(x, t);
        let mut out = vec![0f32; t * d];
        // Pack each head's Kᵀ and V once, then run every (head, query block) independently:
        // a block's scores (BLK×t) stay in cache instead of a t×t matrix per head.
        let packs: Vec<(PackedB, PackedB)> = (0..h)
            .into_par_iter()
            .map(|hi| (PackedB::new(hd, t, &kk[hi * hd..], d, true), PackedB::new(t, hd, &vv[hi * hd..], d, false)))
            .collect();
        const BLK: usize = 64;
        let blocks = t.div_ceil(BLK);
        let optr = SendPtr(out.as_mut_ptr());
        (0..h * blocks).into_par_iter().for_each(|job| {
            let optr = optr;
            let (hi, bi) = (job / blocks, job % blocks);
            let r0 = bi * BLK;
            let rows = BLK.min(t - r0);
            let (kp, vp) = &packs[hi];
            let mut s = vec![0f32; rows * t];
            k::gemm_packed_serial(rows, &q[r0 * d + hi * hd..], d, false, kp, &mut s, t, 1.0, 0.0);
            k::softmax_inplace_serial(rows, t, &mut s);
            // SAFETY: this job alone writes rows r0..r0+rows, columns hi·hd..(hi+1)·hd of `out`.
            let dst = unsafe { std::slice::from_raw_parts_mut(optr.0.add(r0 * d + hi * hd), (rows - 1) * d + hd) };
            k::gemm_packed_serial(rows, &s, t, false, vp, dst, d, 1.0, 0.0);
        });
        a.o.forward(&out, t)
    }

    /// Encoder hidden states [frames, d] for a mel spectrogram.
    pub fn encode(&self, mel: &[f32]) -> Result<(usize, Vec<f32>)> {
        let frames = mel.len() / self.n_mels;
        let (t1, h1) = self.conv1.forward(frames, 1, |t, c| mel[c * frames + t]);
        let d = self.d;
        let (t, mut x) = self.conv2.forward(t1, 2, |t, c| h1[t * d + c]);
        ensure!(t * d <= self.enc_pos.len(), "audio context too long");
        for (v, p) in x.iter_mut().zip(&self.enc_pos) {
            *v += p;
        }
        let prof = buer_onnx::profiling();
        let mut tm = [0f64; 4]; // attention, fc1, gelu, fc2
        let mut lap = |i: usize, s: std::time::Instant| {
            if prof {
                tm[i] += s.elapsed().as_secs_f64();
            }
        };
        for l in &self.enc_layers {
            let s = std::time::Instant::now();
            let a = self.self_attention(&l.attn, &l.ln1.forward(&x, t), t);
            for (v, a) in x.iter_mut().zip(&a) {
                *v += a;
            }
            lap(0, s);
            let s = std::time::Instant::now();
            let h1 = l.fc1.forward(&l.ln2.forward(&x, t), t);
            lap(1, s);
            let s = std::time::Instant::now();
            let hdn = k::unary(k::Unary::Gelu, &h1);
            lap(2, s);
            let s = std::time::Instant::now();
            let f = l.fc2.forward(&hdn, t);
            for (v, f) in x.iter_mut().zip(&f) {
                *v += f;
            }
            lap(3, s);
        }
        if prof {
            eprintln!("[profile] encoder attention {:.0}ms fc1 {:.0}ms gelu {:.0}ms fc2 {:.0}ms", tm[0] * 1e3, tm[1] * 1e3, tm[2] * 1e3, tm[3] * 1e3);
        }
        Ok((t, self.enc_ln.forward(&x, t)))
    }

    /// Run the decoder over `tokens` (appending to the cache) and return logits of the last one.
    fn decode_step(&self, cache: &mut DecoderCache, tokens: &[u32]) -> Result<Vec<f32>> {
        let (d, h) = (self.d, self.heads);
        let hd = d / h;
        let scale = (hd as f32).powf(-0.5);
        let mut last = vec![];
        for &tok in tokens {
            let pos = cache.len;
            ensure!(pos < self.max_target, "decoder context full");
            let mut x: Vec<f32> = (0..d).map(|i| self.tok_emb[tok as usize * d + i] + self.dec_pos[pos * d + i]).collect();
            for (li, l) in self.dec_layers.iter().enumerate() {
                // causal self-attention over the cache
                let hn = l.ln1.forward(&x, 1);
                let q: Vec<f32> = l.self_attn.q.forward(&hn, 1).iter().map(|v| v * scale).collect();
                cache.k[li].extend(l.self_attn.k.forward(&hn, 1));
                cache.v[li].extend(l.self_attn.v.forward(&hn, 1));
                let a = attend(&q, &cache.k[li], &cache.v[li], pos + 1, d, h);
                for (v, a) in x.iter_mut().zip(&l.self_attn.o.forward(&a, 1)) {
                    *v += a;
                }
                // cross-attention over the audio
                let hn = l.ln2.forward(&x, 1);
                let q: Vec<f32> = l.cross.q.forward(&hn, 1).iter().map(|v| v * scale).collect();
                let a = attend(&q, &cache.ck[li], &cache.cv[li], cache.frames, d, h);
                for (v, a) in x.iter_mut().zip(&l.cross.o.forward(&a, 1)) {
                    *v += a;
                }
                let hn = l.ln3.forward(&x, 1);
                let f = l.fc2.forward(&k::unary(k::Unary::Gelu, &l.fc1.forward(&hn, 1)), 1);
                for (v, f) in x.iter_mut().zip(&f) {
                    *v += f;
                }
            }
            cache.len += 1;
            last = x;
        }
        let x = self.dec_ln.forward(&last, 1);
        let mut logits = vec![0f32; self.logits.n];
        self.logits.forward_into(&x, &mut logits);
        Ok(logits)
    }

    fn new_cache(&self, enc: &[f32], frames: usize) -> DecoderCache {
        let (ck, cv): (Vec<_>, Vec<_>) = self.dec_layers.par_iter().map(|l| (l.cross.k.forward(enc, frames), l.cross.v.forward(enc, frames))).unzip();
        DecoderCache { k: vec![vec![]; self.dec_layers.len()], v: vec![vec![]; self.dec_layers.len()], ck, cv, frames, len: 0 }
    }

    /// Logits after the start-of-transcript token for each language (detection).
    pub fn detect_language(&self, enc: &[f32], frames: usize) -> Result<(String, f32)> {
        let mut cache = self.new_cache(enc, frames);
        let logits = self.decode_step(&mut cache, &[self.tokens.sot])?;
        let langs = &self.tokens.languages;
        ensure!(!langs.is_empty(), "model has no language tokens");
        let mx = langs.iter().map(|(_, i)| logits[*i as usize]).fold(f32::NEG_INFINITY, f32::max);
        let z: f32 = langs.iter().map(|(_, i)| (logits[*i as usize] - mx).exp()).sum();
        let (best, id) = langs.iter().max_by(|a, b| logits[a.1 as usize].partial_cmp(&logits[b.1 as usize]).unwrap()).unwrap();
        Ok((best.clone(), (logits[*id as usize] - mx).exp() / z))
    }

    pub fn first_logits(&self, enc: &[f32], frames: usize, prompt: &[u32]) -> Result<Vec<f32>> {
        let mut cache = self.new_cache(enc, frames);
        self.decode_step(&mut cache, prompt)
    }

    fn decode_window(&self, mel: &[f32], opts: &DecodeOptions) -> Result<Transcript> {
        let t0 = std::time::Instant::now();
        let (frames, enc) = self.encode(mel)?;
        let t_enc = t0.elapsed();
        let language = match &opts.language {
            Some(l) => l.clone(),
            None => self.detect_language(&enc, frames)?.0,
        };
        let lang_id = self.tokens.language_id(&language).with_context(|| format!("unknown language {language}"))?;
        let prompt = [self.tokens.sot, lang_id, if opts.translate { self.tokens.translate } else { self.tokens.transcribe }, self.tokens.no_timestamps];
        let mut cache = self.new_cache(&enc, frames);
        let mut logits = self.decode_step(&mut cache, &prompt)?;
        let mut out: Vec<u32> = vec![];
        let limit = opts.max_tokens.min(self.max_target / 2);
        for step in 0..limit {
            for &s in &self.tokens.suppress {
                if let Some(v) = logits.get_mut(s as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
            if step == 0 {
                for &s in &self.tokens.begin_suppress {
                    if let Some(v) = logits.get_mut(s as usize) {
                        *v = f32::NEG_INFINITY;
                    }
                }
            }
            // no timestamps and no other special tokens except end-of-text
            for v in logits.iter_mut().skip(self.tokens.eot as usize + 1) {
                *v = f32::NEG_INFINITY;
            }
            let next = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i as u32).context("empty logits")?;
            if next == self.tokens.eot {
                break;
            }
            out.push(next);
            if repeating(&out) {
                // greedy decoding fell into a loop: cut the repeated tail
                let keep = out.len() - repeat_tail(&out);
                out.truncate(keep);
                break;
            }
            logits = self.decode_step(&mut cache, &[next])?;
        }
        if buer_onnx::profiling() {
            eprintln!("[profile] whisper encode {:.0}ms, decode {} tokens {:.0}ms", t_enc.as_secs_f64() * 1e3, out.len(), (t0.elapsed() - t_enc).as_secs_f64() * 1e3);
        }
        Ok(Transcript { text: self.tokens.decode(&out).trim().to_string(), language, tokens: out })
    }

    /// Transcribe 16 kHz mono audio of any length (processed in 30-second windows).
    pub fn transcribe(&self, audio: &[f32], opts: &DecodeOptions) -> Result<Transcript> {
        if audio.is_empty() {
            bail!("no audio");
        }
        let mut texts = vec![];
        let mut tokens = vec![];
        let mut language = opts.language.clone();
        for chunk in audio.chunks(CHUNK_SAMPLES) {
            if chunk.len() < SAMPLE_RATE as usize / 10 {
                continue;
            }
            let tm = std::time::Instant::now();
            let mel = self.log_mel(chunk);
            if buer_onnx::profiling() {
                eprintln!("[profile] whisper log-mel {:.0}ms", tm.elapsed().as_secs_f64() * 1e3);
            }
            let t = self.decode_window(&mel, &DecodeOptions { language: language.clone(), ..opts.clone() })?;
            language = Some(t.language.clone());
            texts.push(t.text);
            tokens.extend(t.tokens);
        }
        Ok(Transcript { text: texts.join(" ").trim().to_string(), language: language.unwrap_or_default(), tokens })
    }
}

impl Clone for DecodeOptions {
    fn clone(&self) -> Self {
        DecodeOptions { language: self.language.clone(), translate: self.translate, max_tokens: self.max_tokens }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

struct DecoderCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    ck: Vec<Vec<f32>>,
    cv: Vec<Vec<f32>>,
    frames: usize,
    len: usize,
}

/// Single-query multi-head attention over `n` cached keys/values ([n, d] each).
fn attend(q: &[f32], keys: &[f32], vals: &[f32], n: usize, d: usize, h: usize) -> Vec<f32> {
    let hd = d / h;
    let heads: Vec<Vec<f32>> = (0..h)
        .into_par_iter()
        .map(|hi| {
            let qh = &q[hi * hd..(hi + 1) * hd];
            let mut s: Vec<f32> = (0..n).map(|j| keys[j * d + hi * hd..j * d + (hi + 1) * hd].iter().zip(qh).map(|(a, b)| a * b).sum()).collect();
            let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut z = 0f32;
            for v in &mut s {
                *v = (*v - mx).exp();
                z += *v;
            }
            let mut o = vec![0f32; hd];
            for (j, &p) in s.iter().enumerate() {
                let w = p / z;
                for (oi, vv) in o.iter_mut().zip(&vals[j * d + hi * hd..j * d + (hi + 1) * hd]) {
                    *oi += w * vv;
                }
            }
            o
        })
        .collect();
    heads.concat()
}

#[cfg(test)]
mod tests {
    #[test]
    fn computed_mel_filters_match_shipped_ones() {
        // whisper-small ships its filters; the computed Slaney bank must reproduce them.
        let Some(home) = std::env::var_os("HOME") else { return };
        let snaps = std::path::Path::new(&home).join(".cache/huggingface/hub/models--openai--whisper-small/snapshots");
        let Some(dir) = std::fs::read_dir(&snaps).ok().and_then(|mut d| d.next()).and_then(|e| e.ok()) else { return };
        let pre: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("preprocessor_config.json")).unwrap()).unwrap();
        let shipped: Vec<f32> = pre["mel_filters"].as_array().unwrap().iter().flat_map(|r| r.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32)).collect();
        let ours = super::slaney_mel_filters(80, 16000.0, 400);
        let err = shipped.iter().zip(&ours).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 1e-6, "max filter error {err}");
    }
}

fn repeat_tail(t: &[u32]) -> usize {
    // length of trailing repeated material beyond the first occurrence
    for n in 1..=8.min(t.len() / 4) {
        let tail = &t[t.len() - n..];
        let mut reps = 1;
        while t.len() >= (reps + 1) * n && &t[t.len() - (reps + 1) * n..t.len() - reps * n] == tail {
            reps += 1;
        }
        if reps >= 4 {
            return (reps - 1) * n;
        }
    }
    0
}

fn repeating(t: &[u32]) -> bool {
    repeat_tail(t) > 0
}
