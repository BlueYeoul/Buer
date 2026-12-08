//! Qwen-Image 2.1: Qwen3-VL-8B text encoder (last layer, before the final norm) → 32-block
//! single-stream DiT over one joint [text | image] sequence → flow-matching Euler → Wan 2.2
//! style VAE (64 latent channels, 16× spatial).
//!
//! The attention mask is block-causal: text is causal and never sees the image; image tokens
//! see all text and their whole image block. With `causal_condition` the text rows are modulated
//! from t = 0, so everything they compute is independent of the denoising step. The text
//! prefix therefore runs through the 32 blocks **once per prompt**, leaving each layer's keys and
//! values in a cache; every denoising step then runs only the image rows, attending to
//! [cached text K/V | image K/V] with no mask at all. Exactly the diffusers KV-cache path.
//!
//! Modulation is shared by every block (one [scale1, gate1, scale2, gate2] vector per
//! timestep), norms are LayerNorm without affine and scale-only, gates go through tanh.

use crate::krea2::{linear_q, rd, stack_bf16, vec_f32, Gen, Lin, Report, TeSpec, TextEncoder};
use crate::ops::{Act, Batch, Ops, M};
use crate::rt::{f32_to_bf16, Arg, Buf};
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

const D: usize = 4096;
const H: usize = 32;
const FF: usize = 12288;
const LAYERS: usize = 32;
const CTX: usize = 4096;
const Z: usize = 64;
const EPS: f32 = 1e-6;
const AXES: [usize; 3] = [16, 56, 56];
const THETA: f32 = 10000.0;

const SYS: &str = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
const USER: &str = "<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
const MAX_PROMPT: usize = 1024;
const IMAGE_PAD: &str = "<|image_pad|>";
/// The pipeline's default `output_resolution`: condition images are resized to this area.
pub const COND_RES: usize = 1024;

pub const TE: TeSpec = TeSpec { d: CTX, ff: 12288, prefix: "model.language_model", tokenizer: "processor/tokenizer.json", taps: &[36], bf16_stream: true };

pub const DEFAULT_STEPS: usize = 40;

/// One DiT block's weights.
struct Blk {
    qkv: Lin, // [q | k | v]
    out: Lin,
    gu: Lin, // [gate_layer | proj]: silu(gate) * proj
    down: Lin,
    nq: Buf,
    nk: Buf,
}

pub struct Transformer {
    blocks: Vec<Blk>,
    txt_norm: Buf,
    txt_in: Buf,
    txt_out: Buf,
    img_in: Buf,
    t1: Buf,
    t2: Buf,
    modw: Buf,
    out_lin: Buf,
    proj_out: Buf,
    int8: bool,
}

impl Transformer {
    pub fn load(ops: &Ops, root: &Path, int8: bool, progress: &mut dyn FnMut(usize, usize)) -> Result<Transformer> {
        let st = crate::st::SafeTensors::open_dir(&root.join("transformer"))?;
        let one = |n: &str| stack_bf16(ops, &st, &[n.to_string()]);
        let mut blocks = vec![];
        for i in 0..LAYERS {
            progress(i, LAYERS);
            let s = |x: &str| format!("transformer_blocks.{i}.{x}");
            blocks.push(Blk {
                qkv: Lin::new(ops, stack_bf16(ops, &st, &[s("attn.to_q.weight"), s("attn.to_k.weight"), s("attn.to_v.weight")])?, 3 * D, D, int8)?,
                out: Lin::new(ops, one(&s("attn.to_out.0.weight"))?, D, D, int8)?,
                gu: Lin::new(ops, stack_bf16(ops, &st, &[s("img_mlp.gate_layer.weight"), s("img_mlp.proj.weight")])?, 2 * FF, D, int8)?,
                down: Lin::new(ops, one(&s("img_mlp.out.weight"))?, D, FF, int8)?,
                nq: vec_f32(ops, &st, &s("attn.norm_q.weight"))?,
                nk: vec_f32(ops, &st, &s("attn.norm_k.weight"))?,
            });
        }
        progress(LAYERS, LAYERS);
        Ok(Transformer {
            blocks,
            txt_norm: vec_f32(ops, &st, "txt_in.text_norm.weight")?,
            txt_in: one("txt_in.in_layer.weight")?,
            txt_out: one("txt_in.out_layer.weight")?,
            img_in: one("img_in.weight")?,
            t1: one("time_text_embed.timestep_embedder.linear_1.weight")?,
            t2: one("time_text_embed.timestep_embedder.linear_2.weight")?,
            modw: one("modulation.1.weight")?,
            out_lin: one("norm_out.linear.weight")?,
            proj_out: one("proj_out.weight")?,
            int8,
        })
    }

    /// Random weights of the real shapes, for timing without the checkpoint.
    pub fn synthetic(ops: &Ops, int8: bool) -> Result<Transformer> {
        let mut seed = 1u64;
        let mut rnd = |rows: usize, k: usize| {
            let mut r = crate::noise::Rng::new(seed);
            seed += 1;
            let v: Vec<u16> = (0..rows * k).map(|_| f32_to_bf16(((r.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.04)).collect();
            ops.gpu.upload(&v)
        };
        let ones = |n: usize| ops.gpu.upload(&vec![1f32; n]);
        let mut blocks = vec![];
        for _ in 0..LAYERS {
            blocks.push(Blk {
                qkv: Lin::new(ops, rnd(3 * D, D), 3 * D, D, int8)?,
                out: Lin::new(ops, rnd(D, D), D, D, int8)?,
                gu: Lin::new(ops, rnd(2 * FF, D), 2 * FF, D, int8)?,
                down: Lin::new(ops, rnd(D, FF), D, FF, int8)?,
                nq: ones(128),
                nk: ones(128),
            });
        }
        Ok(Transformer {
            blocks,
            txt_norm: ones(CTX),
            txt_in: rnd(D, CTX),
            txt_out: rnd(D, D),
            img_in: rnd(D, Z),
            t1: rnd(D, 256),
            t2: rnd(D, D),
            modw: rnd(4 * D, D),
            out_lin: rnd(D, D),
            proj_out: rnd(Z, D),
            int8,
        })
    }

    /// For each timestep in [0, 1]: the shared block modulation [scale1, gate1, scale2, gate2]
    /// (4·D, bf16-rounded) and the final norm's scale (D).
    pub fn time(&self, ops: &Ops, ts: &[f32]) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let g = &ops.gpu;
        let n = ts.len();
        let mut e = vec![0u16; n * 256];
        for (i, &t) in ts.iter().enumerate() {
            let t = rd(t) * 1000.0;
            for j in 0..128 {
                let f = (-(1e4f32).ln() * j as f32 / 128.0).exp();
                let a = t * f;
                e[i * 256 + j] = f32_to_bf16(a.cos());
                e[i * 256 + 128 + j] = f32_to_bf16(a.sin());
            }
        }
        let eb = g.upload(&e);
        let h = g.buffer(n * D * 4);
        let hb = g.buffer(n * D * 2);
        let silu = |v: f32| v / (1.0 + (-v).exp());
        g.begin();
        ops.gemm(M::bf16(&eb, 256), M::bf16(&self.t1, 256), M::f32(&h, D), n, D, 256);
        g.finish()?;
        {
            let (a, b) = (h.slice::<f32>(), hb.slice_mut::<u16>());
            for i in 0..n * D {
                b[i] = f32_to_bf16(silu(rd(a[i])));
            }
        }
        g.begin();
        ops.gemm(M::bf16(&hb, D), M::bf16(&self.t2, D), M::f32(&h, D), n, D, D);
        g.finish()?;
        {
            let (a, b) = (h.slice::<f32>(), hb.slice_mut::<u16>());
            for i in 0..n * D {
                b[i] = f32_to_bf16(silu(rd(a[i])));
            }
        }
        let m = g.buffer(n * 4 * D * 4);
        let o = g.buffer(n * D * 4);
        g.begin();
        ops.gemm(M::bf16(&hb, D), M::bf16(&self.modw, D), M::f32(&m, 4 * D), n, 4 * D, D);
        ops.gemm(M::bf16(&hb, D), M::bf16(&self.out_lin, D), M::f32(&o, D), n, D, D);
        g.finish()?;
        let (ms, os) = (m.slice::<f32>(), o.slice::<f32>());
        Ok((0..n).map(|i| (ms[i * 4 * D..(i + 1) * 4 * D].iter().map(|&v| rd(v)).collect(), os[i * D..(i + 1) * D].iter().map(|&v| rd(v)).collect())).collect())
    }
}

/// Modulation as the kernels take it: scales folded so that 1 + s' = bf16(1 + s) (the pipeline
/// adds in bf16), gates already through tanh.
fn kernel_mod(m: &[f32]) -> Vec<f32> {
    let mut o = m.to_vec();
    for (k, v) in o.iter_mut().enumerate() {
        let part = k / D;
        *v = if part % 2 == 0 { rd(1.0 + *v) - 1.0 } else { rd(v.tanh()) };
    }
    o
}

/// Rotary tables (cos, sin) [l, 64] for complex pairs: three axes of (8, 28, 28) pairs.
fn rope(pos: &[[i64; 3]]) -> (Vec<f32>, Vec<f32>) {
    let mut c = vec![0f32; pos.len() * 64];
    let mut s = vec![0f32; pos.len() * 64];
    for (t, p) in pos.iter().enumerate() {
        let mut j0 = 0;
        for (ax, &dim) in AXES.iter().enumerate() {
            for j in 0..dim / 2 {
                // as torch computes it, in f32
                let f = 1.0f32 / THETA.powf((2 * j) as f32 / dim as f32);
                let a = (p[ax] as f32 * f) as f64;
                c[t * 64 + j0 + j] = a.cos() as f32;
                s[t * 64 + j0 + j] = a.sin() as f32;
            }
            j0 += dim / 2;
        }
    }
    (c, s)
}

/// Positions of the target image after `lt` text tokens: frame frozen at `lt`, height and width
/// centred on zero.
fn image_positions(lt: usize, gh: usize, gw: usize) -> Vec<[i64; 3]> {
    let (h0, w0) = (-((gh - gh / 2) as i64), -((gw - gw / 2) as i64));
    let mut v = Vec::with_capacity(gh * gw);
    for i in 0..gh {
        for j in 0..gw {
            v.push([lt as i64, h0 + i as i64, w0 + j as i64]);
        }
    }
    v
}

/// Qwen-Image 2.1 sigma schedule: linspace(1, 1/n, n), exponential shift with mu from the image
/// length, stretched so the last sigma is 0.02, then 0.
pub fn sigmas(n: usize, image_tokens: usize) -> Vec<f32> {
    let m = (0.9 - 0.5) / (8192.0 - 256.0);
    let mu = image_tokens as f64 * m + 0.5 - m * 256.0;
    let lin: Vec<f64> = (0..n)
        .map(|i| {
            let s = if n == 1 { 1.0 } else { 1.0 - (1.0 - 1.0 / n as f64) * i as f64 / (n - 1) as f64 };
            s as f32 as f64
        })
        .collect();
    let shifted: Vec<f64> = lin.iter().map(|&s| mu.exp() / (mu.exp() + (1.0 / s - 1.0))).collect();
    let last = 1.0 - shifted[n - 1];
    let scale = last / (1.0 - 0.02);
    let mut v: Vec<f32> = shifted.iter().map(|&s| (1.0 - (1.0 - s) / scale) as f32).collect();
    v.push(0.0);
    v
}

/// Initial noise in diffusers' packing: [N, 64] token-major, from channel-major Gaussian noise.
pub fn packed_noise(seed: u64, gh: usize, gw: usize) -> Vec<f32> {
    let n = gh * gw;
    let mut r = crate::noise::Rng::new(seed);
    let mut z = vec![0f32; Z * n];
    for p in z.chunks_mut(2) {
        let (a, b) = r.normal_pair();
        p[0] = a;
        if p.len() > 1 {
            p[1] = b;
        }
    }
    let mut o = vec![0f32; n * Z];
    for c in 0..Z {
        for i in 0..n {
            o[i * Z + c] = z[c * n + i];
        }
    }
    o
}

/// Scratch for the block passes, sized for `rows` query rows and `kv` key rows. In int8 mode a
/// linear layer's input is kept quantized (`xq`, `sx`), written straight by the fused kernel
/// that produces it; otherwise as bf16 (`n` for width D, `s` for width FF).
struct Scratch {
    n: Buf,
    qkv: Buf,
    a: Buf,
    y: Buf,
    gu: Buf,
    s: Buf,
    xq: Buf,
    sx: Buf,
    q8: bool,
}

impl Scratch {
    fn new(ops: &Ops, rows: usize, kv: usize, q8: bool) -> Scratch {
        let g = &ops.gpu;
        Scratch {
            n: g.buffer(rows * D * 2),
            qkv: g.buffer(kv * 3 * D * 2),
            a: g.buffer(rows * D * 2),
            y: g.buffer(rows * D * 2),
            gu: g.buffer(rows * 2 * FF * 2),
            s: g.buffer(rows * FF * 2),
            xq: g.buffer(rows * FF),
            sx: g.buffer(rows * 4),
            q8,
        }
    }

    /// Where a fused kernel writes the next linear layer's input of width `k`.
    fn dst(&self, k: usize) -> (M<'_>, Option<Arg<'_>>) {
        if self.q8 {
            (M::i8(&self.xq, k), Some(Arg(&self.sx, 0)))
        } else {
            (M::bf16(if k == D { &self.n } else { &self.s }, k), None)
        }
    }

    /// y = (prepared input of width `k`) · wᵀ.
    fn lin(&self, ops: &Ops, w: &Lin, k: usize, y: M, rows: usize, n: usize) {
        match w {
            Lin::Q8 { q, s } => ops.gemm_q8(M::i8(&self.xq, k), Arg(&self.sx, 0), M::i8(q, k), Arg(s, 0), y, rows, n, k),
            Lin::Bf16(b) => ops.gemm(M::bf16(if k == D { &self.n } else { &self.s }, k), M::bf16(b, k), y, rows, n, k),
        }
    }
}

/// The prompt's per-layer keys and values (bf16 [lt, 2·D] each: k | v, normed and rotated).
pub struct Prefix {
    kv: Vec<Buf>,
    pub lt: usize,
    /// Rotary frame position of the target image (the position after the whole prefix).
    pub frame: usize,
}

/// One stretch of the transformer's joint prefix: `Text(row, n)` takes n rows of the encoder
/// output from `row`; `Image(tokens, gh, gw)` is a condition image's packed latent [gh·gw, 64].
pub enum Run<'a> {
    Text(usize, usize),
    Image(&'a [f32], usize, usize),
}

/// The text encoder's output for an edit prompt: [lt, 4096] rows (image placeholder rows
/// included) and where each image's placeholders sit, as (row, count).
pub struct EditText {
    pub enc: Buf,
    pub lt: usize,
    pub slots: Vec<(usize, usize)>,
}

pub struct QwenImage {
    pub ops: Ops,
    pub root: PathBuf,
    pub te: Option<TextEncoder>,
    pub tr: Option<Transformer>,
    pub vae: Option<crate::vae::Decoder>,
    /// Loaded on the first edit: the text encoder's vision tower and the VAE encoder.
    pub vision: Option<crate::vision::Vision>,
    pub vae_enc: Option<crate::vae::Encoder>,
    /// The current edit's encoded prompt and condition latents, between encoding and prefix.
    edit: Option<(EditText, Vec<(Vec<f32>, usize, usize)>)>,
    pub low_memory: bool,
    pub int8: bool,
    /// Set from another thread to stop the current image at its next step.
    pub cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// Find the Qwen-Image 2.1 snapshot in the Hugging Face cache.
pub fn find_snapshot() -> Option<PathBuf> {
    let home = std::env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface"));
    let repo = home.join("hub/models--Qwen--Qwen-Image-2.1");
    let rev = std::fs::read_to_string(repo.join("refs/main")).ok()?;
    let p = repo.join("snapshots").join(rev.trim());
    p.join("transformer").is_dir().then_some(p)
}

impl QwenImage {
    pub fn new(root: &Path) -> Result<QwenImage> {
        Ok(QwenImage { ops: Ops::new()?, root: root.to_path_buf(), te: None, tr: None, vae: None, vision: None, vae_enc: None, edit: None, low_memory: false, int8: false, cancel: Default::default() })
    }

    pub fn load_all(&mut self) -> Result<()> {
        self.load_all_with(&mut |_, _, _| {})
    }

    /// Load everything; `part(name, done, of)` reports progress.
    pub fn load_all_with(&mut self, part: &mut dyn FnMut(&str, usize, usize)) -> Result<()> {
        let gb = || crate::rt::footprint() as f64 / 1e9;
        part("text encoder", 0, 0);
        self.load_te()?;
        let a = gb();
        part("transformer", 0, LAYERS);
        self.load_transformer(&mut |d, n| part("transformer", d, n))?;
        let b = gb();
        part("VAE", 0, 0);
        self.load_vae()?;
        eprintln!("buer-image: resident {:.1} GB (text encoder {a:.1}, transformer {:.1}, VAE {:.1})", gb(), b - a, gb() - b);
        Ok(())
    }

    fn load_te(&mut self) -> Result<()> {
        if self.te.is_none() {
            self.te = Some(TextEncoder::load_spec(&self.ops, &self.root, TE).context("load the text encoder")?);
        }
        Ok(())
    }

    fn load_vae(&mut self) -> Result<()> {
        if self.vae.is_none() {
            self.vae = Some(crate::vae::Decoder::load(&self.ops, &self.root.join("vae"))?);
        }
        Ok(())
    }

    pub fn load_transformer(&mut self, progress: &mut dyn FnMut(usize, usize)) -> Result<()> {
        if self.tr.is_none() {
            self.tr = Some(Transformer::load(&self.ops, &self.root, self.int8, progress).context("load the transformer")?);
        }
        Ok(())
    }

    /// Token ids of the text-to-image template and how many leading (system) tokens to drop.
    pub fn ids(&self, prompt: &str) -> Result<(Vec<u32>, usize)> {
        let tok = &self.te.as_ref().context("text encoder not loaded")?.tok;
        let prompt = if prompt.is_empty() { " " } else { prompt };
        let drop = tok.encode(SYS).len();
        let mut ids = tok.encode(&format!("{SYS}{USER}{prompt}"));
        ids.truncate(drop + 3 + MAX_PROMPT);
        ids.extend(tok.encode(SUFFIX));
        Ok((ids, drop))
    }

    fn load_edit(&mut self) -> Result<()> {
        if self.vision.is_none() {
            self.vision = Some(crate::vision::Vision::load(&self.ops, &self.root).context("load the vision encoder")?);
        }
        if self.vae_enc.is_none() {
            self.vae_enc = Some(crate::vae::Encoder::load(&self.ops, &self.root.join("vae")).context("load the VAE encoder")?);
        }
        Ok(())
    }

    /// Token ids of the image-conditioned template with each image's placeholder expanded to
    /// `counts[i]` tokens, the number of system tokens to drop, each image's first placeholder
    /// index, and every token's (t, h, w) rotary position (`grids[i]`: merged rows, cols).
    pub fn edit_ids(&self, prompt: &str, grids: &[(usize, usize)]) -> Result<(Vec<u32>, usize, Vec<usize>, Vec<[i64; 3]>)> {
        let tok = &self.te.as_ref().context("text encoder not loaded")?.tok;
        let pad = tok.token_id(IMAGE_PAD).context("tokenizer has no image placeholder")?;
        let prompt = if prompt.is_empty() { " " } else { prompt };
        let drop = tok.encode(SYS).len();
        let mut head = format!("{SYS}{USER}");
        for i in 0..grids.len() {
            head += &format!("{}<image{}><|vision_start|>{IMAGE_PAD}<|vision_end|>", if i > 0 { " " } else { "" }, i + 1);
        }
        let (mut ids, mut starts, mut pos) = (vec![], vec![], vec![]);
        let mut p = 0i64;
        let mut img = 0;
        for id in tok.encode(&head) {
            if id == pad {
                let (rows, cols) = grids[img];
                starts.push(ids.len());
                for r in 0..rows {
                    for c in 0..cols {
                        ids.push(pad);
                        pos.push([p, p + r as i64, p + c as i64]);
                    }
                }
                p += rows.max(cols) as i64;
                img += 1;
            } else {
                ids.push(id);
                pos.push([p; 3]);
                p += 1;
            }
        }
        if img != grids.len() {
            bail!("template has {img} image placeholders for {} images", grids.len());
        }
        let mut text = tok.encode(prompt);
        text.truncate(MAX_PROMPT);
        text.extend(tok.encode(SUFFIX));
        for id in text {
            ids.push(id);
            pos.push([p; 3]);
            p += 1;
        }
        Ok((ids, drop, starts, pos))
    }

    /// Prompt and condition images (already resized to multiples of 32) → encoder features.
    pub fn encode_edit(&mut self, prompt: &str, conds: &[crate::image::Rgba]) -> Result<EditText> {
        self.load_te()?;
        self.load_edit()?;
        let vis = self.vision.as_ref().unwrap();
        let feats = conds.iter().map(|c| vis.encode(&self.ops, &crate::image::over_white(c), c.h, c.w)).collect::<Result<Vec<_>>>()?;
        let grids: Vec<_> = feats.iter().map(|f| f.grid).collect();
        let (ids, drop, starts, pos) = self.edit_ids(prompt, &grids)?;
        let mm = crate::krea2::Multimodal { pos, spans: starts.iter().copied().zip(&feats).collect() };
        let (enc, lt) = self.te.as_ref().unwrap().encode_mm(&self.ops, &ids, drop, Some(&mm))?;
        Ok(EditText { enc, lt, slots: starts.iter().zip(&feats).map(|(&s, f)| (s - drop, f.n)).collect() })
    }

    /// Condition images → packed normalized VAE latents [(h/16)·(w/16), 64] with their grids.
    pub fn encode_conds(&mut self, conds: &[crate::image::Rgba]) -> Result<Vec<(Vec<f32>, usize, usize)>> {
        self.load_edit()?;
        let e = self.vae_enc.as_ref().unwrap();
        let s = e.scale();
        conds.iter().map(|c| Ok((e.encode(&self.ops, &crate::image::to_vae(c), c.h, c.w)?, c.h / s, c.w / s))).collect()
    }

    /// The prefix runs for an edit: text between the placeholder slots, each slot replaced by
    /// its image's latent tokens (four per slot).
    pub fn edit_runs<'a>(t: &EditText, conds: &'a [(Vec<f32>, usize, usize)]) -> Result<Vec<Run<'a>>> {
        let mut runs = vec![];
        let mut row = 0;
        for (&(start, n), (tok, gh, gw)) in t.slots.iter().zip(conds) {
            if gh * gw != 4 * n {
                bail!("image slot of {n} tokens for a {gh}x{gw} latent");
            }
            if start > row {
                runs.push(Run::Text(row, start - row));
            }
            runs.push(Run::Image(tok, *gh, *gw));
            row = start + n;
        }
        if row < t.lt {
            runs.push(Run::Text(row, t.lt - row));
        }
        Ok(runs)
    }

    /// Prompt → encoder features, bf16 [lt, 4096].
    pub fn encode_text(&mut self, prompt: &str) -> Result<(Buf, usize)> {
        self.load_te()?;
        let (ids, drop) = self.ids(prompt)?;
        self.te.as_ref().unwrap().encode_drop(&self.ops, &ids, drop)
    }

    /// Run the text rows through every block once (t = 0 modulation, causal attention) and
    /// keep each layer's keys and values.
    pub fn prefix(&mut self, enc: &Buf, lt: usize) -> Result<Prefix> {
        self.prefix_runs(enc, lt, &[Run::Text(0, lt)])
    }

    /// The joint prefix — text rows of `enc` and condition-image latents, in `runs` order —
    /// through every block once at t = 0, keeping each layer's keys and values. Attention is
    /// block-causal: causal over the sequence, bidirectional inside each image.
    pub fn prefix_runs(&mut self, enc: &Buf, lt: usize, runs: &[Run]) -> Result<Prefix> {
        self.load_transformer(&mut |_, _| {})?;
        let tr = self.tr.as_ref().unwrap();
        let ops = &self.ops;
        let g = &ops.gpu;
        // layout: segments (start, end, is_text) and rotary positions. Text advances one
        // position per token on all axes; an image freezes the frame at the current position,
        // centres its grid, then advances by its longer side.
        let (mut segs, mut pos, mut p, mut l) = (vec![], vec![], 0usize, 0usize);
        for r in runs {
            match *r {
                Run::Text(row, n) => {
                    if row + n > lt {
                        bail!("text run {row}+{n} past {lt} rows");
                    }
                    segs.push((l, l + n, true));
                    pos.extend((p..p + n).map(|t| [t as i64; 3]));
                    p += n;
                    l += n;
                }
                Run::Image(tok, gh, gw) => {
                    if tok.len() != gh * gw * Z {
                        bail!("condition latent: {} values for {gh}x{gw}", tok.len());
                    }
                    segs.push((l, l + gh * gw, false));
                    pos.extend(image_positions(p, gh, gw));
                    p += gh.max(gw);
                    l += gh * gw;
                }
            }
        }
        let t0 = &tr.time(ops, &[0.0])?[0];
        let mods = g.upload(&kernel_mod(&t0.0));
        let (c, s) = rope(&pos);
        let (cb, sb) = (g.upload(&c), g.upload(&s));
        let sc = Scratch::new(ops, l.max(lt), l, tr.int8);
        let x = g.buffer(l * D * 4);
        let xm = M::f32(&x, D);
        let (n1, t1, t1f) = (g.buffer(lt * CTX * 2), g.buffer(lt * D * 2), g.buffer(lt * D * 4));
        let conds: Vec<Buf> = runs
            .iter()
            .filter_map(|r| match r {
                Run::Image(tok, _, _) => Some(g.upload(&tok.iter().map(|&v| f32_to_bf16(v)).collect::<Vec<u16>>())),
                _ => None,
            })
            .collect();
        g.begin();
        // txt_in: zero-centred RMSNorm → Linear → GELU(tanh) → Linear (bf16 like the pipeline)
        ops.rmsnorm(M::bf16(enc, CTX), &tr.txt_norm, M::bf16(&n1, CTX), lt, CTX, EPS, true, None);
        ops.gemm(M::bf16(&n1, CTX), M::bf16(&tr.txt_in, CTX), M::bf16(&t1, D), lt, D, CTX);
        ops.copy(M::bf16(&t1, D), M::f32(&t1f, D), lt, D); // bf16-rounded like the pipeline
        ops.bias_act(M::f32(&t1f, D), None, M::bf16(&t1, D), lt, D, Act::GeluTanh);
        ops.gemm(M::bf16(&t1, D), M::bf16(&tr.txt_out, D), M::bf16(&sc.y, D), lt, D, D);
        let mut ci = 0;
        for (r, &(start, _, _)) in runs.iter().zip(&segs) {
            if let Run::Text(row, n) = *r {
                ops.copy(M::bf16(&sc.y, D).row(row), xm.row(start), n, D);
            }
        }
        for (r, &(start, _, _)) in runs.iter().zip(&segs) {
            if let Run::Image(_, gh, gw) = *r {
                // sc.y is free again: the serial encoder has run the text copies above
                let m = gh * gw;
                ops.gemm(M::bf16(&conds[ci], Z), M::bf16(&tr.img_in, Z), M::bf16(&sc.y, D), m, D, Z);
                ops.copy(M::bf16(&sc.y, D), xm.row(start), m, D);
                ci += 1;
            }
        }
        prep(ops, &x, l, &mods, &sc);
        let mut kv = vec![];
        for (li, b) in tr.blocks.iter().enumerate() {
            let cache = g.buffer(l * 2 * D * 2);
            block(ops, b, &x, l, 0, &mods, (&cb, &sb), &sc, None, Some(&cache), &segs, li + 1 == LAYERS, Tail::Next);
            kv.push(cache);
        }
        g.finish()?;
        Ok(Prefix { kv, lt: l, frame: p })
    }

    /// Prompt → PNG at `out`.
    pub fn generate(&mut self, gen: &Gen, out: &Path, on_step: &mut dyn FnMut(usize, usize)) -> Result<Report> {
        let mut r = Report { seed: gen.seed, ..Default::default() };
        let t = Instant::now();
        self.load_te()?;
        r.load += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut gen_sized;
        let gen = if gen.images.is_empty() {
            gen
        } else {
            gen_sized = Gen { images: vec![], latents: gen.latents.clone(), prompt: gen.prompt.clone(), ..*gen };
            let res = if gen.cond_res == 0 { COND_RES } else { gen.cond_res };
            let conds = gen.images.iter().map(|p| crate::image::load(p)).collect::<Result<Vec<_>>>()?;
            let conds: Vec<_> = conds
                .iter()
                .map(|c| {
                    let (w, h) = crate::image::dimensions((res * res) as f64, c.w as f64 / c.h as f64);
                    crate::image::resize(c, w, h)
                })
                .collect();
            if gen.width == 0 || gen.height == 0 {
                let last = conds.last().unwrap();
                let (w, h) = crate::image::dimensions((res * res) as f64, last.w as f64 / last.h as f64);
                (gen_sized.width, gen_sized.height) = (w, h);
            }
            gen_sized.width = gen_sized.width / 32 * 32;
            gen_sized.height = gen_sized.height / 32 * 32;
            self.edit = Some((self.encode_edit(&gen.prompt, &conds)?, self.encode_conds(&conds)?));
            &gen_sized
        };
        (r.width, r.height) = (gen.width, gen.height);
        let (enc, lt) = match &self.edit {
            Some(_) => (None, 0),
            None => {
                let (e, l) = self.encode_text(&gen.prompt)?;
                (Some(e), l)
            }
        };
        r.text += t.elapsed().as_secs_f64();
        if self.low_memory {
            self.te = None;
            self.vision = None;
            self.vae_enc = None;
        }
        let t = Instant::now();
        self.load_transformer(&mut |_, _| {})?;
        r.load += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let pre = match self.edit.take() {
            Some((et, conds)) => {
                let runs = Self::edit_runs(&et, &conds)?;
                self.prefix_runs(&et.enc, et.lt, &runs)?
            }
            None => self.prefix(enc.as_ref().unwrap(), lt)?,
        };
        r.text += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (x, ms) = self.denoise(gen, &pre, &mut |s, n, _, _| on_step(s, n))?;
        r.denoise = t.elapsed().as_secs_f64();
        r.steps_ms = ms;
        if self.low_memory {
            self.tr = None;
        }
        let t = Instant::now();
        self.load_vae()?;
        let vae = self.vae.as_ref().unwrap();
        let (gh, gw) = (gen.height / 16, gen.width / 16);
        let img = vae.decode(&self.ops, &unpack(&x, gh, gw), gh, gw)?;
        crate::vae::save(out, &img, gen.height, gen.width, vae.out_channels())?;
        r.decode = t.elapsed().as_secs_f64();
        Ok(r)
    }

    /// Denoise; returns the packed latents [N, 64] and per-step milliseconds.
    pub fn denoise(&mut self, gen: &Gen, pre: &Prefix, on_step: &mut dyn FnMut(usize, usize, &[f32], &[f32])) -> Result<(Vec<f32>, Vec<f64>)> {
        self.load_transformer(&mut |_, _| {})?;
        let tr = self.tr.as_ref().unwrap();
        let ops = &self.ops;
        let g = &ops.gpu;
        if gen.width % 32 != 0 || gen.height % 32 != 0 {
            bail!("width and height must be multiples of 32");
        }
        let (gh, gw) = (gen.height / 16, gen.width / 16);
        let n = gh * gw;
        let lt = pre.lt;
        let mut x: Vec<f32> = match &gen.latents {
            Some(v) => v.clone(),
            None => packed_noise(gen.seed, gh, gw),
        };
        if x.len() != n * Z {
            bail!("latents: {} values for {n} tokens", x.len());
        }
        for v in x.iter_mut() {
            *v = rd(*v);
        }
        let sig = sigmas(gen.steps, n);
        let times = tr.time(ops, &sig[..gen.steps])?;
        let (c, s) = rope(&image_positions(pre.frame, gh, gw));
        let (cb, sb) = (g.upload(&c), g.upload(&s));
        let sc = Scratch::new(ops, n, lt + n, tr.int8);
        let h = g.buffer(n * D * 4);
        let hm = M::f32(&h, D);
        let xin = g.buffer(n * Z * 2);
        let mods = g.buffer(4 * D * 4);
        let oscale = g.buffer(D * 4);
        let nimg = g.buffer(n * D * 2);
        let out = g.buffer(n * Z * 4);
        let mut ms = vec![];
        for step in 0..gen.steps {
            if self.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                anyhow::bail!("cancelled");
            }
            let (m, o) = &times[step];
            mods.slice_mut::<f32>().copy_from_slice(&kernel_mod(m));
            for (d, v) in oscale.slice_mut::<f32>().iter_mut().zip(o) {
                *d = rd(1.0 + v) - 1.0;
            }
            for (d, v) in xin.slice_mut::<u16>().iter_mut().zip(&x) {
                *d = f32_to_bf16(*v);
            }
            let t0 = Instant::now();
            g.begin();
            ops.gemm(M::bf16(&xin, Z), M::bf16(&tr.img_in, Z), M::bf16(&sc.y, D), n, D, Z);
            ops.copy(M::bf16(&sc.y, D), hm, n, D);
            prep(ops, &h, n, &mods, &sc);
            for (li, b) in tr.blocks.iter().enumerate() {
                let tail = if li + 1 == LAYERS { Tail::Final(Arg(&oscale, 0), &nimg) } else { Tail::Next };
                block(ops, b, &h, n, lt, &mods, (&cb, &sb), &sc, Some(&pre.kv[li]), None, &[], false, tail);
            }
            ops.gemm(M::bf16(&nimg, D), M::bf16(&tr.proj_out, D), M::f32(&out, Z), n, Z, D);
            g.finish()?;
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let v: Vec<f32> = out.slice::<f32>()[..n * Z].iter().map(|&v| rd(v)).collect();
            let dt = sig[step + 1] - sig[step];
            for i in 0..n * Z {
                x[i] = rd(x[i] + dt * v[i]);
            }
            on_step(step, gen.steps, &x, &v);
        }
        Ok((x, ms))
    }
}

/// Where a block's epilogue (residual + LayerNorm, fused) sends its output: the next block's
/// first linear (scale1 of the shared modulation), or the final norm (bf16, for proj_out).
enum Tail<'a> {
    Next,
    Final(Arg<'a>, &'a Buf),
}

/// The first block's input: LayerNorm(x) · (1 + scale1), prepared for its first linear.
fn prep(ops: &Ops, x: &Buf, l: usize, mods: &Buf, s: &Scratch) {
    let (o, sx) = s.dst(D);
    ops.res_ln(M::f32(x, D), None, Arg(mods, 0), o, sx, l, D, EPS);
}

/// One block over `l` query rows of the f32 stream `x`, whose normalized input is already in
/// the scratch (from [`prep`] or the previous block's tail).
///
/// - Prefix pass (`store`): `lp` = 0, block-causal self-attention over `segs`; the rows' K/V
///   go to `store`.
/// - Image pass (`cached`): the prompt's `lp` cached K/V rows sit in front of the image rows'
///   own, and the image attends to all of them without a mask.
#[allow(clippy::too_many_arguments)]
fn block(ops: &Ops, b: &Blk, x: &Buf, l: usize, lp: usize, mods: &Buf, rope: (&Buf, &Buf), s: &Scratch, cached: Option<&Buf>, store: Option<&Buf>, segs: &[(usize, usize, bool)], last: bool, tail: Tail) {
    let xm = M::f32(x, D);
    let m = |i: usize| Arg(mods, i * D * 4);
    let qkv = M::bf16(&s.qkv, 3 * D);
    if let Some(c) = cached {
        ops.copy(M::bf16(c, 2 * D), qkv.col(D), lp, 2 * D);
    }
    let q = qkv.row(lp);
    s.lin(ops, &b.qkv, D, q, l, 3 * D);
    ops.qk_norm_rope(q, &b.nq, &b.nk, Some(rope), l, H, H, EPS, false, true);
    if let Some(st) = store {
        ops.copy(q.col(D), M::bf16(st, 2 * D), l, 2 * D);
        if last {
            return; // the text rows' output after the last block is never read
        }
    }
    if store.is_some() {
        // prefix: each segment sees everything before it and itself, causally within text
        for &(a, e, text) in segs {
            ops.attn(q.row(a), qkv.col(D), qkv.col(2 * D), M::bf16(&s.a, D).row(a), None, e - a, e, H, H, Batch { causal: text, qoff: a, ..Default::default() });
        }
    } else {
        ops.attn(q, qkv.col(D), qkv.col(2 * D), M::bf16(&s.a, D), None, l, lp + l, H, H, Batch::default());
    }
    linear_q(ops, M::bf16(&s.a, D), &b.out, M::bf16(&s.y, D), l, D, D, &s.xq, &s.sx);
    let (o, sx) = s.dst(D);
    ops.res_ln(xm, Some((M::bf16(&s.y, D), m(1))), m(2), o, sx, l, D, EPS);
    s.lin(ops, &b.gu, D, M::bf16(&s.gu, 2 * FF), l, 2 * FF);
    let (o, sx) = s.dst(FF);
    ops.silu_mul_q(M::bf16(&s.gu, 2 * FF), o, sx, l, FF);
    s.lin(ops, &b.down, FF, M::bf16(&s.y, D), l, D);
    match tail {
        Tail::Next => {
            let (o, sx) = s.dst(D);
            ops.res_ln(xm, Some((M::bf16(&s.y, D), m(3))), m(0), o, sx, l, D, EPS);
        }
        Tail::Final(scale, out) => ops.res_ln(xm, Some((M::bf16(&s.y, D), m(3))), scale, M::bf16(out, D), None, l, D, EPS),
    }
}

/// Packed [N, 64] → latent [64, gh, gw] (channel-major).
pub fn unpack(x: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let n = gh * gw;
    let mut o = vec![0f32; Z * n];
    for i in 0..n {
        for c in 0..Z {
            o[c * n + i] = x[i * Z + c];
        }
    }
    o
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_schedule_matches_diffusers() {
        // FlowMatchEulerDiscreteScheduler (Qwen-Image 2.1 config), sigmas=linspace(1, 1/n, n), mu from N
        let s = sigmas(40, 4096);
        for (a, b) in s[..4].iter().zip([1.0, 0.9869637489318848, 0.97359299659729, 0.9598749279975891]) {
            assert!((a - b).abs() < 2e-6, "{a} vs {b}");
        }
        for (a, b) in s[38..].iter().zip([0.06788057088851929, 0.019999980926513672, 0.0]) {
            assert!((a - b).abs() < 2e-6, "{a} vs {b}");
        }
        let s = sigmas(8, 1024);
        for (a, b) in s.iter().zip([1.0, 0.9061342477798462, 0.8013588190078735, 0.6836543083190918]) {
            assert!((a - b).abs() < 2e-6, "{a} vs {b}");
        }
        assert!((s[6] - 0.2235991358757019).abs() < 2e-6);
    }

    #[test]
    fn image_grid_is_centred_after_the_text() {
        let p = image_positions(5, 4, 3);
        assert_eq!(p[0], [5, -2, -2]);
        assert_eq!(p[11], [5, 1, 0]);
    }

    #[test]
    fn modulation_folds_bf16_and_tanh() {
        let mut m = vec![0f32; 4 * D];
        m[0] = 0.3;
        m[D] = 0.5;
        let k = kernel_mod(&m);
        assert_eq!(k[0], rd(1.3) - 1.0);
        assert_eq!(k[D], rd(0.5f32.tanh()));
    }

    #[test]
    fn noise_packing_round_trips() {
        let x = packed_noise(3, 4, 6);
        let z = unpack(&x, 4, 6);
        assert_eq!(z[5 * 24 + 7], x[7 * 64 + 5]);
    }
}
