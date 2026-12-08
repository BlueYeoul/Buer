//! Krea 2 (Turbo): Qwen3-VL text encoder with layer taps → text fusion → 28-block single-stream
//! DiT with grouped-query attention and a sigmoid attention gate → flow-matching Euler.
//!
//! Exactness notes (all mathematically equivalent to the diffusers pipeline):
//! - The prompt template pads in the middle (`[prefix | prompt | PAD | suffix]`) and masks the
//!   pads everywhere. Only the valid tokens are kept, so no attention mask is needed and padded
//!   positions cost nothing. The text encoder's positions already count only valid tokens.
//! - The residual stream is kept in f32 (diffusers keeps it in bf16): slightly more accurate.

use crate::ops::{Act, Batch, Ops, M};
use crate::rt::{bf16_to_f32, f32_to_bf16, Arg, Buf};
use crate::st::SafeTensors;
use crate::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;

const D: usize = 6144;
const H: usize = 48;
const HKV: usize = 12;
const FF: usize = 16384;
const LAYERS: usize = 28;
const TD: usize = 2560; // text width
const TH: usize = 20;
const TFF: usize = 6912;
const NTAPS: usize = 12;
const TAPS: [usize; NTAPS] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35];
const EPS: f32 = 1e-5;

const PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
const SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
const DROP: usize = 34;
const MAX_TEXT: usize = 512;

pub fn rd(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

/// Rows of several tensors stacked into one bf16 weight buffer (`nn.Linear` layout).
pub fn stack_bf16(ops: &Ops, st: &SafeTensors, names: &[String]) -> Result<Buf> {
    let mut rows = 0;
    let mut k = 0;
    for n in names {
        let i = st.info(n)?;
        rows += i.shape[0];
        k = i.shape[1..].iter().product();
    }
    let b = ops.gpu.buffer(rows * k * 2);
    let dst = b.slice_mut::<u16>();
    let mut off = 0;
    for n in names {
        let len = st.info(n)?.numel();
        st.read_bf16(n, &mut dst[off..off + len])?;
        off += len;
    }
    Ok(b)
}

pub fn vec_f32(ops: &Ops, st: &SafeTensors, name: &str) -> Result<Buf> {
    Ok(ops.gpu.upload(&st.f32(name)?))
}

/// A linear layer's weight: bf16, or int8 with one scale per output channel (run on the
/// int8 matrix rate, twice bf16's, with activations quantized per token).
pub enum Lin {
    Bf16(Buf),
    Q8 { q: Buf, s: Buf },
}

impl Lin {
    pub fn new(ops: &Ops, w: Buf, rows: usize, k: usize, int8: bool) -> Result<Lin> {
        if !int8 {
            return Ok(Lin::Bf16(w));
        }
        let q = ops.gpu.buffer(rows * k);
        let s = ops.gpu.buffer(rows * 4);
        ops.gpu.begin();
        ops.quant_rows(M::bf16(&w, k), M::i8(&q, k), Arg(&s, 0), rows, k);
        ops.gpu.finish()?;
        Ok(Lin::Q8 { q, s })
    }
}

/// y[m, n] = x[m, k] · wᵀ through the weight's own path.
#[allow(clippy::too_many_arguments)]
pub fn linear(ops: &Ops, x: M, w: &Lin, y: M, m: usize, n: usize, k: usize, s: &Scratch) {
    linear_q(ops, x, w, y, m, n, k, &s.xq, &s.sx)
}

/// [`linear`] with explicit int8 activation scratch (`xq`: m·k bytes, `sx`: m f32).
#[allow(clippy::too_many_arguments)]
pub fn linear_q(ops: &Ops, x: M, w: &Lin, y: M, m: usize, n: usize, k: usize, xq: &Buf, sx: &Buf) {
    match w {
        Lin::Bf16(b) => ops.gemm(x, M::bf16(b, k), y, m, n, k),
        Lin::Q8 { q, s: ws } => {
            ops.quant_rows(x, M::i8(xq, k), Arg(sx, 0), m, k);
            ops.gemm_q8(M::i8(xq, k), Arg(sx, 0), M::i8(q, k), Arg(ws, 0), y, m, n, k);
        }
    }
}

/// One pre-norm attention + SwiGLU block (shared by the text fusion and the DiT).
pub struct Block {
    pub d: usize,
    pub h: usize,
    pub hkv: usize,
    pub ff: usize,
    qkvg: Lin, // [q | k | v | gate] rows
    out: Lin,
    gu: Lin, // [gate | up] rows
    down: Lin,
    n1: Buf,
    n2: Buf,
    nq: Buf,
    nk: Buf,
    pub table: Vec<f32>, // DiT: scale_shift_table [6, d]
}

impl Block {
    #[allow(clippy::too_many_arguments)]
    fn load(ops: &Ops, st: &SafeTensors, p: &str, d: usize, h: usize, hkv: usize, ff: usize, int8: bool) -> Result<Block> {
        let s = |x: &str| format!("{p}.{x}");
        let qc = (h + 2 * hkv) * 128 + d;
        Ok(Block {
            d,
            h,
            hkv,
            ff,
            qkvg: Lin::new(ops, stack_bf16(ops, st, &[s("attn.to_q.weight"), s("attn.to_k.weight"), s("attn.to_v.weight"), s("attn.to_gate.weight")])?, qc, d, int8)?,
            out: Lin::new(ops, stack_bf16(ops, st, &[s("attn.to_out.0.weight")])?, d, d, int8)?,
            gu: Lin::new(ops, stack_bf16(ops, st, &[s("ff.gate.weight"), s("ff.up.weight")])?, 2 * ff, d, int8)?,
            down: Lin::new(ops, stack_bf16(ops, st, &[s("ff.down.weight")])?, d, ff, int8)?,
            n1: vec_f32(ops, st, &s("norm1.weight"))?,
            n2: vec_f32(ops, st, &s("norm2.weight"))?,
            nq: vec_f32(ops, st, &s("attn.norm_q.weight"))?,
            nk: vec_f32(ops, st, &s("attn.norm_k.weight"))?,
            table: if st.has(&s("scale_shift_table")) { st.f32(&s("scale_shift_table"))? } else { vec![] },
        })
    }

    fn qkvg_cols(&self) -> usize {
        (self.h + 2 * self.hkv) * 128 + self.d
    }
}

/// Scratch activations, sized for the largest use.
pub struct Scratch {
    n: Buf,
    qkvg: Buf,
    a: Buf,
    y: Buf,
    gu: Buf,
    s: Buf,
    xq: Buf, // int8 activations (int8 layers)
    sx: Buf,
}

impl Scratch {
    pub fn new(ops: &Ops, rows: usize, b: &Block) -> Scratch {
        let g = &ops.gpu;
        Scratch {
            n: g.buffer(rows * b.d * 2),
            qkvg: g.buffer(rows * b.qkvg_cols() * 2),
            a: g.buffer(rows * b.d * 2),
            y: g.buffer(rows * b.d * 2),
            gu: g.buffer(rows * 2 * b.ff * 2),
            s: g.buffer(rows * b.ff * 2),
            xq: g.buffer(rows * b.ff.max(b.d)),
            sx: g.buffer(rows * 4),
        }
    }
    fn fits(&self, rows: usize, b: &Block) -> bool {
        self.qkvg.len >= rows * b.qkvg_cols() * 2 && self.gu.len >= rows * 4 * b.ff && self.n.len >= rows * b.d * 2
    }
}

/// x (f32 [l, d]) through one block. `mods`: f32 buffer holding [prescale, preshift, pregate,
/// postscale, postshift, postgate] × d at element offset `off`.
#[allow(clippy::too_many_arguments)]
pub fn run_block(ops: &Ops, b: &Block, x: &Buf, l: usize, mods: Option<(&Buf, usize)>, rope: Option<(&Buf, &Buf)>, batch: Batch, s: &Scratch) {
    let (d, h, hkv, ff) = (b.d, b.h, b.hkv, b.ff);
    let xm = M::f32(x, d);
    let qc = b.qkvg_cols();
    let m = |i: usize| mods.map(|(buf, off)| Arg(buf, (off + i * d) * 4));
    ops.rmsnorm(xm, &b.n1, M::bf16(&s.n, d), l, d, EPS, true, mods.map(|_| (m(0).unwrap(), m(1).unwrap())));
    linear(ops, M::bf16(&s.n, d), &b.qkvg, M::bf16(&s.qkvg, qc), l, qc, d, s);
    let q = M::bf16(&s.qkvg, qc);
    ops.qk_norm_rope(q, &b.nq, &b.nk, rope, l, h, hkv, EPS, true, true);
    // Batched: `batch.n` sequences of `batch.q` rows each (strides given in rows here).
    let (bt, seq) = if batch.n > 1 { (Batch { q: batch.q * qc, kv: batch.kv * qc, o: batch.o * d, ..batch }, batch.q) } else { (batch, l) };
    ops.attn(q, q.col(h * 128), q.col((h + hkv) * 128), M::bf16(&s.a, d), Some(q.col((h + 2 * hkv) * 128)), seq, seq, h, hkv, bt);
    linear(ops, M::bf16(&s.a, d), &b.out, M::bf16(&s.y, d), l, d, d, s);
    ops.residual(xm, M::bf16(&s.y, d), m(2), l, d);
    ops.rmsnorm(xm, &b.n2, M::bf16(&s.n, d), l, d, EPS, true, mods.map(|_| (m(3).unwrap(), m(4).unwrap())));
    linear(ops, M::bf16(&s.n, d), &b.gu, M::bf16(&s.gu, 2 * ff), l, 2 * ff, d, s);
    ops.silu_mul(M::bf16(&s.gu, 2 * ff), M::bf16(&s.s, ff), l, ff);
    linear(ops, M::bf16(&s.s, ff), &b.down, M::bf16(&s.y, d), l, d, ff, s);
    ops.residual(xm, M::bf16(&s.y, d), m(5), l, d);
}

// ------------------------------------------------------------------ text encoder (Qwen3-VL text)

struct TeLayer {
    qkv: Buf,
    o: Buf,
    gu: Buf,
    down: Buf,
    ln1: Buf,
    ln2: Buf,
    qn: Buf,
    kn: Buf,
}

/// Shape of a Qwen3(-VL) text model and which hidden states a pipeline reads from it.
#[derive(Clone, Copy)]
pub struct TeSpec {
    pub d: usize,
    pub ff: usize,
    /// Weight-name prefix of the decoder layers' parent (`…layers.N`).
    pub prefix: &'static str,
    /// Tokenizer path relative to the snapshot root.
    pub tokenizer: &'static str,
    /// Hidden-state indices to keep (0 = embeddings, i = after layer i, pre-final-norm).
    pub taps: &'static [usize],
    /// Round the residual stream to bf16 after each add, as the bf16 reference does. Matters
    /// for the last layer's massive activations (Qwen-Image 2.1 reads the last layer).
    pub bf16_stream: bool,
}

pub const KREA_TE: TeSpec = TeSpec { d: TD, ff: TE_FF, prefix: "language_model", tokenizer: "tokenizer/tokenizer.json", taps: &TAPS, bf16_stream: false };

/// Images inside a token sequence: per-token (t, h, w) rotary positions, and for each image
/// the index of its first placeholder token with its vision features.
pub struct Multimodal<'a> {
    pub pos: Vec<[i64; 3]>,
    pub spans: Vec<(usize, &'a crate::vision::Features)>,
}

pub struct TextEncoder {
    st: SafeTensors,
    layers: Vec<TeLayer>,
    pub tok: Tokenizer,
    pub spec: TeSpec,
}

const TE_H: usize = 32;
const TE_KV: usize = 8;
const TE_FF: usize = 9728;
const TE_THETA: f64 = 5_000_000.0;

impl TextEncoder {
    pub fn load(ops: &Ops, root: &Path) -> Result<TextEncoder> {
        Self::load_spec(ops, root, KREA_TE)
    }

    pub fn load_spec(ops: &Ops, root: &Path, spec: TeSpec) -> Result<TextEncoder> {
        let st = SafeTensors::open_dir(&root.join("text_encoder"))?;
        let tok = Tokenizer::load(&root.join(spec.tokenizer))?;
        // Only layers up to the last tap run: layer i's output is hidden_states[i + 1].
        let n = *spec.taps.iter().max().unwrap();
        let mut layers = vec![];
        for i in 0..n {
            let p = format!("{}.layers.{i}", spec.prefix);
            let s = |x: &str| format!("{p}.{x}");
            layers.push(TeLayer {
                qkv: stack_bf16(ops, &st, &[s("self_attn.q_proj.weight"), s("self_attn.k_proj.weight"), s("self_attn.v_proj.weight")])?,
                o: stack_bf16(ops, &st, &[s("self_attn.o_proj.weight")])?,
                gu: stack_bf16(ops, &st, &[s("mlp.gate_proj.weight"), s("mlp.up_proj.weight")])?,
                down: stack_bf16(ops, &st, &[s("mlp.down_proj.weight")])?,
                ln1: vec_f32(ops, &st, &s("input_layernorm.weight"))?,
                ln2: vec_f32(ops, &st, &s("post_attention_layernorm.weight"))?,
                qn: vec_f32(ops, &st, &s("self_attn.q_norm.weight"))?,
                kn: vec_f32(ops, &st, &s("self_attn.k_norm.weight"))?,
            });
        }
        Ok(TextEncoder { st, layers, tok, spec })
    }

    /// Token ids of the Krea 2 template for `prompt`, valid tokens only (pads dropped).
    pub fn ids(&self, prompt: &str) -> Vec<u32> {
        let mut ids = self.tok.encode(&format!("{PREFIX}{prompt}"));
        ids.truncate(MAX_TEXT + DROP - 5);
        ids.extend(self.tok.encode(SUFFIX));
        ids
    }

    /// Krea 2: tapped hidden states for the kept tokens, bf16 [(l - DROP) * 12, 2560].
    pub fn encode(&self, ops: &Ops, ids: &[u32]) -> Result<(Buf, usize)> {
        self.encode_drop(ops, ids, DROP)
    }

    /// Hidden states at the spec's taps for tokens `drop..`: bf16 [(l - drop) * ntaps, d],
    /// row t*ntaps + tap.
    pub fn encode_drop(&self, ops: &Ops, ids: &[u32], drop: usize) -> Result<(Buf, usize)> {
        self.encode_mm(ops, ids, drop, None)
    }

    /// [`Self::encode_drop`] with images (Qwen3-VL): each span's rows take the vision tower's
    /// merged tokens, rotary positions are the interleaved 3D (t, h, w) ones, and the DeepStack
    /// features are added to the image rows after the first layers.
    pub fn encode_mm(&self, ops: &Ops, ids: &[u32], drop: usize, mm: Option<&Multimodal>) -> Result<(Buf, usize)> {
        let g = &ops.gpu;
        let (td, ff, taps_at) = (self.spec.d, self.spec.ff, self.spec.taps);
        let ntaps = taps_at.len();
        let l = ids.len();
        if l <= drop {
            bail!("prompt template too short");
        }
        let lt = l - drop;
        let qkvc = (TE_H + 2 * TE_KV) * 128;
        let emb = format!("{}.embed_tokens.weight", self.spec.prefix);
        // embeddings (rows read straight from the file)
        let x = g.buffer(l * td * 4);
        {
            let xs = x.slice_mut::<f32>();
            let mut row = vec![0u8; td * 2];
            for (t, &id) in ids.iter().enumerate() {
                self.st.read_rows_raw(&emb, id as usize, 1, &mut row)?;
                for j in 0..td {
                    xs[t * td + j] = bf16_to_f32(u16::from_le_bytes([row[2 * j], row[2 * j + 1]]));
                }
            }
        }
        // rotary: text positions are equal on all three mRoPE axes, so without images this is
        // plain RoPE (halves). Interleaved mRoPE (sections 24/20/20): pair j < 60 reads the h
        // axis when j % 3 == 1 and the w axis when j % 3 == 2; every other pair reads t.
        if let Some(m) = mm {
            if m.pos.len() != l {
                bail!("{} positions for {l} tokens", m.pos.len());
            }
        }
        let mut cs = vec![0f32; l * 64];
        let mut sn = vec![0f32; l * 64];
        for t in 0..l {
            for j in 0..64 {
                let axis = if j < 60 { [0, 1, 2][j % 3] } else { 0 };
                let p = mm.map(|m| m.pos[t][axis]).unwrap_or(t as i64);
                // f32 angles like the reference with images; the verified text-only path keeps f64
                let f = match mm {
                    Some(_) => (p as f32 * (1.0 / TE_THETA.powf((2 * j) as f64 / 128.0)) as f32) as f64,
                    None => (p as f64) * TE_THETA.powf(-(2.0 * j as f64) / 128.0),
                };
                cs[t * 64 + j] = f.cos() as f32;
                sn[t * 64 + j] = f.sin() as f32;
            }
        }
        let (cb, sb) = (g.upload(&cs), g.upload(&sn));
        let n = g.buffer(l * td * 2);
        let qkv = g.buffer(l * qkvc * 2);
        let a = g.buffer(l * TE_H * 128 * 2);
        let y = g.buffer(l * td * 2);
        let gu = g.buffer(l * 2 * ff * 2);
        let s = g.buffer(l * ff * 2);
        let taps = g.buffer(lt * ntaps * td * 2);
        let xm = M::f32(&x, td);
        let round = self.spec.bf16_stream;
        g.begin();
        for (start, f) in mm.map(|m| m.spans.as_slice()).unwrap_or(&[]) {
            if start + f.n > l || f.deep.len() > self.layers.len() {
                bail!("image span {start}+{} does not fit {l} tokens", f.n);
            }
            ops.copy(M::bf16(&f.embeds, td), xm.row(*start), f.n, td);
        }
        if let Some(k) = taps_at.iter().position(|&t| t == 0) {
            ops.copy(xm.row(drop), M::bf16(&taps, ntaps * td).col(k * td), lt, td);
        }
        for (i, ly) in self.layers.iter().enumerate() {
            ops.rmsnorm(xm, &ly.ln1, M::bf16(&n, td), l, td, 1e-6, false, None);
            ops.gemm(M::bf16(&n, td), M::bf16(&ly.qkv, td), M::bf16(&qkv, qkvc), l, qkvc, td);
            let q = M::bf16(&qkv, qkvc);
            ops.qk_norm_rope(q, &ly.qn, &ly.kn, Some((&cb, &sb)), l, TE_H, TE_KV, 1e-6, false, false);
            ops.attn(q, q.col(TE_H * 128), q.col((TE_H + TE_KV) * 128), M::bf16(&a, TE_H * 128), None, l, l, TE_H, TE_KV, Batch { causal: true, ..Default::default() });
            ops.gemm(M::bf16(&a, TE_H * 128), M::bf16(&ly.o, TE_H * 128), M::bf16(&y, td), l, td, TE_H * 128);
            ops.residual(xm, M::bf16(&y, td), None, l, td);
            if round {
                ops.copy(xm, M::bf16(&n, td), l, td);
                ops.copy(M::bf16(&n, td), xm, l, td);
            }
            ops.rmsnorm(xm, &ly.ln2, M::bf16(&n, td), l, td, 1e-6, false, None);
            ops.gemm(M::bf16(&n, td), M::bf16(&ly.gu, td), M::bf16(&gu, 2 * ff), l, 2 * ff, td);
            ops.silu_mul(M::bf16(&gu, 2 * ff), M::bf16(&s, ff), l, ff);
            ops.gemm(M::bf16(&s, ff), M::bf16(&ly.down, ff), M::bf16(&y, td), l, td, ff);
            ops.residual(xm, M::bf16(&y, td), None, l, td);
            if round {
                ops.copy(xm, M::bf16(&n, td), l, td);
                ops.copy(M::bf16(&n, td), xm, l, td);
            }
            for (start, f) in mm.map(|m| m.spans.as_slice()).unwrap_or(&[]) {
                if let Some(d) = f.deep.get(i) {
                    ops.residual(xm.row(*start), M::bf16(d, td), None, f.n, td);
                    ops.copy(xm.row(*start), M::bf16(&n, td), f.n, td);
                    ops.copy(M::bf16(&n, td), xm.row(*start), f.n, td);
                }
            }
            if let Some(k) = taps_at.iter().position(|&t| t == i + 1) {
                ops.copy(xm.row(drop), M::bf16(&taps, ntaps * td).col(k * td), lt, td);
            }
        }
        g.finish()?;
        Ok((taps, lt))
    }
}

// ------------------------------------------------------------------ transformer

pub struct Transformer {
    fusion_lw: Vec<Block>,
    fusion_ref: Vec<Block>,
    projector: Vec<f32>,
    txt_norm: Buf,
    txt_l1: Buf,
    txt_b1: Buf,
    txt_l2: Buf,
    txt_b2: Buf,
    img_in: Buf,
    img_b: Buf,
    t1: Buf,
    t1b: Vec<f32>,
    t2: Buf,
    t2b: Vec<f32>,
    tmod: Buf,
    tmodb: Vec<f32>,
    blocks: Vec<Block>,
    final_table: Vec<f32>,
    final_norm: Buf,
    final_w: Buf,
    final_b: Vec<f32>,
}

impl Transformer {
    pub fn load(ops: &Ops, root: &Path, int8: bool, progress: &mut dyn FnMut(usize, usize)) -> Result<Transformer> {
        let st = SafeTensors::open_dir(&root.join("transformer"))?;
        let one = |n: &str| stack_bf16(ops, &st, &[n.to_string()]);
        let fl = |n: &str| st.f32(n);
        let mut blocks = vec![];
        for i in 0..LAYERS {
            progress(i, LAYERS);
            blocks.push(Block::load(ops, &st, &format!("transformer_blocks.{i}"), D, H, HKV, FF, int8)?);
        }
        progress(LAYERS, LAYERS);
        Ok(Transformer {
            fusion_lw: (0..2).map(|i| Block::load(ops, &st, &format!("text_fusion.layerwise_blocks.{i}"), TD, TH, TH, TFF, false)).collect::<Result<_>>()?,
            fusion_ref: (0..2).map(|i| Block::load(ops, &st, &format!("text_fusion.refiner_blocks.{i}"), TD, TH, TH, TFF, false)).collect::<Result<_>>()?,
            projector: fl("text_fusion.projector.weight")?,
            txt_norm: vec_f32(ops, &st, "txt_in.norm.weight")?,
            txt_l1: one("txt_in.linear_1.weight")?,
            txt_b1: vec_f32(ops, &st, "txt_in.linear_1.bias")?,
            txt_l2: one("txt_in.linear_2.weight")?,
            txt_b2: vec_f32(ops, &st, "txt_in.linear_2.bias")?,
            img_in: one("img_in.weight")?,
            img_b: vec_f32(ops, &st, "img_in.bias")?,
            t1: one("time_embed.linear_1.weight")?,
            t1b: fl("time_embed.linear_1.bias")?,
            t2: one("time_embed.linear_2.weight")?,
            t2b: fl("time_embed.linear_2.bias")?,
            tmod: one("time_mod_proj.weight")?,
            tmodb: fl("time_mod_proj.bias")?,
            blocks,
            final_table: fl("final_layer.scale_shift_table")?,
            final_norm: vec_f32(ops, &st, "final_layer.norm.weight")?,
            final_w: one("final_layer.linear.weight")?,
            final_b: fl("final_layer.linear.bias")?,
        })
    }

    /// Text features (f32 [lt, 6144]) from the tapped encoder states. Timestep independent.
    pub fn text(&self, ops: &Ops, taps: &Buf, lt: usize) -> Result<Buf> {
        let g = &ops.gpu;
        let rows = lt * NTAPS;
        let s = Scratch::new(ops, rows, &self.fusion_lw[0]);
        let x = g.buffer(rows * TD * 4);
        g.begin();
        ops.copy(M::bf16(taps, TD), M::f32(&x, TD), rows, TD);
        for b in &self.fusion_lw {
            run_block(ops, b, &x, rows, None, None, Batch { n: lt, q: NTAPS, kv: NTAPS, o: NTAPS, ..Default::default() }, &s);
        }
        g.finish()?;
        dump("lw1", &x.slice::<f32>()[..rows * TD]);
        // projector: Linear(12 → 1) over the layer axis (diffusers keeps the stream in bf16).
        let xr = g.buffer(lt * TD * 4);
        {
            let (src, dst) = (x.slice::<f32>(), xr.slice_mut::<f32>());
            for t in 0..lt {
                for j in 0..TD {
                    let v: f32 = (0..NTAPS).map(|k| self.projector[k] * rd(src[(t * NTAPS + k) * TD + j])).sum();
                    dst[t * TD + j] = rd(v);
                }
            }
        }
        dump("proj", &xr.slice::<f32>()[..lt * TD]);
        let out = g.buffer(lt * D * 4);
        let t1 = g.buffer(lt * D * 4);
        let t1b = g.buffer(lt * D * 2);
        let n = g.buffer(lt * TD * 2);
        for (i, b) in self.fusion_ref.iter().enumerate() {
            g.begin();
            run_block(ops, b, &xr, lt, None, None, Batch::default(), &s);
            g.finish()?;
            dump(&format!("ref{i}"), &xr.slice::<f32>()[..lt * TD]);
        }
        g.begin();
        ops.rmsnorm(M::f32(&xr, TD), &self.txt_norm, M::bf16(&n, TD), lt, TD, EPS, true, None);
        ops.gemm(M::bf16(&n, TD), M::bf16(&self.txt_l1, TD), M::f32(&t1, D), lt, D, TD);
        ops.bias_act(M::f32(&t1, D), Some(&self.txt_b1), M::bf16(&t1b, D), lt, D, Act::GeluTanh);
        ops.gemm(M::bf16(&t1b, D), M::bf16(&self.txt_l2, D), M::f32(&t1, D), lt, D, D);
        ops.bias_act(M::f32(&t1, D), Some(&self.txt_b2), M::f32(&out, D), lt, D, Act::None);
        g.finish()?;
        for v in out.slice_mut::<f32>() {
            *v = rd(*v);
        }
        Ok(out)
    }

    /// For each timestep: temb (bf16-rounded, [D]) and the shared modulation temb_mod ([6D]).
    pub fn time(&self, ops: &Ops, ts: &[f32]) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let g = &ops.gpu;
        let n = ts.len();
        let mut e = vec![0u16; n * 256];
        for (i, &t) in ts.iter().enumerate() {
            let t = rd(t) as f64 * 1000.0;
            for j in 0..128 {
                let f = (-(1e4f64).ln() * j as f64 / 128.0).exp() as f32 as f64;
                let a = (t as f32 as f64 * f) as f32;
                e[i * 256 + j] = f32_to_bf16(a.cos());
                e[i * 256 + 128 + j] = f32_to_bf16(a.sin());
            }
        }
        let eb = g.upload(&e);
        let h1 = g.buffer(n * D * 4);
        let h1b = g.buffer(n * D * 2);
        g.begin();
        ops.gemm(M::bf16(&eb, 256), M::bf16(&self.t1, 256), M::f32(&h1, D), n, D, 256);
        g.finish()?;
        {
            let (a, b) = (h1.slice::<f32>(), h1b.slice_mut::<u16>());
            for i in 0..n * D {
                let v = rd(a[i] + rd(self.t1b[i % D]));
                b[i] = f32_to_bf16(gelu_tanh(v));
            }
        }
        g.begin();
        ops.gemm(M::bf16(&h1b, D), M::bf16(&self.t2, D), M::f32(&h1, D), n, D, D);
        g.finish()?;
        let temb: Vec<f32> = h1.slice::<f32>().iter().enumerate().map(|(i, v)| rd(*v + rd(self.t2b[i % D]))).collect();
        {
            let b = h1b.slice_mut::<u16>();
            for i in 0..n * D {
                b[i] = f32_to_bf16(gelu_tanh(temb[i]));
            }
        }
        let m = g.buffer(n * 6 * D * 4);
        g.begin();
        ops.gemm(M::bf16(&h1b, D), M::bf16(&self.tmod, D), M::f32(&m, 6 * D), n, 6 * D, D);
        g.finish()?;
        let ms = m.slice::<f32>();
        Ok((0..n).map(|i| (temb[i * D..(i + 1) * D].to_vec(), (0..6 * D).map(|j| rd(ms[i * 6 * D + j] + rd(self.tmodb[j]))).collect())).collect())
    }
}

/// Debugging: write an intermediate to $BUER_IMAGE_DUMP/<name>.f32.
pub fn dump(name: &str, v: &[f32]) {
    if let Some(d) = std::env::var_os("BUER_IMAGE_DUMP") {
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let _ = std::fs::write(std::path::Path::new(&d).join(format!("{name}.f32")), b);
    }
}

pub fn gelu_tanh(v: f32) -> f32 {
    0.5 * v * (1.0 + (0.797_884_6_f32 * (v + 0.044715 * v * v * v)).tanh())
}

/// Rotary tables (cos, sin) [l, 64] for `lt` text tokens at the origin then a gh × gw grid at (0, h, w).
fn rope_tables(lt: usize, gh: usize, gw: usize) -> (Vec<f32>, Vec<f32>) {
    let l = lt + gh * gw;
    let mut c = vec![1f32; l * 64];
    let mut s = vec![0f32; l * 64];
    let axes = [(0usize, 32usize), (16, 48), (40, 48)]; // (first pair, axis dim)
    for i in 0..gh * gw {
        let pos = [0.0f64, (i / gw) as f64, (i % gw) as f64];
        for (ax, &(p0, dim)) in axes.iter().enumerate() {
            for j in 0..dim / 2 {
                let f = pos[ax] * 1000f64.powf(-(2.0 * j as f64) / dim as f64);
                c[(lt + i) * 64 + p0 + j] = f.cos() as f32;
                s[(lt + i) * 64 + p0 + j] = f.sin() as f32;
            }
        }
    }
    (c, s)
}

/// Krea 2 sigma schedule: linspace(1, 1/n, n), exponential shift with mu (1.15 for Turbo), then 0.
pub fn sigmas(n: usize, mu: f64) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n)
        .map(|i| {
            let s = if n == 1 { 1.0 } else { 1.0 - (1.0 - 1.0 / n as f64) * i as f64 / (n - 1) as f64 };
            let s = s as f32 as f64;
            (mu.exp() / (mu.exp() + (1.0 / s - 1.0))) as f32
        })
        .collect();
    v.push(0.0);
    v
}

pub struct Krea2 {
    pub ops: Ops,
    pub root: PathBuf,
    pub te: Option<TextEncoder>,
    pub tr: Option<Transformer>,
    pub vae: Option<crate::vae::Decoder>,
    /// Drop each part after use (one-shot CLI); a server keeps everything resident.
    pub low_memory: bool,
    /// Run the DiT's linear layers in int8 (W8A8): twice the matrix rate, half the memory.
    pub int8: bool,
    /// Set from another thread to stop the current image at its next step.
    pub cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

/// What one generation cost, in seconds.
#[derive(Debug, Default, Clone)]
pub struct Report {
    pub load: f64,
    pub text: f64,
    pub denoise: f64,
    pub steps_ms: Vec<f64>,
    pub decode: f64,
    pub seed: u64,
    /// The output size, when the engine chose it (edits sized from the condition image).
    pub width: usize,
    pub height: usize,
}

pub struct Gen {
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub seed: u64,
    /// Packed initial latents [N, 64] (for comparisons); otherwise drawn from `seed`.
    pub latents: Option<Vec<f32>>,
    /// Condition images (Qwen-Image 2.1 editing). With images, a width or height of 0 takes
    /// the size from the last image's aspect ratio.
    pub images: Vec<PathBuf>,
    /// Side of the area condition images are resized to (0: 1024, the pipeline default).
    pub cond_res: usize,
}

pub struct Timing {
    pub text_ms: f64,
    pub steps_ms: Vec<f64>,
}

/// Find the Krea 2 Turbo snapshot in the Hugging Face cache.
pub fn find_snapshot() -> Option<PathBuf> {
    let home = std::env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface"));
    let repo = home.join("hub/models--krea--Krea-2-Turbo");
    let rev = std::fs::read_to_string(repo.join("refs/main")).ok()?;
    let p = repo.join("snapshots").join(rev.trim());
    p.join("transformer").is_dir().then_some(p)
}

impl Krea2 {
    pub fn new(root: &Path) -> Result<Krea2> {
        Ok(Krea2 { ops: Ops::new()?, root: root.to_path_buf(), te: None, tr: None, vae: None, low_memory: false, int8: false, cancel: Default::default() })
    }

    /// Load every part now (a server does this at start).
    pub fn load_all(&mut self) -> Result<()> {
        self.load_all_with(&mut |_, _, _| {})
    }

    /// Load everything; `part(name, done, of)` reports progress.
    pub fn load_all_with(&mut self, part: &mut dyn FnMut(&str, usize, usize)) -> Result<()> {
        part("text encoder", 0, 0);
        if self.te.is_none() {
            self.te = Some(TextEncoder::load(&self.ops, &self.root).context("load the text encoder")?);
        }
        part("transformer", 0, LAYERS);
        self.load_transformer(&mut |d, n| part("transformer", d, n))?;
        part("VAE", 0, 0);
        if self.vae.is_none() {
            self.vae = Some(crate::vae::Decoder::load(&self.ops, &self.root.join("vae"))?);
        }
        Ok(())
    }

    /// Prompt → PNG at `out`.
    pub fn generate(&mut self, g: &Gen, out: &Path, on_step: &mut dyn FnMut(usize, usize)) -> Result<Report> {
        if !g.images.is_empty() {
            bail!("Krea 2 Turbo cannot edit images; use qwen-image");
        }
        let mut r = Report { seed: g.seed, ..Default::default() };
        let t = Instant::now();
        if self.te.is_none() {
            self.te = Some(TextEncoder::load(&self.ops, &self.root).context("load the text encoder")?);
        }
        r.load += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let te = self.te.as_ref().unwrap();
        let ids = te.ids(&g.prompt);
        let (taps, lt) = te.encode(&self.ops, &ids)?;
        r.text += t.elapsed().as_secs_f64();
        if self.low_memory {
            self.te = None;
        }
        let t = Instant::now();
        self.load_transformer(&mut |_, _| {})?;
        r.load += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let txt = self.tr.as_ref().unwrap().text(&self.ops, &taps, lt)?;
        r.text += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let (x, ms) = self.denoise(g, &txt, lt, &mut |s, n, _, _| on_step(s, n))?;
        r.denoise = t.elapsed().as_secs_f64();
        r.steps_ms = ms;
        if self.low_memory {
            self.tr = None;
        }
        let t = Instant::now();
        if self.vae.is_none() {
            self.vae = Some(crate::vae::Decoder::load(&self.ops, &self.root.join("vae"))?);
        }
        let img = self.vae.as_ref().unwrap().decode(&self.ops, &unpack(&x, g.height / 16, g.width / 16), g.height / 8, g.width / 8)?;
        crate::vae::write_png(out, &crate::vae::to_rgb8(&img, g.height, g.width), g.width, g.height)?;
        r.decode = t.elapsed().as_secs_f64();
        Ok(r)
    }

    /// Text features for a prompt: (features f32 [lt, 6144], lt). Loads the text encoder if needed.
    pub fn encode_prompt(&mut self, prompt: &str) -> Result<(Buf, usize)> {
        if self.te.is_none() {
            self.te = Some(TextEncoder::load(&self.ops, &self.root).context("load the text encoder")?);
        }
        let te = self.te.as_ref().unwrap();
        let ids = te.ids(prompt);
        let (taps, lt) = te.encode(&self.ops, &ids)?;
        self.load_transformer(&mut |_, _| {})?;
        let feats = self.tr.as_ref().unwrap().text(&self.ops, &taps, lt)?;
        Ok((feats, lt))
    }

    pub fn load_transformer(&mut self, progress: &mut dyn FnMut(usize, usize)) -> Result<()> {
        if self.tr.is_none() {
            self.tr = Some(Transformer::load(&self.ops, &self.root, self.int8, progress).context("load the transformer")?);
        }
        Ok(())
    }

    /// Denoise; returns the packed latents [N, 64] (f32) and timings.
    pub fn denoise(&mut self, g: &Gen, txt: &Buf, lt: usize, on_step: &mut dyn FnMut(usize, usize, &[f32], &[f32])) -> Result<(Vec<f32>, Vec<f64>)> {
        self.load_transformer(&mut |_, _| {})?;
        let tr = self.tr.as_ref().unwrap();
        let ops = &self.ops;
        let gpu = &ops.gpu;
        if g.width % 16 != 0 || g.height % 16 != 0 {
            bail!("width and height must be multiples of 16");
        }
        let (gh, gw) = (g.height / 16, g.width / 16);
        let n = gh * gw;
        let l = lt + n;
        let mut x: Vec<f32> = match &g.latents {
            Some(v) => v.clone(),
            None => crate::noise::packed_latents(g.seed, 16, g.height / 8, g.width / 8),
        };
        if x.len() != n * 64 {
            bail!("latents: {} values for {n} tokens", x.len());
        }
        for v in x.iter_mut() {
            *v = rd(*v);
        }
        let sig = sigmas(g.steps, 1.15);
        let times = tr.time(ops, &sig[..g.steps])?;
        let (c, s) = rope_tables(lt, gh, gw);
        let (cb, sb) = (gpu.upload(&c), gpu.upload(&s));
        let scratch = Scratch::new(ops, l, &tr.blocks[0]);
        assert!(scratch.fits(l, &tr.blocks[0]));
        let h = gpu.buffer(l * D * 4);
        let xin = gpu.buffer(n * 64 * 2);
        let mods = gpu.buffer(LAYERS * 6 * D * 4);
        let fmod = gpu.buffer(2 * D * 4);
        let nimg = gpu.buffer(n * D * 2);
        let out = gpu.buffer(n * 64 * 4);
        let mut ms = vec![];
        for step in 0..g.steps {
            if self.cancel.load(std::sync::atomic::Ordering::Relaxed) {
                anyhow::bail!("cancelled");
            }
            let (temb, tmod) = &times[step];
            {
                let mm = mods.slice_mut::<f32>();
                for (li, b) in tr.blocks.iter().enumerate() {
                    for j in 0..6 * D {
                        mm[li * 6 * D + j] = rd(tmod[j] + rd(b.table[j]));
                    }
                }
                let f = fmod.slice_mut::<f32>();
                for j in 0..2 * D {
                    f[j] = rd(temb[j % D] + rd(tr.final_table[j]));
                }
                let xi = xin.slice_mut::<u16>();
                for (d, v) in xi.iter_mut().zip(&x) {
                    *d = f32_to_bf16(*v);
                }
            }
            let t0 = Instant::now();
            gpu.begin();
            let hm = M::f32(&h, D);
            ops.copy(M::f32(txt, D), hm, lt, D);
            ops.gemm(M::bf16(&xin, 64), M::bf16(&tr.img_in, 64), hm.row(lt), n, D, 64);
            ops.bias_act(hm.row(lt), Some(&tr.img_b), hm.row(lt), n, D, Act::None);
            for (li, b) in tr.blocks.iter().enumerate() {
                run_block(ops, b, &h, l, Some((&mods, li * 6 * D)), Some((&cb, &sb)), Batch::default(), &scratch);
            }
            ops.rmsnorm(hm.row(lt), &tr.final_norm, M::bf16(&nimg, D), n, D, EPS, true, Some((Arg(&fmod, 0), Arg(&fmod, D * 4))));
            ops.gemm(M::bf16(&nimg, D), M::bf16(&tr.final_w, D), M::f32(&out, 64), n, 64, D);
            gpu.finish()?;
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let v = out.slice::<f32>();
            let dt = sig[step + 1] - sig[step];
            let vel: Vec<f32> = (0..n * 64).map(|i| rd(v[i] + rd(tr.final_b[i % 64]))).collect();
            for i in 0..n * 64 {
                x[i] = rd(x[i] + dt * vel[i]);
            }
            on_step(step, g.steps, &x, &vel);
        }
        Ok((x, ms))
    }
}

/// Packed [N, 64] → latent image [16, h, w] (channel-major).
pub fn unpack(x: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let (h, w) = (gh * 2, gw * 2);
    let mut o = vec![0f32; 16 * h * w];
    for i in 0..gh {
        for j in 0..gw {
            let t = i * gw + j;
            for c in 0..16 {
                for py in 0..2 {
                    for px in 0..2 {
                        o[c * h * w + (2 * i + py) * w + 2 * j + px] = x[t * 64 + c * 4 + py * 2 + px];
                    }
                }
            }
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigma_schedule_matches_diffusers() {
        // FlowMatchEulerDiscreteScheduler(set_timesteps(sigmas=linspace(1, 1/8, 8), mu=1.15)).sigmas
        let want = [1.0, 0.956723690032959, 0.9045307636260986, 0.8403487801551819, 0.7595109343528748, 0.654566764831543, 0.5128441452980042, 0.31090107560157776, 0.0];
        for (a, b) in sigmas(8, 1.15).iter().zip(want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn pack_and_unpack_are_inverse() {
        let (c, h, w) = (16, 6, 4);
        let packed = crate::noise::packed_latents(7, c, h, w);
        let mut r = crate::noise::Rng::new(7);
        let mut z = vec![0f32; c * h * w];
        for p in z.chunks_mut(2) {
            let (a, b) = r.normal_pair();
            p[0] = a;
            p[1] = b;
        }
        assert_eq!(unpack(&packed, h / 2, w / 2), z);
        let mean = z.iter().sum::<f32>() / z.len() as f32;
        assert!(mean.abs() < 0.3);
    }

    #[test]
    fn rope_tables_put_text_at_the_origin() {
        let (c, s) = rope_tables(3, 2, 2);
        assert!(c[..3 * 64].iter().all(|&v| v == 1.0) && s[..3 * 64].iter().all(|&v| v == 0.0));
        // image token (h=1, w=0): first height pair rotates by 1 rad, width pairs do not
        let t = 3 + 2;
        assert!((s[t * 64 + 16] - 1f32.sin()).abs() < 1e-6);
        assert_eq!(s[t * 64 + 40], 0.0);
    }
}
