//! Qwen3-VL's vision tower (the image half of Qwen-Image 2.1's text encoder): 16×16 patches →
//! 27 ViT blocks → 2×2 merged tokens of the language model's width, plus the DeepStack features
//! taken after blocks 8, 16 and 24, which the language model adds to its first three layers.
//!
//! The stream is kept bf16-exact (an f32 buffer rounded after every residual add) to follow the
//! bf16 reference. Heads are 72 wide; the attention kernel works on 128-wide heads, so the qkv
//! projection is laid out with each head zero-padded to 128 (zero q/k dims add nothing to the
//! scores, zero v dims give zero outputs) and the output projection reads the padded layout.

use crate::krea2::{stack_bf16, vec_f32};
use crate::ops::{Act, Batch, Ops, M};
use crate::rt::{bf16_to_f32, f32_to_bf16, Buf};
use crate::st::SafeTensors;
use anyhow::{Context, Result};
use std::path::Path;

const D: usize = 1152;
const HEADS: usize = 16;
const HD: usize = 72;
const HP: usize = 128; // padded head width
const FF: usize = 4304;
const DEPTH: usize = 27;
const PATCH: usize = 16;
const MERGE: usize = 2;
const KP: usize = 3 * 2 * PATCH * PATCH; // patch vector: (C, T, ph, pw)
const SIDE: usize = 48; // learned position grid
const OUT: usize = 4096;
const DEEP_AT: [usize; 3] = [8, 16, 24];
const EPS: f32 = 1e-6;
const THETA: f64 = 10000.0;
const PREFIX: &str = "model.visual";

struct Block {
    n1w: Buf,
    n1b: Buf,
    n2w: Buf,
    n2b: Buf,
    qkv: Buf,
    qkv_b: Buf,
    proj: Buf,
    proj_b: Buf,
    fc1: Buf,
    fc1_b: Buf,
    fc2: Buf,
    fc2_b: Buf,
}

struct Merger {
    nw: Buf,
    nb: Buf,
    /// LayerNorm over the 4 merged tokens together (DeepStack) or each token (final).
    post: bool,
    fc1: Buf,
    fc1_b: Buf,
    fc2: Buf,
    fc2_b: Buf,
}

pub struct Vision {
    patch: Buf,
    patch_b: Buf,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    deep: Vec<Merger>,
    merger: Merger,
}

/// Merged tokens and DeepStack features for one image, bf16 [n, 4096] each.
pub struct Features {
    pub embeds: Buf,
    pub deep: Vec<Buf>,
    pub n: usize,
    /// Merged grid (rows, cols).
    pub grid: (usize, usize),
}

impl Vision {
    pub fn load(ops: &Ops, root: &Path) -> Result<Vision> {
        let st = SafeTensors::open_dir(&root.join("text_encoder")).context("open the text encoder")?;
        let p = |s: &str| format!("{PREFIX}.{s}");
        let g = &ops.gpu;
        // Conv3d [1152, 3, 2, 16, 16] is a GEMM over the flattened (C, T, ph, pw) patch.
        let patch = stack_bf16(ops, &st, &[p("patch_embed.proj.weight")])?;
        let mut blocks = vec![];
        for i in 0..DEPTH {
            let b = |s: &str| p(&format!("blocks.{i}.{s}"));
            // qkv with every head padded 72 → 128
            let w = st.f32(&b("attn.qkv.weight"))?;
            let bias = st.f32(&b("attn.qkv.bias"))?;
            let mut qw = vec![0u16; 3 * HEADS * HP * D];
            let mut qb = vec![0f32; 3 * HEADS * HP];
            for s in 0..3 {
                for h in 0..HEADS {
                    for d in 0..HD {
                        let (src, dst) = (s * D + h * HD + d, s * HEADS * HP + h * HP + d);
                        for k in 0..D {
                            qw[dst * D + k] = f32_to_bf16(w[src * D + k]);
                        }
                        qb[dst] = bias[src];
                    }
                }
            }
            let w = st.f32(&b("attn.proj.weight"))?;
            let mut pw = vec![0u16; D * HEADS * HP];
            for o in 0..D {
                for h in 0..HEADS {
                    for d in 0..HD {
                        pw[o * HEADS * HP + h * HP + d] = f32_to_bf16(w[o * D + h * HD + d]);
                    }
                }
            }
            blocks.push(Block {
                n1w: vec_f32(ops, &st, &b("norm1.weight"))?,
                n1b: vec_f32(ops, &st, &b("norm1.bias"))?,
                n2w: vec_f32(ops, &st, &b("norm2.weight"))?,
                n2b: vec_f32(ops, &st, &b("norm2.bias"))?,
                qkv: g.upload(&qw),
                qkv_b: g.upload(&qb),
                proj: g.upload(&pw),
                proj_b: vec_f32(ops, &st, &b("attn.proj.bias"))?,
                fc1: stack_bf16(ops, &st, &[b("mlp.linear_fc1.weight")])?,
                fc1_b: vec_f32(ops, &st, &b("mlp.linear_fc1.bias"))?,
                fc2: stack_bf16(ops, &st, &[b("mlp.linear_fc2.weight")])?,
                fc2_b: vec_f32(ops, &st, &b("mlp.linear_fc2.bias"))?,
            });
        }
        let merger = |m: &str, post: bool| -> Result<Merger> {
            Ok(Merger {
                nw: vec_f32(ops, &st, &p(&format!("{m}.norm.weight")))?,
                nb: vec_f32(ops, &st, &p(&format!("{m}.norm.bias")))?,
                post,
                fc1: stack_bf16(ops, &st, &[p(&format!("{m}.linear_fc1.weight"))])?,
                fc1_b: vec_f32(ops, &st, &p(&format!("{m}.linear_fc1.bias")))?,
                fc2: stack_bf16(ops, &st, &[p(&format!("{m}.linear_fc2.weight"))])?,
                fc2_b: vec_f32(ops, &st, &p(&format!("{m}.linear_fc2.bias")))?,
            })
        };
        Ok(Vision {
            patch,
            patch_b: vec_f32(ops, &st, &p("patch_embed.proj.bias"))?,
            pos: st.f32(&p("pos_embed.weight"))?,
            blocks,
            deep: (0..DEEP_AT.len()).map(|k| merger(&format!("deepstack_merger_list.{k}"), true)).collect::<Result<_>>()?,
            merger: merger("merger", false)?,
        })
    }

    /// RGB8 [h, w, 3] (h, w multiples of 32) → merged tokens and DeepStack features.
    pub fn encode(&self, ops: &Ops, rgb: &[u8], h: usize, w: usize) -> Result<Features> {
        let unit = PATCH * MERGE;
        if h % unit != 0 || w % unit != 0 || rgb.len() != h * w * 3 {
            anyhow::bail!("vision input must be RGB with sides a multiple of {unit}, got {w}x{h}");
        }
        let g = &ops.gpu;
        let (gh, gw) = (h / PATCH, w / PATCH);
        let n = gh * gw;
        let order = patch_order(gh, gw);
        let px = g.upload(&patchify(rgb, h, w, &order));
        let pos = g.upload(&pos_embeds(&self.pos, &order, gh, gw));
        let (cs, sn) = rope_tables(&order);
        let (cb, sb) = (g.upload(&cs), g.upload(&sn));

        let x = g.buffer(n * D * 4);
        let xb = g.buffer(n * D * 2);
        let nrm = g.buffer(n * D * 2);
        let f = g.buffer(n * 3 * HEADS * HP * 4);
        let qkv = g.buffer(n * 3 * HEADS * HP * 2);
        let att = g.buffer(n * HEADS * HP * 2);
        let y = g.buffer(n * FF.max(D) * 2);
        let yf = g.buffer(n * FF * 4);
        let hid = g.buffer(n * FF * 2);
        let (xm, xbm) = (M::f32(&x, D), M::bf16(&xb, D));
        // stream ← bf16(stream)
        let round = |ops: &Ops| {
            ops.copy(xm, xbm, n, D);
            ops.copy(xbm, xm, n, D);
        };
        // y (bf16) = bf16(x · Wᵀ + b), via an f32 GEMM so the bias lands before the one rounding
        let lin = |ops: &Ops, x: M, w: &Buf, b: &Buf, out: M, m: usize, nn: usize, k: usize| {
            ops.gemm(x, M::bf16(w, k), M::f32(&yf, nn), m, nn, k);
            ops.bias_act(M::f32(&yf, nn), Some(b), out, m, nn, Act::None);
        };
        let mut deep = vec![];
        g.begin();
        // patch embedding + interpolated learned positions
        lin(ops, M::bf16(&px, KP), &self.patch, &self.patch_b, xbm, n, D, KP);
        ops.copy(xbm, xm, n, D);
        ops.residual(xm, M::bf16(&pos, D), None, n, D);
        round(ops);
        let qc = 3 * HEADS * HP;
        for (i, b) in self.blocks.iter().enumerate() {
            ops.layernorm_affine(xm, &b.n1w, &b.n1b, M::bf16(&nrm, D), n, D, EPS);
            ops.gemm(M::bf16(&nrm, D), M::bf16(&b.qkv, D), M::f32(&f, qc), n, qc, D);
            ops.bias_act(M::f32(&f, qc), Some(&b.qkv_b), M::bf16(&qkv, qc), n, qc, Act::None);
            // q and k heads sit side by side: 32 heads of stride 128
            ops.rope_half(M::bf16(&qkv, qc), &cb, &sb, n, 2 * HEADS, HP, HD / 2);
            let q = M::bf16(&qkv, qc);
            ops.attn(q, q.col(HEADS * HP), q.col(2 * HEADS * HP), M::bf16(&att, HEADS * HP), None, n, n, HEADS, HEADS, Batch { scale: 1.0 / (HD as f32).sqrt(), ..Default::default() });
            lin(ops, M::bf16(&att, HEADS * HP), &b.proj, &b.proj_b, M::bf16(&y, D), n, D, HEADS * HP);
            ops.residual(xm, M::bf16(&y, D), None, n, D);
            round(ops);
            ops.layernorm_affine(xm, &b.n2w, &b.n2b, M::bf16(&nrm, D), n, D, EPS);
            lin(ops, M::bf16(&nrm, D), &b.fc1, &b.fc1_b, M::bf16(&y, FF), n, FF, D);
            ops.copy(M::bf16(&y, FF), M::f32(&yf, FF), n, FF);
            ops.bias_act(M::f32(&yf, FF), None, M::bf16(&hid, FF), n, FF, Act::GeluTanh);
            lin(ops, M::bf16(&hid, FF), &b.fc2, &b.fc2_b, M::bf16(&y, D), n, D, FF);
            ops.residual(xm, M::bf16(&y, D), None, n, D);
            round(ops);
            if let Some(k) = DEEP_AT.iter().position(|&l| l == i) {
                deep.push(self.merge(ops, &self.deep[k], &x, n, &yf));
            }
        }
        let embeds = self.merge(ops, &self.merger, &x, n, &yf);
        g.finish()?;
        Ok(Features { embeds, deep, n: n / 4, grid: (gh / MERGE, gw / MERGE) })
    }

    /// Patch merger over the f32 stream x [n, 1152] → bf16 [n/4, 4096].
    fn merge(&self, ops: &Ops, m: &Merger, x: &Buf, n: usize, scratch: &Buf) -> Buf {
        let g = &ops.gpu;
        let (r, k) = (n / 4, 4 * D);
        let nrm = g.buffer(n * D * 2);
        if m.post {
            ops.layernorm_affine(M::f32(x, k), &m.nw, &m.nb, M::bf16(&nrm, k), r, k, EPS);
        } else {
            ops.layernorm_affine(M::f32(x, D), &m.nw, &m.nb, M::bf16(&nrm, D), n, D, EPS);
        }
        let t = g.buffer(r * k * 2);
        ops.gemm(M::bf16(&nrm, k), M::bf16(&m.fc1, k), M::f32(scratch, k), r, k, k);
        ops.bias_act(M::f32(scratch, k), Some(&m.fc1_b), M::bf16(&t, k), r, k, Act::None);
        ops.copy(M::bf16(&t, k), M::f32(scratch, k), r, k);
        ops.bias_act(M::f32(scratch, k), None, M::bf16(&t, k), r, k, Act::Gelu);
        let out = g.buffer(r * OUT * 2);
        ops.gemm(M::bf16(&t, k), M::bf16(&m.fc2, k), M::f32(scratch, OUT), r, OUT, k);
        ops.bias_act(M::f32(scratch, OUT), Some(&m.fc2_b), M::bf16(&out, OUT), r, OUT, Act::None);
        out
    }
}

/// Patch (row, col) for each token, in merge-block order: 2×2 blocks in raster order, each
/// block's patches in raster order.
pub fn patch_order(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let mut o = Vec::with_capacity(gh * gw);
    for by in 0..gh / MERGE {
        for bx in 0..gw / MERGE {
            for iy in 0..MERGE {
                for ix in 0..MERGE {
                    o.push((by * MERGE + iy, bx * MERGE + ix));
                }
            }
        }
    }
    o
}

/// Pixels → bf16 patch vectors [n, 1536] in (C, T, ph, pw) order, normalized to [-1, 1]; the
/// one frame is repeated for the two temporal taps.
pub fn patchify(rgb: &[u8], h: usize, w: usize, order: &[(usize, usize)]) -> Vec<u16> {
    let _ = h;
    let mut o = vec![0u16; order.len() * KP];
    for (t, &(r, c)) in order.iter().enumerate() {
        for ch in 0..3 {
            for tt in 0..2 {
                for py in 0..PATCH {
                    for pxx in 0..PATCH {
                        let v = rgb[((r * PATCH + py) * w + c * PATCH + pxx) * 3 + ch] as f32;
                        let v = (v * (1.0 / 255.0) - 0.5) / 0.5;
                        o[t * KP + ch * 512 + tt * 256 + py * PATCH + pxx] = f32_to_bf16(v);
                    }
                }
            }
        }
    }
    o
}

/// The 48×48 learned position table resampled bilinearly (align_corners) to the patch grid,
/// bf16 [n, 1152].
fn pos_embeds(table: &[f32], order: &[(usize, usize)], gh: usize, gw: usize) -> Vec<u16> {
    let taps = |i: usize, size: usize| {
        let src = i as f32 * (SIDE - 1) as f32 / (size.max(2) - 1) as f32;
        let f = src.floor();
        let d = src - f;
        let a = (f as usize).min(SIDE - 1);
        let b = (f as usize + 1).min(SIDE - 1);
        [(a, 1.0 - d), (b, d)]
    };
    let mut o = vec![0u16; order.len() * D];
    for (t, &(r, c)) in order.iter().enumerate() {
        let (hs, ws) = (taps(r, gh), taps(c, gw));
        let mut acc = vec![0f32; D];
        for &(hi, hw) in &hs {
            for &(wi, ww) in &ws {
                let wt = hw * ww;
                let row = &table[(hi * SIDE + wi) * D..(hi * SIDE + wi + 1) * D];
                for (a, v) in acc.iter_mut().zip(row) {
                    *a += v * wt;
                }
            }
        }
        for (d, a) in o[t * D..(t + 1) * D].iter_mut().zip(&acc) {
            *d = f32_to_bf16(*a);
        }
    }
    o
}

/// 2D RoPE angle tables [n, 36]: the first 18 frequencies on the row, the next 18 on the column.
fn rope_tables(order: &[(usize, usize)]) -> (Vec<f32>, Vec<f32>) {
    let half = HD / 2; // 36
    let nf = half / 2; // 18
    let inv: Vec<f32> = (0..nf).map(|j| (1.0 / THETA.powf((2 * j) as f64 / half as f64)) as f32).collect();
    let mut cs = vec![0f32; order.len() * half];
    let mut sn = vec![0f32; order.len() * half];
    for (t, &(r, c)) in order.iter().enumerate() {
        for j in 0..half {
            let a = if j < nf { r as f32 * inv[j] } else { c as f32 * inv[j - nf] };
            cs[t * half + j] = a.cos();
            sn[t * half + j] = a.sin();
        }
    }
    (cs, sn)
}

/// bf16 buffer rows → f32 (debugging).
pub fn rows_f32(b: &Buf, n: usize) -> Vec<f32> {
    b.slice::<u16>()[..n].iter().map(|&v| bf16_to_f32(v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_are_in_merge_block_order() {
        let o = patch_order(4, 4);
        assert_eq!(&o[..6], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)]);
        assert_eq!(o[8], (2, 0));
    }

    #[test]
    fn position_taps_hit_the_table_corners() {
        // align_corners: the first and last patch read the table's first and last rows exactly
        let table: Vec<f32> = (0..SIDE * SIDE * D).map(|i| (i / D) as f32).collect();
        let order = vec![(0, 0), (3, 3)];
        let p = pos_embeds(&table, &order, 4, 4);
        assert_eq!(bf16_to_f32(p[0]), 0.0);
        assert_eq!(bf16_to_f32(p[D]), bf16_to_f32(f32_to_bf16((SIDE * SIDE - 1) as f32)), "the output is bf16");
    }
}
