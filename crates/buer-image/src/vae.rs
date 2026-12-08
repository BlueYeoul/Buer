//! Qwen-Image / Wan-style VAE decoders for one frame: AutoencoderKLQwenImage (Wan 2.1 layout,
//! 16 latent channels) and AutoencoderKLQwenImage21 (Wan 2.2 layout: 64 latent channels,
//! residual up-blocks with a channel-to-space "DupUp" shortcut, RGBA output).
//!
//! For the first (only) frame every causal 3D convolution sees two zero frames before it, so
//! it is exactly a 2D convolution with the kernel's last temporal tap, and the temporal
//! upsamplers are skipped (diffusers' "Rep" first chunk). The decoder is therefore a 2D
//! network: convolutions run as implicit GEMMs on the matrix units over zero-padded
//! pixel-major activations.

use crate::ops::{Ops, M};
use crate::rt::{bytes_of, f32_to_bf16, Arg, Buf};
use crate::st::SafeTensors;
use anyhow::{Context, Result};
use std::path::Path;

pub const LATENTS_MEAN: [f32; 16] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921];
pub const LATENTS_STD: [f32; 16] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916];

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvArgs {
    p: u32,
    wp: u32,
    h: u32,
    w: u32,
    cin: u32,
    cout: u32,
    guard: u32,
    taps: u32,
    has_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VNormArgs {
    p: u32,
    wp: u32,
    h: u32,
    w: u32,
    c: u32,
    guard: u32,
    silu: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UpArgs {
    h: u32,
    w: u32,
    c: u32,
    gin: u32,
    gout: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RepadArgs {
    h: u32,
    w: u32,
    c: u32,
    guard: u32,
    to_padded: u32,
    ldc: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SoftArgs {
    r: u32,
    n: u32,
    ld: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DupArgs {
    h: u32,
    w: u32,
    cin: u32,
    cout: u32,
    gin: u32,
    gout: u32,
    ft: u32,
    rep: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TrArgs {
    r: u32,
    c: u32,
    ldx: u32,
    ldy: u32,
}

/// A padded activation: (h+2)×(w+2) pixels of c channels plus guard rows on both sides.
pub struct Act {
    pub buf: Buf,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Act {
    pub fn guard(&self) -> usize {
        self.w + 3
    }
    pub fn pixels(&self) -> usize {
        (self.h + 2) * (self.w + 2)
    }
}

fn new_act(ops: &Ops, h: usize, w: usize, c: usize, esize: usize) -> Act {
    let rows = (h + 2) * (w + 2) + 2 * (w + 3);
    Act { buf: ops.gpu.buffer(rows * c * esize), h, w, c }
}

struct Conv {
    w: Buf, // [taps][cout][cin] bf16
    b: Buf,
    taps: usize,
    cin: usize,
    cout: usize,
}

impl Conv {
    fn load(ops: &Ops, st: &SafeTensors, p: &str) -> Result<Conv> {
        Self::load_pad(ops, st, p, 0)
    }

    /// With the input channels zero-padded to `cin_pad` (when larger), for narrow inputs.
    fn load_pad(ops: &Ops, st: &SafeTensors, p: &str, cin_pad: usize) -> Result<Conv> {
        let i = st.info(&format!("{p}.weight"))?.clone();
        let w = st.f32(&format!("{p}.weight"))?;
        let (cout, cin) = (i.shape[0], i.shape[1]);
        // [cout, cin, (t,) kh, kw]: take the last temporal tap of a 3D kernel.
        let (kt, kh, kw) = match i.shape.len() {
            5 => (i.shape[2], i.shape[3], i.shape[4]),
            4 => (1, i.shape[2], i.shape[3]),
            _ => anyhow::bail!("{p}: kernel shape {:?}", i.shape),
        };
        let taps = kh * kw;
        let cp = cin.max(cin_pad);
        let mut out = vec![0u16; taps * cout * cp];
        for co in 0..cout {
            for ci in 0..cin {
                for t in 0..taps {
                    let src = (((co * cin + ci) * kt + (kt - 1)) * kh * kw) + t;
                    out[(t * cout + co) * cp + ci] = f32_to_bf16(w[src]);
                }
            }
        }
        Ok(Conv { w: ops.gpu.upload(&out), b: ops.gpu.upload(&st.f32(&format!("{p}.bias"))?), taps, cin: cp, cout })
    }
}

struct Res {
    n1: Buf,
    c1: Conv,
    n2: Buf,
    c2: Conv,
    short: Option<Conv>,
}

impl Res {
    fn load(ops: &Ops, st: &SafeTensors, p: &str) -> Result<Res> {
        Ok(Res {
            n1: ops.gpu.upload(&st.f32(&format!("{p}.norm1.gamma"))?),
            c1: Conv::load(ops, st, &format!("{p}.conv1"))?,
            n2: ops.gpu.upload(&st.f32(&format!("{p}.norm2.gamma"))?),
            c2: Conv::load(ops, st, &format!("{p}.conv2"))?,
            short: if st.has(&format!("{p}.conv_shortcut.weight")) { Some(Conv::load(ops, st, &format!("{p}.conv_shortcut"))?) } else { None },
        })
    }
}

struct AttnBlock {
    norm: Buf,
    qkv: Conv,
    proj: Conv,
}

struct Up {
    res: Vec<Res>,
    ups: Option<Conv>,
    /// Residual up-block shortcut: (temporal factor, output channels).
    dup: Option<(usize, usize)>,
}

pub struct Decoder {
    post_quant: Conv,
    conv_in: Conv,
    mid: [Res; 2],
    attn: AttnBlock,
    up: Vec<Up>,
    norm_out: Buf,
    conv_out: Conv,
    /// Latent channels and their normalization.
    pub z: usize,
    mean: Vec<f32>,
    std: Vec<f32>,
    /// Wan 2.1 pipelines divide by (1 / std) rather than multiply by std (bf16 rounding differs).
    legacy: bool,
}

impl Decoder {
    pub fn load(ops: &Ops, dir: &Path) -> Result<Decoder> {
        let st = SafeTensors::open_dir(dir).context("open the VAE")?;
        let cfg: serde_json::Value = std::fs::read(dir.join("config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let floats = |k: &str| cfg[k].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect::<Vec<_>>());
        let residual = cfg["is_residual"].as_bool().unwrap_or(false);
        let nblocks = cfg["dim_mult"].as_array().map(|a| a.len()).unwrap_or(4);
        // The decoder upsamples in time where the encoder downsampled, in reverse order.
        let mut tup: Vec<bool> = cfg["temperal_downsample"].as_array().map(|a| a.iter().map(|v| v.as_bool().unwrap_or(false)).collect()).unwrap_or_default();
        tup.reverse();
        let mut up = vec![];
        for i in 0..nblocks {
            let res = (0..3).map(|j| Res::load(ops, &st, &format!("decoder.up_blocks.{i}.resnets.{j}"))).collect::<Result<Vec<_>>>()?;
            let us = if residual { format!("decoder.up_blocks.{i}.upsampler.resample.1") } else { format!("decoder.up_blocks.{i}.upsamplers.0.resample.1") };
            let ups = if st.has(&format!("{us}.weight")) { Some(Conv::load(ops, &st, &us)?) } else { None };
            let dup = match (&ups, residual) {
                (Some(u), true) => Some((if tup.get(i).copied().unwrap_or(false) { 2 } else { 1 }, u.cout)),
                _ => None,
            };
            up.push(Up { res, ups, dup });
        }
        let (mean, std, legacy) = match (floats("latents_mean"), floats("latents_std")) {
            (Some(m), Some(s)) if residual => (m, s, false),
            _ => (LATENTS_MEAN.to_vec(), LATENTS_STD.to_vec(), true),
        };
        let conv_in = Conv::load(ops, &st, "decoder.conv_in")?;
        Ok(Decoder {
            post_quant: Conv::load(ops, &st, "post_quant_conv")?,
            z: conv_in.cin,
            conv_in,
            mid: [Res::load(ops, &st, "decoder.mid_block.resnets.0")?, Res::load(ops, &st, "decoder.mid_block.resnets.1")?],
            attn: AttnBlock {
                norm: ops.gpu.upload(&st.f32("decoder.mid_block.attentions.0.norm.gamma")?),
                qkv: Conv::load(ops, &st, "decoder.mid_block.attentions.0.to_qkv")?,
                proj: Conv::load(ops, &st, "decoder.mid_block.attentions.0.proj")?,
            },
            up,
            norm_out: ops.gpu.upload(&st.f32("decoder.norm_out.gamma")?),
            conv_out: Conv::load(ops, &st, "decoder.conv_out")?,
            mean,
            std,
            legacy,
        })
    }

    /// Spatial upsampling factor from latent to pixels.
    pub fn scale(&self) -> usize {
        1 << self.up.iter().filter(|u| u.ups.is_some()).count()
    }

    /// Output channels (3: RGB, 4: RGBA).
    pub fn out_channels(&self) -> usize {
        self.conv_out.cout
    }

    fn dupup(&self, ops: &Ops, x: &Act, ft: usize, cout: usize) -> Act {
        let y = new_act(ops, x.h * 2, x.w * 2, cout, 2);
        let rep = cout * ft * 4 / x.c;
        let a = DupArgs { h: x.h as u32, w: x.w as u32, cin: x.c as u32, cout: cout as u32, gin: x.guard() as u32, gout: y.guard() as u32, ft: ft as u32, rep: rep as u32 };
        let p = ops.gpu.pipe("dupup").unwrap();
        ops.gpu.dispatch(p, &[Arg(&x.buf, 0), Arg(&y.buf, 0)], bytes_of(&a), 2, [cout as u32, (2 * x.w) as u32, (2 * x.h) as u32], [64, 4, 1], 0);
        y
    }

    fn conv(ops: &Ops, x: &Act, c: &Conv, res: Option<&Act>, f32_out: bool) -> Act {
        let y = new_act(ops, x.h, x.w, c.cout, if f32_out { 4 } else { 2 });
        let a = ConvArgs { p: x.pixels() as u32, wp: (x.w + 2) as u32, h: x.h as u32, w: x.w as u32, cin: c.cin as u32, cout: c.cout as u32, guard: x.guard() as u32, taps: c.taps as u32, has_res: res.is_some() as u32 };
        let p = ops.gpu.pipe(if f32_out { "conv_f32" } else { "conv_bf16" }).unwrap();
        let r = res.map(|r| Arg(&r.buf, 0)).unwrap_or(Arg(&x.buf, 0));
        ops.gpu.dispatch(p, &[Arg(&x.buf, 0), Arg(&c.w, 0), Arg(&y.buf, 0), Arg(&c.b, 0), r], bytes_of(&a), 5, [(c.cout as u32).div_ceil(128), (x.pixels() as u32).div_ceil(64), 1], [128, 1, 1], 0);
        y
    }

    fn norm(ops: &Ops, x: &Act, gamma: &Buf, silu: bool) -> Act {
        let y = new_act(ops, x.h, x.w, x.c, 2);
        let a = VNormArgs { p: x.pixels() as u32, wp: (x.w + 2) as u32, h: x.h as u32, w: x.w as u32, c: x.c as u32, guard: x.guard() as u32, silu: silu as u32 };
        let p = ops.gpu.pipe("vnorm").unwrap();
        let tg = (x.c.div_ceil(32) * 32).min(256) as u32;
        ops.gpu.dispatch(p, &[Arg(&x.buf, 0), Arg(gamma, 0), Arg(&y.buf, 0)], bytes_of(&a), 3, [x.pixels() as u32, 1, 1], [tg, 1, 1], 0);
        y
    }

    fn res(ops: &Ops, x: &Act, r: &Res) -> Act {
        let h = r.short.as_ref().map(|s| Self::conv(ops, x, s, None, false));
        let t = Self::norm(ops, x, &r.n1, true);
        let t = Self::conv(ops, &t, &r.c1, None, false);
        let t = Self::norm(ops, &t, &r.n2, true);
        Self::conv(ops, &t, &r.c2, Some(h.as_ref().unwrap_or(x)), false)
    }

    fn upsample(ops: &Ops, x: &Act) -> Act {
        let y = new_act(ops, x.h * 2, x.w * 2, x.c, 2);
        let a = UpArgs { h: x.h as u32, w: x.w as u32, c: x.c as u32, gin: x.guard() as u32, gout: y.guard() as u32 };
        let p = ops.gpu.pipe("upsample2x").unwrap();
        let (wo, ho) = ((y.w + 2) as u32, (y.h + 2) as u32);
        ops.gpu.dispatch(p, &[Arg(&x.buf, 0), Arg(&y.buf, 0)], bytes_of(&a), 2, [(x.c as u32).div_ceil(4).div_ceil(32), wo.div_ceil(4), ho], [32, 4, 1], 0);
        y
    }

    fn repad(ops: &Ops, pad: &Act, compact: &Buf, c: usize, ldc: usize, to_padded: bool) {
        let a = RepadArgs { h: pad.h as u32, w: pad.w as u32, c: c as u32, guard: pad.guard() as u32, to_padded: to_padded as u32, ldc: ldc as u32 };
        let p = ops.gpu.pipe("repad").unwrap();
        ops.gpu.dispatch(p, &[Arg(&pad.buf, 0), Arg(compact, 0)], bytes_of(&a), 2, [(c as u32).div_ceil(128), (pad.h * pad.w) as u32, 1], [128, 1, 1], 0);
    }

    /// Single-head self-attention over all pixels (dim 384): S = QKᵀ in query chunks, softmax, PV.
    fn attention(ops: &Ops, x: Act, attn: &AttnBlock) -> Act {
        let g = &ops.gpu;
        let c = x.c;
        let n = x.h * x.w;
        let t = Self::norm(ops, &x, &attn.norm, false);
        let qkv = Self::conv(ops, &t, &attn.qkv, None, false);
        let cq = g.buffer(n * 3 * c * 2);
        Self::repad(ops, &qkv, &cq, 3 * c, 3 * c, false);
        // Vᵀ [c, n] so that O = P · V is a GEMM against weights in [N, K] layout.
        let vt = g.buffer(c * n * 2);
        let a = TrArgs { r: n as u32, c: c as u32, ldx: (3 * c) as u32, ldy: n as u32 };
        g.dispatch(g.pipe("transpose_bf16").unwrap(), &[Arg(&cq, 2 * c * 2), Arg(&vt, 0)], bytes_of(&a), 2, [(c as u32).div_ceil(32), (n as u32).div_ceil(32), 1], [32, 8, 1], 0);
        let chunk = n.min(4096);
        let s = g.buffer(chunk * n * 4);
        let pm = g.buffer(chunk * n * 2);
        let o = g.buffer(n * c * 2);
        let qm = M::bf16(&cq, 3 * c);
        let mut r0 = 0;
        while r0 < n {
            let rc = chunk.min(n - r0);
            ops.gemm(qm.row(r0), qm.col(c), M::f32(&s, n), rc, n, c);
            let sa = SoftArgs { r: rc as u32, n: n as u32, ld: n as u32, scale: 1.0 / (c as f32).sqrt() };
            g.dispatch(g.pipe("softmax_rows").unwrap(), &[Arg(&s, 0), Arg(&pm, 0)], bytes_of(&sa), 2, [rc as u32, 1, 1], [256, 1, 1], 0);
            ops.gemm(M::bf16(&pm, n), M::bf16(&vt, n), M::bf16(&o, c).row(r0), rc, c, n);
            r0 += rc;
        }
        let op = new_act(ops, x.h, x.w, c, 2);
        Self::repad(ops, &op, &o, c, c, true);
        Self::conv(ops, &op, &attn.proj, Some(&x), false)
    }

    /// Decode a normalized latent [z, h, w] (as the transformer produces it) to [-1, 1],
    /// channel-major [out_channels, scale·h, scale·w].
    pub fn decode(&self, ops: &Ops, z: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let g = &ops.gpu;
        for p in ["conv_bf16", "conv_f32", "vnorm", "upsample2x", "repad", "softmax_rows", "transpose_bf16", "dupup"] {
            g.pipe(p)?;
        }
        let zc = self.z;
        let x = new_act(ops, h, w, zc, 2);
        {
            use crate::rt::bf16_to_f32 as f;
            let r = |v: f32| f(f32_to_bf16(v));
            let d = x.buf.slice_mut::<u16>();
            d.fill(0);
            let gd = x.guard();
            for y in 0..h {
                for xx in 0..w {
                    let row = gd + (y + 1) * (w + 2) + xx + 1;
                    for c in 0..zc {
                        let v = r(z[c * h * w + y * w + xx]);
                        // bf16 like the pipelines: Wan 2.1 divides by 1/std, 2.1 multiplies by std
                        let v = if self.legacy { r(v / r(1.0 / self.std[c])) } else { r(v * r(self.std[c])) };
                        d[row * zc + c] = f32_to_bf16(v + r(self.mean[c]));
                    }
                }
            }
        }
        g.begin();
        let x = Self::conv(ops, &x, &self.post_quant, None, false);
        let x = Self::conv(ops, &x, &self.conv_in, None, false);
        let x = Self::res(ops, &x, &self.mid[0]);
        let x = Self::attention(ops, x, &self.attn);
        let mut x = Self::res(ops, &x, &self.mid[1]);
        let dumping = std::env::var_os("BUER_IMAGE_DUMP").is_some();
        if dumping {
            g.finish()?;
            crate::krea2::dump("vae_mid", &interior(&x));
            g.begin();
        }
        for (ui, u) in self.up.iter().enumerate() {
            let short = u.dup.map(|(ft, cout)| self.dupup(ops, &x, ft, cout));
            for r in &u.res {
                x = Self::res(ops, &x, r);
            }
            if let Some(c) = &u.ups {
                let t = Self::upsample(ops, &x);
                x = Self::conv(ops, &t, c, short.as_ref(), false);
            }
            if dumping {
                g.finish()?;
                crate::krea2::dump(&format!("vae_up{ui}"), &interior(&x));
                g.begin();
            }
        }
        let t = Self::norm(ops, &x, &self.norm_out, true);
        let out = Self::conv(ops, &t, &self.conv_out, None, true);
        g.finish()?;
        let (oh, ow, oc) = (out.h, out.w, out.c);
        let src = out.buf.slice::<f32>();
        let gd = out.guard();
        let mut img = vec![0f32; oc * oh * ow];
        for y in 0..oh {
            for xx in 0..ow {
                let r = gd + (y + 1) * (ow + 2) + xx + 1;
                for c in 0..oc {
                    img[c * oh * ow + y * ow + xx] = crate::rt::bf16_to_f32(f32_to_bf16(src[r * oc + c])).clamp(-1.0, 1.0);
                }
            }
        }
        Ok(img)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PickArgs {
    h: u32,
    w: u32,
    cin: u32,
    cout: u32,
    gy: u32,
    gx: u32,
    go: u32,
    ft: u32,
    stride: u32,
}

struct Down {
    res: Vec<Res>,
    /// The stride-2 conv (`downsampler.resample.1`), when the block downsamples.
    conv: Option<Conv>,
    /// AvgDown3D temporal factor (1 or 2).
    ft: usize,
}

/// AutoencoderKLQwenImage21's encoder for one RGBA frame → normalized 64-channel latent.
///
/// Same single-frame reduction as the decoder: causal convs are 2D convs with the last temporal
/// tap, and the temporal downsamplers' `time_conv` never runs on the first chunk. A residual
/// down-block is two residual blocks, the stride-2 conv (computed at full resolution and sampled
/// at odd pixels, which is what "ZeroPad right/bottom + 3x3 stride 2" reads), plus an
/// AvgDown3D shortcut of the block's input.
pub struct Encoder {
    conv_in: Conv,
    down: Vec<Down>,
    mid: [Res; 2],
    attn: AttnBlock,
    norm_out: Buf,
    conv_out: Conv,
    quant: Conv,
    pub z: usize,
    mean: Vec<f32>,
    std: Vec<f32>,
}

/// Input channels are padded to this for the first conv (the GEMM's K).
const ENC_CIN: usize = 32;

impl Encoder {
    pub fn load(ops: &Ops, dir: &Path) -> Result<Encoder> {
        let st = SafeTensors::open_dir(dir).context("open the VAE")?;
        let cfg: serde_json::Value = std::fs::read(dir.join("config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        let floats = |k: &str| cfg[k].as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect::<Vec<_>>()).with_context(|| format!("VAE config: {k}"));
        if !cfg["is_residual"].as_bool().unwrap_or(false) {
            anyhow::bail!("image conditioning needs the residual (Qwen-Image 2.1) VAE");
        }
        let nblocks = cfg["dim_mult"].as_array().map(|a| a.len()).unwrap_or(5);
        let tdown: Vec<bool> = cfg["temperal_downsample"].as_array().map(|a| a.iter().map(|v| v.as_bool().unwrap_or(false)).collect()).unwrap_or_default();
        let mut down = vec![];
        for i in 0..nblocks {
            let p = format!("encoder.down_blocks.{i}");
            let res = (0..2).map(|j| Res::load(ops, &st, &format!("{p}.resnets.{j}"))).collect::<Result<Vec<_>>>()?;
            let cp = format!("{p}.downsampler.resample.1");
            let conv = if st.has(&format!("{cp}.weight")) { Some(Conv::load(ops, &st, &cp)?) } else { None };
            let ft = if conv.is_some() && tdown.get(i).copied().unwrap_or(false) { 2 } else { 1 };
            down.push(Down { res, conv, ft });
        }
        let quant = Conv::load(ops, &st, "quant_conv")?;
        Ok(Encoder {
            conv_in: Conv::load_pad(ops, &st, "encoder.conv_in", ENC_CIN)?,
            down,
            mid: [Res::load(ops, &st, "encoder.mid_block.resnets.0")?, Res::load(ops, &st, "encoder.mid_block.resnets.1")?],
            attn: AttnBlock {
                norm: ops.gpu.upload(&st.f32("encoder.mid_block.attentions.0.norm.gamma")?),
                qkv: Conv::load(ops, &st, "encoder.mid_block.attentions.0.to_qkv")?,
                proj: Conv::load(ops, &st, "encoder.mid_block.attentions.0.proj")?,
            },
            norm_out: ops.gpu.upload(&st.f32("encoder.norm_out.gamma")?),
            conv_out: Conv::load(ops, &st, "encoder.conv_out")?,
            z: quant.cout / 2,
            quant,
            mean: floats("latents_mean")?,
            std: floats("latents_std")?,
        })
    }

    /// Spatial downsampling factor.
    pub fn scale(&self) -> usize {
        1 << self.down.iter().filter(|d| d.conv.is_some()).count()
    }

    fn pick(ops: &Ops, y: &Act, x: &Act, ft: usize, stride: usize) -> Act {
        let (h, w) = (y.h / stride, y.w / stride);
        let o = new_act(ops, h, w, y.c, 2);
        let a = PickArgs { h: h as u32, w: w as u32, cin: x.c as u32, cout: y.c as u32, gy: y.guard() as u32, gx: x.guard() as u32, go: o.guard() as u32, ft: ft as u32, stride: stride as u32 };
        let p = ops.gpu.pipe("down_pick").unwrap();
        ops.gpu.dispatch(p, &[Arg(&y.buf, 0), Arg(&x.buf, 0), Arg(&o.buf, 0)], bytes_of(&a), 3, [(y.c as u32).div_ceil(64), ((w + 2) as u32).div_ceil(4), (h + 2) as u32], [64, 4, 1], 0);
        o
    }

    /// RGBA in [-1, 1], channel-major [4, h, w] (h, w multiples of the scale) → the normalized
    /// latent's mean as packed tokens [(h/s)·(w/s), z], raster order, bf16-rounded.
    pub fn encode(&self, ops: &Ops, img: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let g = &ops.gpu;
        for p in ["conv_bf16", "conv_f32", "vnorm", "repad", "softmax_rows", "transpose_bf16", "down_pick"] {
            g.pipe(p)?;
        }
        let s = self.scale();
        if h % s != 0 || w % s != 0 {
            anyhow::bail!("{w}x{h} is not a multiple of {s}");
        }
        let c = img.len() / (h * w);
        let x = new_act(ops, h, w, ENC_CIN, 2);
        {
            let d = x.buf.slice_mut::<u16>();
            d.fill(0);
            let gd = x.guard();
            for y in 0..h {
                for xx in 0..w {
                    let row = gd + (y + 1) * (w + 2) + xx + 1;
                    for k in 0..c.min(4) {
                        d[row * ENC_CIN + k] = f32_to_bf16(img[k * h * w + y * w + xx]);
                    }
                }
            }
        }
        g.begin();
        let mut x = Decoder::conv(ops, &x, &self.conv_in, None, false);
        for d in &self.down {
            let input = x;
            let t = Decoder::res(ops, &input, &d.res[0]);
            let t = Decoder::res(ops, &t, &d.res[1]);
            x = match &d.conv {
                Some(cv) => {
                    let full = Decoder::conv(ops, &t, cv, None, false);
                    Self::pick(ops, &full, &input, d.ft, 2)
                }
                None => Self::pick(ops, &t, &input, 1, 1),
            };
        }
        let x = Decoder::res(ops, &x, &self.mid[0]);
        let x = Decoder::attention(ops, x, &self.attn);
        let x = Decoder::res(ops, &x, &self.mid[1]);
        let t = Decoder::norm(ops, &x, &self.norm_out, true);
        let t = Decoder::conv(ops, &t, &self.conv_out, None, false);
        let out = Decoder::conv(ops, &t, &self.quant, None, false);
        g.finish()?;
        let (oh, ow, oc) = (out.h, out.w, out.c);
        let src = out.buf.slice::<u16>();
        let gd = out.guard();
        let r = |v: f32| crate::rt::bf16_to_f32(f32_to_bf16(v));
        let mut z = vec![0f32; oh * ow * self.z];
        for y in 0..oh {
            for xx in 0..ow {
                let row = gd + (y + 1) * (ow + 2) + xx + 1;
                for k in 0..self.z {
                    let v = crate::rt::bf16_to_f32(src[row * oc + k]);
                    // (z - mean) / std in bf16, as the pipeline does
                    z[(y * ow + xx) * self.z + k] = r(r(v - r(self.mean[k])) / r(self.std[k]));
                }
            }
        }
        Ok(z)
    }
}

/// A bf16 padded activation's interior as channel-major f32 [c, h, w] (debugging).
fn interior(x: &Act) -> Vec<f32> {
    let src = x.buf.slice::<u16>();
    let (h, w, c, gd) = (x.h, x.w, x.c, x.guard());
    let mut o = vec![0f32; c * h * w];
    for y in 0..h {
        for xx in 0..w {
            let r = gd + (y + 1) * (w + 2) + xx + 1;
            for k in 0..c {
                o[k * h * w + y * w + xx] = crate::rt::bf16_to_f32(src[r * c + k]);
            }
        }
    }
    o
}

/// [-1, 1] channel-major RGB → 8-bit interleaved, as diffusers' postprocess does.
pub fn to_rgb8(img: &[f32], h: usize, w: usize) -> Vec<u8> {
    to_u8(img, h, w, 3)
}

/// [-1, 1] channel-major → 8-bit interleaved with `c` channels.
pub fn to_u8(img: &[f32], h: usize, w: usize, c: usize) -> Vec<u8> {
    let mut o = vec![0u8; h * w * c];
    for i in 0..h * w {
        for k in 0..c {
            o[i * c + k] = ((img[k * h * w + i] / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    o
}

/// Write a decoded image: RGBA when it has a non-opaque alpha channel, otherwise RGB.
pub fn save(path: &Path, img: &[f32], h: usize, w: usize, c: usize) -> Result<()> {
    let px = to_u8(img, h, w, c.min(4));
    if c >= 4 && px.chunks(4).any(|p| p[3] != 255) {
        return write_png_c(path, &px, w, h, 4);
    }
    let rgb: Vec<u8> = if c == 3 { px } else { px.chunks(c).flat_map(|p| [p[0], p[1], p[2]]).collect() };
    write_png_c(path, &rgb, w, h, 3)
}

/// Minimal PNG (8-bit RGB).
pub fn write_png(path: &Path, rgb: &[u8], w: usize, h: usize) -> Result<()> {
    write_png_c(path, rgb, w, h, 3)
}

/// Minimal PNG, 8-bit RGB (`c` = 3) or RGBA (`c` = 4).
pub fn write_png_c(path: &Path, px: &[u8], w: usize, h: usize, c: usize) -> Result<()> {
    use std::io::Write;
    let mut raw = Vec::with_capacity((w * c + 1) * h);
    for y in 0..h {
        raw.push(0);
        raw.extend_from_slice(&px[y * w * c..(y + 1) * w * c]);
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
    z.write_all(&raw)?;
    let data = z.finish()?;
    let mut f = Vec::new();
    f.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let chunk = |f: &mut Vec<u8>, ty: &[u8], d: &[u8]| {
        f.extend_from_slice(&(d.len() as u32).to_be_bytes());
        let mut c = crc32fast::Hasher::new();
        c.update(ty);
        c.update(d);
        f.extend_from_slice(ty);
        f.extend_from_slice(d);
        f.extend_from_slice(&c.finalize().to_be_bytes());
    };
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, if c == 4 { 6 } else { 2 }, 0, 0, 0]);
    chunk(&mut f, b"IHDR", &ihdr);
    chunk(&mut f, b"IDAT", &data);
    chunk(&mut f, b"IEND", &[]);
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).ok();
    }
    std::fs::write(path, f)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn png_is_well_formed() {
        let dir = std::env::temp_dir().join(format!("buer-image-png-{}", std::process::id()));
        let p = dir.join("t.png");
        let img: Vec<f32> = (0..3 * 4 * 5).map(|i| (i as f32 / 30.0) - 1.0).collect();
        super::write_png(&p, &super::to_rgb8(&img, 4, 5), 5, 4).unwrap();
        let b = std::fs::read(&p).unwrap();
        assert_eq!(&b[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&b[12..16], b"IHDR");
        assert_eq!(u32::from_be_bytes([b[16], b[17], b[18], b[19]]), 5);
        let _ = std::fs::remove_dir_all(dir);
    }
}
