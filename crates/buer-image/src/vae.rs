//! Qwen-Image / Wan-style VAE decoder (AutoencoderKLQwenImage) for one frame.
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
        let mut out = vec![0u16; taps * cout * cin];
        for co in 0..cout {
            for ci in 0..cin {
                for t in 0..taps {
                    let src = (((co * cin + ci) * kt + (kt - 1)) * kh * kw) + t;
                    out[(t * cout + co) * cin + ci] = f32_to_bf16(w[src]);
                }
            }
        }
        Ok(Conv { w: ops.gpu.upload(&out), b: ops.gpu.upload(&st.f32(&format!("{p}.bias"))?), taps, cin, cout })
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

pub struct Decoder {
    post_quant: Conv,
    conv_in: Conv,
    mid: [Res; 2],
    attn: AttnBlock,
    up: Vec<(Vec<Res>, Option<Conv>)>,
    norm_out: Buf,
    conv_out: Conv,
}

impl Decoder {
    pub fn load(ops: &Ops, dir: &Path) -> Result<Decoder> {
        let st = SafeTensors::open_dir(dir).context("open the VAE")?;
        let mut up = vec![];
        for i in 0..4 {
            let res = (0..3).map(|j| Res::load(ops, &st, &format!("decoder.up_blocks.{i}.resnets.{j}"))).collect::<Result<Vec<_>>>()?;
            let us = format!("decoder.up_blocks.{i}.upsamplers.0.resample.1");
            let ups = if st.has(&format!("{us}.weight")) { Some(Conv::load(ops, &st, &us)?) } else { None };
            up.push((res, ups));
        }
        Ok(Decoder {
            post_quant: Conv::load(ops, &st, "post_quant_conv")?,
            conv_in: Conv::load(ops, &st, "decoder.conv_in")?,
            mid: [Res::load(ops, &st, "decoder.mid_block.resnets.0")?, Res::load(ops, &st, "decoder.mid_block.resnets.1")?],
            attn: AttnBlock {
                norm: ops.gpu.upload(&st.f32("decoder.mid_block.attentions.0.norm.gamma")?),
                qkv: Conv::load(ops, &st, "decoder.mid_block.attentions.0.to_qkv")?,
                proj: Conv::load(ops, &st, "decoder.mid_block.attentions.0.proj")?,
            },
            up,
            norm_out: ops.gpu.upload(&st.f32("decoder.norm_out.gamma")?),
            conv_out: Conv::load(ops, &st, "decoder.conv_out")?,
        })
    }

    fn conv(&self, ops: &Ops, x: &Act, c: &Conv, res: Option<&Act>, f32_out: bool) -> Act {
        let y = new_act(ops, x.h, x.w, c.cout, if f32_out { 4 } else { 2 });
        let a = ConvArgs { p: x.pixels() as u32, wp: (x.w + 2) as u32, h: x.h as u32, w: x.w as u32, cin: c.cin as u32, cout: c.cout as u32, guard: x.guard() as u32, taps: c.taps as u32, has_res: res.is_some() as u32 };
        let p = ops.gpu.pipe(if f32_out { "conv_f32" } else { "conv_bf16" }).unwrap();
        let r = res.map(|r| Arg(&r.buf, 0)).unwrap_or(Arg(&x.buf, 0));
        ops.gpu.dispatch(p, &[Arg(&x.buf, 0), Arg(&c.w, 0), Arg(&y.buf, 0), Arg(&c.b, 0), r], bytes_of(&a), 5, [(c.cout as u32).div_ceil(128), (x.pixels() as u32).div_ceil(64), 1], [128, 1, 1], 0);
        y
    }

    fn norm(&self, ops: &Ops, x: &Act, gamma: &Buf, silu: bool) -> Act {
        let y = new_act(ops, x.h, x.w, x.c, 2);
        let a = VNormArgs { p: x.pixels() as u32, wp: (x.w + 2) as u32, h: x.h as u32, w: x.w as u32, c: x.c as u32, guard: x.guard() as u32, silu: silu as u32 };
        let p = ops.gpu.pipe("vnorm").unwrap();
        let tg = (x.c.div_ceil(32) * 32).min(256) as u32;
        ops.gpu.dispatch(p, &[Arg(&x.buf, 0), Arg(gamma, 0), Arg(&y.buf, 0)], bytes_of(&a), 3, [x.pixels() as u32, 1, 1], [tg, 1, 1], 0);
        y
    }

    fn res(&self, ops: &Ops, x: Act, r: &Res) -> Act {
        let h = r.short.as_ref().map(|s| self.conv(ops, &x, s, None, false));
        let t = self.norm(ops, &x, &r.n1, true);
        let t = self.conv(ops, &t, &r.c1, None, false);
        let t = self.norm(ops, &t, &r.n2, true);
        self.conv(ops, &t, &r.c2, Some(h.as_ref().unwrap_or(&x)), false)
    }

    fn upsample(&self, ops: &Ops, x: &Act) -> Act {
        let y = new_act(ops, x.h * 2, x.w * 2, x.c, 2);
        let a = UpArgs { h: x.h as u32, w: x.w as u32, c: x.c as u32, gin: x.guard() as u32, gout: y.guard() as u32 };
        let p = ops.gpu.pipe("upsample2x").unwrap();
        let (wo, ho) = ((y.w + 2) as u32, (y.h + 2) as u32);
        ops.gpu.dispatch(p, &[Arg(&x.buf, 0), Arg(&y.buf, 0)], bytes_of(&a), 2, [(x.c as u32).div_ceil(4).div_ceil(32), wo.div_ceil(4), ho], [32, 4, 1], 0);
        y
    }

    fn repad(&self, ops: &Ops, pad: &Act, compact: &Buf, c: usize, ldc: usize, to_padded: bool) {
        let a = RepadArgs { h: pad.h as u32, w: pad.w as u32, c: c as u32, guard: pad.guard() as u32, to_padded: to_padded as u32, ldc: ldc as u32 };
        let p = ops.gpu.pipe("repad").unwrap();
        ops.gpu.dispatch(p, &[Arg(&pad.buf, 0), Arg(compact, 0)], bytes_of(&a), 2, [(c as u32).div_ceil(128), (pad.h * pad.w) as u32, 1], [128, 1, 1], 0);
    }

    /// Single-head self-attention over all pixels (dim 384): S = QKᵀ in query chunks, softmax, PV.
    fn attention(&self, ops: &Ops, x: Act) -> Act {
        let g = &ops.gpu;
        let c = x.c;
        let n = x.h * x.w;
        let t = self.norm(ops, &x, &self.attn.norm, false);
        let qkv = self.conv(ops, &t, &self.attn.qkv, None, false);
        let cq = g.buffer(n * 3 * c * 2);
        self.repad(ops, &qkv, &cq, 3 * c, 3 * c, false);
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
        self.repad(ops, &op, &o, c, c, true);
        self.conv(ops, &op, &self.attn.proj, Some(&x), false)
    }

    /// Decode a latent [16, h, w] (normalized, as the transformer produces it) to RGB in
    /// [-1, 1], channel-major [3, 8h, 8w].
    pub fn decode(&self, ops: &Ops, z: &[f32], h: usize, w: usize) -> Result<Vec<f32>> {
        let g = &ops.gpu;
        for p in ["conv_bf16", "conv_f32", "vnorm", "upsample2x", "repad", "softmax_rows", "transpose_bf16"] {
            g.pipe(p)?;
        }
        let x = new_act(ops, h, w, 16, 2);
        {
            let d = x.buf.slice_mut::<u16>();
            d.fill(0);
            let gd = x.guard();
            for y in 0..h {
                for xx in 0..w {
                    let r = gd + (y + 1) * (w + 2) + xx + 1;
                    for c in 0..16 {
                        // latents / (1 / std) + mean, in bf16 like the pipeline
                        let v = crate::rt::bf16_to_f32(f32_to_bf16(z[c * h * w + y * w + xx]));
                        let s = crate::rt::bf16_to_f32(f32_to_bf16(1.0 / LATENTS_STD[c]));
                        let v = crate::rt::bf16_to_f32(f32_to_bf16(v / s));
                        d[r * 16 + c] = f32_to_bf16(v + crate::rt::bf16_to_f32(f32_to_bf16(LATENTS_MEAN[c])));
                    }
                }
            }
        }
        g.begin();
        let x = self.conv(ops, &x, &self.post_quant, None, false);
        let x = self.conv(ops, &x, &self.conv_in, None, false);
        let x = self.res(ops, x, &self.mid[0]);
        let x = self.attention(ops, x);
        let mut x = self.res(ops, x, &self.mid[1]);
        for (res, ups) in &self.up {
            for r in res {
                x = self.res(ops, x, r);
            }
            if let Some(u) = ups {
                let t = self.upsample(ops, &x);
                x = self.conv(ops, &t, u, None, false);
            }
        }
        let t = self.norm(ops, &x, &self.norm_out, true);
        let out = self.conv(ops, &t, &self.conv_out, None, true);
        g.finish()?;
        let (oh, ow) = (out.h, out.w);
        let src = out.buf.slice::<f32>();
        let gd = out.guard();
        let mut img = vec![0f32; 3 * oh * ow];
        for y in 0..oh {
            for xx in 0..ow {
                let r = gd + (y + 1) * (ow + 2) + xx + 1;
                for c in 0..3 {
                    img[c * oh * ow + y * ow + xx] = crate::rt::bf16_to_f32(f32_to_bf16(src[r * 3 + c])).clamp(-1.0, 1.0);
                }
            }
        }
        Ok(img)
    }
}

/// [-1, 1] channel-major RGB → 8-bit interleaved, as diffusers' postprocess does.
pub fn to_rgb8(img: &[f32], h: usize, w: usize) -> Vec<u8> {
    let mut o = vec![0u8; h * w * 3];
    for i in 0..h * w {
        for c in 0..3 {
            o[i * 3 + c] = ((img[c * h * w + i] / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    o
}

/// Minimal PNG (8-bit RGB).
pub fn write_png(path: &Path, rgb: &[u8], w: usize, h: usize) -> Result<()> {
    use std::io::Write;
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for y in 0..h {
        raw.push(0);
        raw.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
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
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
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
