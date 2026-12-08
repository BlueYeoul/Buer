//! Typed launchers for the Metal kernels. Matrices are row-major with an explicit row stride
//! (`ld`, in elements); a [`M`] names a buffer, a byte offset and that stride.

use crate::rt::{bytes_of, Arg, Buf, Gpu};
use anyhow::Result;

/// A row-major matrix view into a buffer: element offset and row stride, in elements.
#[derive(Clone, Copy)]
pub struct M<'a> {
    pub buf: &'a Buf,
    pub off: usize, // elements
    pub ld: usize,
    pub esize: usize,
}

impl<'a> M<'a> {
    pub fn bf16(buf: &'a Buf, ld: usize) -> Self {
        M { buf, off: 0, ld, esize: 2 }
    }
    pub fn f32(buf: &'a Buf, ld: usize) -> Self {
        M { buf, off: 0, ld, esize: 4 }
    }
    pub fn i8(buf: &'a Buf, ld: usize) -> Self {
        M { buf, off: 0, ld, esize: 1 }
    }
    /// Columns `c..` of this view (same rows, same stride).
    pub fn col(self, c: usize) -> Self {
        M { off: self.off + c, ..self }
    }
    /// Rows `r..`.
    pub fn row(self, r: usize) -> Self {
        M { off: self.off + r * self.ld, ..self }
    }
    fn arg(&self) -> Arg<'a> {
        Arg(self.buf, self.off * self.esize)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmArgs {
    m: u32,
    n: u32,
    k: u32,
    ldx: u32,
    ldw: u32,
    ldy: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantArgs {
    k: u32,
    ldx: u32,
    ldq: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnArgs {
    lq: u32,
    lk: u32,
    h: u32,
    hkv: u32,
    ldq: u32,
    ldk: u32,
    ldv: u32,
    ldo: u32,
    ldg: u32,
    scale: f32,
    gate: u32,
    causal: u32,
    bq: u32,
    bk: u32,
    bo: u32,
    qoff: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormArgs {
    d: u32,
    ldx: u32,
    ldy: u32,
    eps: f32,
    wplus: u32,
    modulate: u32,
    layer: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QKArgs {
    l: u32,
    ld: u32,
    nq: u32,
    nk: u32,
    eps: f32,
    wplus: u32,
    rope: u32,
    interleaved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RowArgs {
    l: u32,
    d: u32,
    ldx: u32,
    ldy: u32,
    ldz: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ResArgs {
    l: u32,
    d: u32,
    ldx: u32,
    ldy: u32,
    gate_on: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BiasArgs {
    l: u32,
    d: u32,
    ldx: u32,
    ldy: u32,
    act: u32,
    has_bias: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopeHalfArgs {
    l: u32,
    ld: u32,
    heads: u32,
    stride: u32,
    half: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CopyArgs {
    l: u32,
    d: u32,
    ldx: u32,
    ldy: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    None = 0,
    GeluTanh = 1,
    Silu = 2,
    /// Exact (erf) GELU.
    Gelu = 3,
}

/// Grouped-query attention batch layout: `batch` independent sequences at fixed strides (elements).
#[derive(Clone, Copy, Default)]
pub struct Batch {
    /// Causal mask (query i sees keys 0..=i).
    pub causal: bool,
    pub n: usize,
    pub q: usize,
    pub kv: usize,
    pub o: usize,
    /// Causal: query row i sits at key position `qoff + i` (sees keys 0..=qoff+i).
    pub qoff: usize,
    /// Softmax scale; 0 means 1/√128.
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FuseArgs {
    d: u32,
    ldx: u32,
    ldy: u32,
    ldo: u32,
    eps: f32,
    res: u32,
    q8: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SQArgs {
    d: u32,
    ldx: u32,
    ldo: u32,
    q8: u32,
}

pub struct Ops {
    pub gpu: Gpu,
}

impl Ops {
    pub fn new() -> Result<Ops> {
        let gpu = Gpu::new()?;
        // Build every pipeline up front so the first step pays nothing.
        for p in [
            "gemm_f32", "gemm_bf16", "attn_32_128_4", "rmsnorm_f32", "rmsnorm_bf16", "qk_norm_rope", "silu_mul", "gated_residual_bf16", "gated_residual_f32", "bias_act_bf16", "bias_act_f32", "copy_f32_bf16", "copy_bf16_f32",
            "copy_bf16_bf16", "copy_f32_f32", "gemm_q8_f32", "gemm_q8_bf16", "quant_rows",
        ] {
            gpu.pipe(p)?;
        }
        Ok(Ops { gpu })
    }

    /// y[m, n] = x[m, k] · w[n, k]ᵀ (weights in nn.Linear layout). y is f32 or bf16 by its esize.
    pub fn gemm(&self, x: M, w: M, y: M, m: usize, n: usize, k: usize) {
        let name = if y.esize == 4 { "gemm_f32" } else { "gemm_bf16" };
        let p = self.gpu.pipe(name).unwrap();
        let a = GemmArgs { m: m as u32, n: n as u32, k: k as u32, ldx: x.ld as u32, ldw: w.ld as u32, ldy: y.ld as u32 };
        self.gpu.dispatch(p, &[x.arg(), w.arg(), y.arg()], bytes_of(&a), 3, [(n as u32).div_ceil(128), (m as u32).div_ceil(64), 1], [128, 1, 1], 0);
    }

    /// y[m, n] = (xq · wqᵀ) · sx[row] · sw[col] on the int8 matrix rate. y f32 or bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_q8(&self, xq: M, sx: Arg, wq: M, sw: Arg, y: M, m: usize, n: usize, k: usize) {
        let p = self.gpu.pipe(if y.esize == 4 { "gemm_q8_f32" } else { "gemm_q8_bf16" }).unwrap();
        let a = GemmArgs { m: m as u32, n: n as u32, k: k as u32, ldx: xq.ld as u32, ldw: wq.ld as u32, ldy: y.ld as u32 };
        self.gpu.dispatch(p, &[xq.arg(), wq.arg(), y.arg(), sx, sw], bytes_of(&a), 5, [(n as u32).div_ceil(128), (m as u32).div_ceil(64), 1], [128, 1, 1], 0);
    }

    /// Each of `rows` rows of x (bf16, k wide) → int8 q with a per-row scale s (f32).
    pub fn quant_rows(&self, x: M, q: M, s: Arg, rows: usize, k: usize) {
        let p = self.gpu.pipe("quant_rows").unwrap();
        let a = QuantArgs { k: k as u32, ldx: x.ld as u32, ldq: q.ld as u32 };
        self.gpu.dispatch(p, &[x.arg(), q.arg(), s], bytes_of(&a), 3, [rows as u32, 1, 1], [256, 1, 1], 0);
    }

    /// Softmax attention, head dim 128. q/o have `h` heads, k/v `hkv`; with `gate`, o *= sigmoid(gate).
    #[allow(clippy::too_many_arguments)]
    pub fn attn(&self, q: M, k: M, v: M, o: M, gate: Option<M>, lq: usize, lk: usize, h: usize, hkv: usize, batch: Batch) {
        let p = self.gpu.pipe("attn_32_128_4").unwrap();
        let g = gate.unwrap_or(q);
        let a = AttnArgs {
            lq: lq as u32,
            lk: lk as u32,
            h: h as u32,
            hkv: hkv as u32,
            ldq: q.ld as u32,
            ldk: k.ld as u32,
            ldv: v.ld as u32,
            ldo: o.ld as u32,
            ldg: g.ld as u32,
            scale: if batch.scale > 0.0 { batch.scale } else { 1.0 / (128f32).sqrt() },
            gate: gate.is_some() as u32,
            causal: batch.causal as u32,
            bq: batch.q as u32,
            bk: batch.kv as u32,
            bo: batch.o as u32,
            qoff: batch.qoff as u32,
        };
        let nb = batch.n.max(1) as u32;
        self.gpu.dispatch(p, &[q.arg(), k.arg(), v.arg(), o.arg(), g.arg()], bytes_of(&a), 5, [(lq as u32).div_ceil(32), h as u32, nb], [128, 1, 1], 0);
    }

    /// y (bf16) = rmsnorm(x) · w, optionally · (1 + scale) + shift. `wplus`: weight is 1 + w.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(&self, x: M, w: &Buf, y: M, rows: usize, d: usize, eps: f32, wplus: bool, modulate: Option<(Arg, Arg)>) {
        let name = if x.esize == 4 { "rmsnorm_f32" } else { "rmsnorm_bf16" };
        let p = self.gpu.pipe(name).unwrap();
        let a = NormArgs { d: d as u32, ldx: x.ld as u32, ldy: y.ld as u32, eps, wplus: wplus as u32, modulate: modulate.is_some() as u32, layer: 0 };
        let (s, sh) = modulate.unwrap_or((Arg(w, 0), Arg(w, 0)));
        let tg = 1024.min(d.div_ceil(32) * 32) as u32;
        self.gpu.dispatch(p, &[x.arg(), Arg(w, 0), y.arg(), s, sh], bytes_of(&a), 5, [rows as u32, 1, 1], [tg, 1, 1], 0);
    }

    /// In place on token-major q|k columns of `qkv`: per-head RMSNorm (`nq` heads with wq, then
    /// `nk` heads with wk), then rotary with per-token cos/sin tables [l, 64] when given.
    #[allow(clippy::too_many_arguments)]
    /// y (bf16) = LayerNorm(x) without affine, optionally * (1 + scale) (f32 vector of d).
    pub fn layernorm(&self, x: M, y: M, rows: usize, d: usize, eps: f32, scale: Option<Arg>) {
        let name = if x.esize == 4 { "rmsnorm_f32" } else { "rmsnorm_bf16" };
        let p = self.gpu.pipe(name).unwrap();
        let a = NormArgs { d: d as u32, ldx: x.ld as u32, ldy: y.ld as u32, eps, wplus: 0, modulate: if scale.is_some() { 2 } else { 0 }, layer: 1 };
        let s = scale.unwrap_or(x.arg());
        let tg = 1024.min(d.div_ceil(32) * 32) as u32;
        self.gpu.dispatch(p, &[x.arg(), x.arg(), y.arg(), s, s], bytes_of(&a), 5, [rows as u32, 1, 1], [tg, 1, 1], 0);
    }
    /// y (bf16) = LayerNorm(x) · w + b (w, b f32 vectors of d).
    pub fn layernorm_affine(&self, x: M, w: &Buf, b: &Buf, y: M, rows: usize, d: usize, eps: f32) {
        let name = if x.esize == 4 { "rmsnorm_f32" } else { "rmsnorm_bf16" };
        let p = self.gpu.pipe(name).unwrap();
        let a = NormArgs { d: d as u32, ldx: x.ld as u32, ldy: y.ld as u32, eps, wplus: 0, modulate: 0, layer: 2 };
        let tg = 1024.min(d.div_ceil(32) * 32) as u32;
        self.gpu.dispatch(p, &[x.arg(), Arg(w, 0), y.arg(), Arg(b, 0), Arg(b, 0)], bytes_of(&a), 5, [rows as u32, 1, 1], [tg, 1, 1], 0);
    }

    /// In place: rotate_half RoPE over the first 2·half dims of `heads` heads spaced `stride`
    /// apart in each of `l` rows of x (bf16), with angle tables [l, half].
    #[allow(clippy::too_many_arguments)]
    pub fn rope_half(&self, x: M, cos: &Buf, sin: &Buf, l: usize, heads: usize, stride: usize, half: usize) {
        let p = self.gpu.pipe("rope_half").unwrap();
        let a = RopeHalfArgs { l: l as u32, ld: x.ld as u32, heads: heads as u32, stride: stride as u32, half: half as u32 };
        self.gpu.dispatch(p, &[x.arg(), Arg(cos, 0), Arg(sin, 0)], bytes_of(&a), 3, [(half as u32).div_ceil(64), heads as u32, l as u32], [64, 1, 1], 0);
    }

    /// Fused: x (f32) [+= gate · y (bf16)], then out = LayerNorm(x) · (1 + scale) as bf16, or
    /// as int8 with per-row scales in `sx` when `out` is an int8 view. Rows of up to 8192.
    #[allow(clippy::too_many_arguments)]
    pub fn res_ln(&self, x: M, res: Option<(M, Arg)>, scale: Arg, out: M, sx: Option<Arg>, rows: usize, d: usize, eps: f32) {
        assert!(d <= 8 * 1024 && x.esize == 4);
        let q8 = out.esize == 1;
        let p = self.gpu.pipe("res_ln").unwrap();
        let (y, g) = res.unwrap_or((M { esize: 2, ..x }, scale));
        let a = FuseArgs { d: d as u32, ldx: x.ld as u32, ldy: y.ld as u32, ldo: out.ld as u32, eps, res: res.is_some() as u32, q8: q8 as u32 };
        let s = sx.unwrap_or(scale);
        self.gpu.dispatch(p, &[x.arg(), y.arg(), g, scale, out.arg(), out.arg(), s], bytes_of(&a), 7, [rows as u32, 1, 1], [1024.min(d.div_ceil(32) * 32) as u32, 1, 1], 0);
    }
    /// Fused: out = silu(g) · u over [g | u] rows, bf16 or int8 (+ per-row scales). Rows of up to 16384.
    pub fn silu_mul_q(&self, gu: M, out: M, sx: Option<Arg>, rows: usize, d: usize) {
        assert!(d <= 16 * 1024);
        let p = self.gpu.pipe("silu_mul_q").unwrap();
        let a = SQArgs { d: d as u32, ldx: gu.ld as u32, ldo: out.ld as u32, q8: (out.esize == 1) as u32 };
        let s = sx.unwrap_or(gu.arg());
        self.gpu.dispatch(p, &[gu.arg(), out.arg(), out.arg(), s], bytes_of(&a), 4, [rows as u32, 1, 1], [1024, 1, 1], 0);
    }
    pub fn qk_norm_rope(&self, qkv: M, wq: &Buf, wk: &Buf, rope: Option<(&Buf, &Buf)>, l: usize, nq: usize, nk: usize, eps: f32, wplus: bool, interleaved: bool) {
        let p = self.gpu.pipe("qk_norm_rope").unwrap();
        let a = QKArgs { l: l as u32, ld: qkv.ld as u32, nq: nq as u32, nk: nk as u32, eps, wplus: wplus as u32, rope: rope.is_some() as u32, interleaved: interleaved as u32 };
        let (c, s) = rope.unwrap_or((wq, wq));
        self.gpu.dispatch(p, &[qkv.arg(), Arg(wq, 0), Arg(wk, 0), Arg(c, 0), Arg(s, 0)], bytes_of(&a), 5, [((nq + nk) as u32).div_ceil(4), l as u32, 1], [128, 1, 1], 0);
    }

    /// y[l, d] = silu(gu[:, :d]) * gu[:, d..2d].
    pub fn silu_mul(&self, gu: M, y: M, l: usize, d: usize) {
        let p = self.gpu.pipe("silu_mul").unwrap();
        let a = RowArgs { l: l as u32, d: d as u32, ldx: gu.ld as u32, ldy: y.ld as u32, ldz: 0 };
        self.gpu.dispatch(p, &[gu.arg(), y.arg()], bytes_of(&a), 2, [(d as u32).div_ceil(4).div_ceil(256), l as u32, 1], [256, 1, 1], 0);
    }

    /// x (f32) += gate · y, gate an f32 vector of d (or 1).
    pub fn residual(&self, x: M, y: M, gate: Option<Arg>, l: usize, d: usize) {
        let name = if y.esize == 4 { "gated_residual_f32" } else { "gated_residual_bf16" };
        let p = self.gpu.pipe(name).unwrap();
        let a = ResArgs { l: l as u32, d: d as u32, ldx: x.ld as u32, ldy: y.ld as u32, gate_on: gate.is_some() as u32 };
        let g = gate.unwrap_or(x.arg());
        self.gpu.dispatch(p, &[x.arg(), y.arg(), g], bytes_of(&a), 3, [(d as u32).div_ceil(4).div_ceil(256), l as u32, 1], [256, 1, 1], 0);
    }

    /// y = act(x + bias); x f32, y f32 or bf16.
    pub fn bias_act(&self, x: M, bias: Option<&Buf>, y: M, l: usize, d: usize, act: Act) {
        let name = if y.esize == 4 { "bias_act_f32" } else { "bias_act_bf16" };
        let p = self.gpu.pipe(name).unwrap();
        let a = BiasArgs { l: l as u32, d: d as u32, ldx: x.ld as u32, ldy: y.ld as u32, act: act as u32, has_bias: bias.is_some() as u32 };
        let b = bias.map(|b| Arg(b, 0)).unwrap_or(x.arg());
        self.gpu.dispatch(p, &[x.arg(), b, y.arg()], bytes_of(&a), 3, [(d as u32).div_ceil(256), l as u32, 1], [256, 1, 1], 0);
    }

    /// Strided copy with type conversion (by the views' element sizes).
    pub fn copy(&self, x: M, y: M, l: usize, d: usize) {
        let name = match (x.esize, y.esize) {
            (4, 2) => "copy_f32_bf16",
            (2, 4) => "copy_bf16_f32",
            (2, 2) => "copy_bf16_bf16",
            _ => "copy_f32_f32",
        };
        let p = self.gpu.pipe(name).unwrap();
        let a = CopyArgs { l: l as u32, d: d as u32, ldx: x.ld as u32, ldy: y.ld as u32 };
        self.gpu.dispatch(p, &[x.arg(), y.arg()], bytes_of(&a), 2, [(d as u32).div_ceil(256), l as u32, 1], [256, 1, 1], 0);
    }
}
