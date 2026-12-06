//! Hand-written compute kernels for Buer's inference engines.
//!
//! The arithmetic lives in `csrc/gemm.c` (NEON GEMM) and `csrc/ops.cpp` (row/channel kernels).
//! This module checks every slice bound before crossing into C and splits work over a
//! thread pool so callers only ever see safe functions.

use rayon::prelude::*;

mod ffi {
    extern "C" {
        pub fn buer_pack_b(k: i32, n: i32, b: *const f32, ldb: i32, trans_b: i32, out: *mut f32);
        pub fn buer_gemm_packed(
            m: i32, n: i32, k: i32, a: *const f32, lda: i32, trans_a: i32, bp: *const f32,
            p0: i32, p1: i32, c: *mut f32, ldc: i32, alpha: f32, beta: f32,
        ) -> i32;
        pub fn buer_depthwise_conv1d(
            l: i32, k: i32, dil: i32, stride: i32, lout: i32, x: *const f32, w: *const f32,
            bias: *const f32, out: *mut f32, c0: i32, c1: i32,
        );
        pub fn buer_layernorm(
            n: i32, x: *const f32, gamma: *const f32, beta: *const f32, eps: f32, out: *mut f32,
            r0: i32, r1: i32,
        );
        pub fn buer_softmax(n: i32, x: *const f32, out: *mut f32, r0: i32, r1: i32);
        pub fn buer_unary(op: i32, n: usize, x: *const f32, out: *mut f32);
    }
}

const NR: usize = 8;

/// Matrix B packed into 8-column panels, ready to be reused across many products.
#[derive(Clone)]
pub struct PackedB {
    pub k: usize,
    pub n: usize,
    data: Vec<f32>,
}

impl PackedB {
    /// Pack `B` (K×N row-major with stride `ldb`, or N×K when `trans_b`).
    pub fn new(k: usize, n: usize, b: &[f32], ldb: usize, trans_b: bool) -> PackedB {
        let need = if n == 0 || k == 0 { 0 } else if trans_b { (n - 1) * ldb + k } else { (k - 1) * ldb + n };
        assert!(b.len() >= need, "pack: B has {} values, needs {}", b.len(), need);
        assert!(if trans_b { ldb >= k } else { ldb >= n } || k == 0 || n == 0, "pack: bad leading dimension");
        let panels = n.div_ceil(NR);
        let mut data = vec![0f32; panels * k * NR];
        if !data.is_empty() {
            // Panels are independent; pack them in parallel for large weights.
            let chunk = k * NR;
            data.par_chunks_mut(chunk).enumerate().for_each(|(p, dst)| {
                let j0 = p * NR;
                let w = (n - j0).min(NR);
                if trans_b {
                    for kk in 0..k {
                        for jj in 0..w {
                            dst[kk * NR + jj] = b[(j0 + jj) * ldb + kk];
                        }
                    }
                } else {
                    for kk in 0..k {
                        dst[kk * NR..kk * NR + w].copy_from_slice(&b[kk * ldb + j0..kk * ldb + j0 + w]);
                    }
                }
            });
        }
        PackedB { k, n, data }
    }

    /// Pack using the C routine (kept for parity tests of the C path).
    pub fn new_c(k: usize, n: usize, b: &[f32], ldb: usize, trans_b: bool) -> PackedB {
        let need = if n == 0 || k == 0 { 0 } else if trans_b { (n - 1) * ldb + k } else { (k - 1) * ldb + n };
        assert!(b.len() >= need);
        let mut data = vec![0f32; n.div_ceil(NR) * k * NR];
        if !data.is_empty() {
            unsafe { ffi::buer_pack_b(k as i32, n as i32, b.as_ptr(), ldb as i32, trans_b as i32, data.as_mut_ptr()) };
        }
        PackedB { k, n, data }
    }
}

#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

/// C[M,N] = alpha·op(A)·B + beta·C with B already packed. A is M×K (lda) or K×M when `trans_a`.
pub fn gemm_packed(m: usize, a: &[f32], lda: usize, trans_a: bool, b: &PackedB, c: &mut [f32], ldc: usize, alpha: f32, beta: f32) {
    let (n, k) = (b.n, b.k);
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        for i in 0..m {
            for v in &mut c[i * ldc..i * ldc + n] {
                *v *= beta;
            }
        }
        return;
    }
    let a_need = if trans_a { (k - 1) * lda + m } else { (m - 1) * lda + k };
    assert!(a.len() >= a_need, "gemm: A has {} values, needs {}", a.len(), a_need);
    assert!(c.len() >= (m - 1) * ldc + n, "gemm: C too small");
    assert!(ldc >= n && if trans_a { lda >= m } else { lda >= k }, "gemm: bad leading dimension");
    let panels = n.div_ceil(NR);
    let flops = m * n * k;
    let threads = rayon::current_num_threads().max(1);
    let row_chunk = if flops < 1 << 18 { m } else { (m.div_ceil(threads * 2)).next_multiple_of(8).clamp(8, 128) };
    let row_blocks = m.div_ceil(row_chunk);
    let panel_chunk = if flops < 1 << 18 { panels } else { panels.div_ceil((threads * 4).div_ceil(row_blocks)).clamp(4, 64) };
    let panel_blocks = panels.div_ceil(panel_chunk);
    let cp = SendPtr(c.as_mut_ptr());
    let run = |t: usize| {
        let cp = cp;
        let (rb, pb) = (t / panel_blocks, t % panel_blocks);
        let r0 = rb * row_chunk;
        let rows = row_chunk.min(m - r0);
        let p0 = pb * panel_chunk;
        let p1 = (p0 + panel_chunk).min(panels);
        let a_off = if trans_a { r0 } else { r0 * lda };
        // SAFETY: bounds were checked above; each task writes a disjoint rows×panels block of C.
        let rc = unsafe {
            ffi::buer_gemm_packed(rows as i32, n as i32, k as i32, a.as_ptr().add(a_off), lda as i32, trans_a as i32,
                b.data.as_ptr(), p0 as i32, p1 as i32, cp.0.add(r0 * ldc), ldc as i32, alpha, beta)
        };
        assert_eq!(rc, 0, "gemm scratch allocation failed");
    };
    let tasks = row_blocks * panel_blocks;
    if tasks == 1 {
        run(0)
    } else {
        (0..tasks).into_par_iter().for_each(run)
    }
}

/// C = op(A)·op(B) for row-major matrices (alpha 1, beta 0 overwrite).
pub fn sgemm(m: usize, n: usize, k: usize, a: &[f32], lda: usize, trans_a: bool, b: &[f32], ldb: usize, trans_b: bool, c: &mut [f32], ldc: usize) {
    let packed = PackedB::new(k, n, b, ldb, trans_b);
    gemm_packed(m, a, lda, trans_a, &packed, c, ldc, 1.0, 0.0);
}

/// Simple reference GEMM in f64, for tests.
pub fn sgemm_reference(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut s = 0f64;
            for kk in 0..k {
                s += a[i * k + kk] as f64 * b[kk * n + j] as f64;
            }
            c[i * n + j] = s as f32;
        }
    }
    c
}

/// Depthwise 1-D convolution over x (C×L) with weights (C×K), no padding.
pub fn depthwise_conv1d(channels: usize, l: usize, x: &[f32], w: &[f32], k: usize, bias: Option<&[f32]>, dil: usize, stride: usize) -> Vec<f32> {
    assert!(x.len() >= channels * l && w.len() >= channels * k);
    if let Some(b) = bias {
        assert!(b.len() >= channels);
    }
    let span = (k - 1) * dil + 1;
    let lout = if l >= span { (l - span) / stride + 1 } else { 0 };
    let mut out = vec![0f32; channels * lout];
    if lout == 0 {
        return out;
    }
    let bp = bias.map_or(std::ptr::null(), |b| b.as_ptr());
    let bpu = bp as usize;
    let chunk = 16usize;
    out.par_chunks_mut(chunk * lout).enumerate().for_each(|(i, dst)| {
        let c0 = i * chunk;
        let c1 = (c0 + chunk).min(channels);
        // SAFETY: x/w/bias sizes checked; dst holds exactly channels c0..c1, so offset the base back.
        unsafe {
            let base = dst.as_mut_ptr().sub(c0 * lout);
            ffi::buer_depthwise_conv1d(l as i32, k as i32, dil as i32, stride as i32, lout as i32, x.as_ptr(), w.as_ptr(), bpu as *const f32, base, c0 as i32, c1 as i32)
        }
    });
    out
}

fn rows_par(rows: usize, n: usize, out: &mut [f32], f: impl Fn(*mut f32, usize, usize) + Sync) {
    let chunk = (4096 / n.max(1)).max(1);
    out.par_chunks_mut(chunk * n).enumerate().for_each(|(i, dst)| {
        let r0 = i * chunk;
        let r1 = (r0 + chunk).min(rows);
        // the callee indexes from the matrix base; give it the base for this chunk's rows
        f(unsafe { dst.as_mut_ptr().sub(r0 * n) }, r0, r1)
    });
}

/// LayerNorm over the last axis of a (rows × n) matrix.
pub fn layernorm(rows: usize, n: usize, x: &[f32], gamma: Option<&[f32]>, beta: Option<&[f32]>, eps: f32) -> Vec<f32> {
    assert!(x.len() == rows * n);
    assert!(gamma.is_none_or(|g| g.len() >= n) && beta.is_none_or(|b| b.len() >= n));
    let mut out = vec![0f32; rows * n];
    if out.is_empty() {
        return out;
    }
    let g = gamma.map_or(0, |g| g.as_ptr() as usize);
    let b = beta.map_or(0, |b| b.as_ptr() as usize);
    let xp = x.as_ptr() as usize;
    rows_par(rows, n, &mut out, |o, r0, r1| unsafe {
        ffi::buer_layernorm(n as i32, xp as *const f32, g as *const f32, b as *const f32, eps, o, r0 as i32, r1 as i32)
    });
    out
}

/// Softmax over the last axis of a (rows × n) matrix.
pub fn softmax(rows: usize, n: usize, x: &[f32]) -> Vec<f32> {
    assert!(x.len() == rows * n);
    let mut out = vec![0f32; rows * n];
    if out.is_empty() {
        return out;
    }
    let xp = x.as_ptr() as usize;
    rows_par(rows, n, &mut out, |o, r0, r1| unsafe { ffi::buer_softmax(n as i32, xp as *const f32, o, r0 as i32, r1 as i32) });
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Unary { Erf = 0, Exp = 1, Tanh = 2, Sin = 3, Cos = 4, Softplus = 5, Relu = 6, Reciprocal = 7, Neg = 8, Sqrt = 9, Gelu = 10, Sigmoid = 11, Log = 12, Abs = 13 }

/// Apply an element-wise function.
pub fn unary(op: Unary, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    const CH: usize = 1 << 14;
    if x.len() <= CH {
        unsafe { ffi::buer_unary(op as i32, x.len(), x.as_ptr(), out.as_mut_ptr()) };
    } else {
        out.par_chunks_mut(CH).zip(x.par_chunks(CH)).for_each(|(o, i)| unsafe {
            ffi::buer_unary(op as i32, i.len(), i.as_ptr(), o.as_mut_ptr())
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }).collect()
    }

    #[test]
    fn gemm_matches_reference_on_odd_shapes() {
        for &(m, n, k) in &[(1, 1, 1), (3, 5, 7), (8, 8, 8), (17, 33, 65), (130, 257, 300), (1, 1500, 384), (600, 31, 9)] {
            let a = rnd(m * k, 1);
            let b = rnd(k * n, 2);
            let mut c = vec![0f32; m * n];
            sgemm(m, n, k, &a, k, false, &b, n, false, &mut c, n);
            let r = sgemm_reference(m, n, k, &a, &b);
            let err = c.iter().zip(&r).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            assert!(err < 1e-4 * (k as f32).sqrt(), "{m}x{n}x{k} err {err}");
        }
    }

    #[test]
    fn transposed_operands() {
        let (m, n, k) = (19, 23, 29);
        let a = rnd(m * k, 3);
        let b = rnd(k * n, 4);
        let at: Vec<f32> = (0..k * m).map(|i| a[(i % m) * k + i / m]).collect();
        let bt: Vec<f32> = (0..n * k).map(|i| b[(i % k) * n + i / k]).collect();
        let r = sgemm_reference(m, n, k, &a, &b);
        let mut c = vec![0f32; m * n];
        sgemm(m, n, k, &at, m, true, &bt, k, true, &mut c, n);
        assert!(c.iter().zip(&r).all(|(x, y)| (x - y).abs() < 1e-4));
        let p1 = PackedB::new(k, n, &bt, k, true);
        let p2 = PackedB::new_c(k, n, &bt, k, true);
        assert_eq!(p1.data, p2.data);
    }

    #[test]
    fn beta_accumulates() {
        let (m, n, k) = (9, 10, 11);
        let a = rnd(m * k, 5);
        let b = rnd(k * n, 6);
        let mut c = vec![1f32; m * n];
        let p = PackedB::new(k, n, &b, n, false);
        gemm_packed(m, &a, k, false, &p, &mut c, n, 2.0, 1.0);
        let r = sgemm_reference(m, n, k, &a, &b);
        assert!(c.iter().zip(&r).all(|(x, y)| (x - (2.0 * y + 1.0)).abs() < 1e-4));
    }

    #[test]
    fn depthwise_matches_naive() {
        let (ch, l, k, dil) = (37, 50, 5, 2);
        let x = rnd(ch * l, 7);
        let w = rnd(ch * k, 8);
        let b = rnd(ch, 9);
        let out = depthwise_conv1d(ch, l, &x, &w, k, Some(&b), dil, 1);
        let lout = l - (k - 1) * dil;
        for c in 0..ch {
            for t in 0..lout {
                let mut s = b[c];
                for kk in 0..k {
                    s += w[c * k + kk] * x[c * l + t + kk * dil];
                }
                assert!((s - out[c * lout + t]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn norm_softmax_unary() {
        let x = rnd(3 * 7000, 10);
        let ln = layernorm(3, 7000, &x, None, None, 1e-6);
        let mean: f32 = ln[..7000].iter().sum::<f32>() / 7000.0;
        assert!(mean.abs() < 1e-4);
        let sm = softmax(7000, 3, &x);
        assert!((sm[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let e = unary(Unary::Erf, &[0.0, 1.0, -1.0]);
        assert!((e[1] - 0.8427008).abs() < 1e-6 && (e[2] + 0.8427008).abs() < 1e-6);
    }
}
