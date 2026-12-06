//! Operator implementations. Each takes the node and its resolved inputs (None for an
//! omitted optional input) and returns its outputs.

use crate::proto::{Attr, Node};
use crate::tensor::{broadcast_offsets, broadcast_shape, strides, Data, Tensor};
use anyhow::{bail, ensure, Context, Result};
use buer_kernels as k;
use std::sync::Arc;

pub type Inputs<'a> = &'a [Option<Tensor>];

fn req<'a>(ins: Inputs<'a>, i: usize, node: &Node) -> Result<&'a Tensor> {
    ins.get(i).and_then(|x| x.as_ref()).with_context(|| format!("{} ({}): missing input {i}", node.name, node.op))
}

fn opt<'a>(ins: Inputs<'a>, i: usize) -> Option<&'a Tensor> {
    ins.get(i).and_then(|x| x.as_ref())
}

fn axis(a: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let v = if a < 0 { a + r } else { a };
    ensure!(v >= 0 && v < r.max(1), "axis {a} out of range for rank {rank}");
    Ok(v as usize)
}

/// Copy elements selected per dimension (`None` = fill value) into a new buffer.
fn take<T: Copy>(src: &[T], shape: &[usize], idx: &[Vec<Option<usize>>], fill: T) -> Vec<T> {
    let out_shape: Vec<usize> = idx.iter().map(|v| v.len()).collect();
    let n: usize = out_shape.iter().product();
    let mut out = Vec::with_capacity(n);
    if n == 0 {
        return out;
    }
    let rank = shape.len();
    if rank == 0 {
        out.push(src[0]);
        return out;
    }
    let st = strides(shape);
    let last = &idx[rank - 1];
    // contiguous innermost run: copy rows with slices
    let contiguous = last.iter().enumerate().all(|(i, x)| *x == last[0].map(|s| s + i)) && last[0].is_some();
    let outer: usize = out_shape[..rank - 1].iter().product();
    let mut pos = vec![0usize; rank.saturating_sub(1)];
    for _ in 0..outer {
        let mut base = Some(0usize);
        for d in 0..rank - 1 {
            base = match (base, idx[d][pos[d]]) {
                (Some(b), Some(i)) => Some(b + i * st[d]),
                _ => None,
            };
        }
        match base {
            None => out.extend(std::iter::repeat_n(fill, last.len())),
            Some(b) if contiguous => {
                let s = b + last[0].unwrap();
                out.extend_from_slice(&src[s..s + last.len()]);
            }
            Some(b) => out.extend(last.iter().map(|x| x.map_or(fill, |i| src[b + i]))),
        }
        for d in (0..rank - 1).rev() {
            pos[d] += 1;
            if pos[d] < out_shape[d] {
                break;
            }
            pos[d] = 0;
        }
    }
    out
}

fn take_tensor(t: &Tensor, idx: &[Vec<Option<usize>>], fill: f32) -> Result<Tensor> {
    let shape: Vec<usize> = idx.iter().map(|v| v.len()).collect();
    let data = match &*t.data {
        Data::F32(v) => Data::F32(take(v, &t.shape, idx, fill)),
        Data::I64(v) => Data::I64(take(v, &t.shape, idx, fill as i64)),
        Data::Bool(v) => Data::Bool(take(v, &t.shape, idx, fill != 0.0)),
    };
    Tensor::new(shape, data)
}

fn full(n: usize) -> Vec<Option<usize>> {
    (0..n).map(Some).collect()
}

/// Elementwise `f(a, b)` with numpy broadcasting. Dimensions are merged where both
/// operands stay contiguous, so the inner loop runs over a long stride-0/1 run; large
/// outputs are split across threads by rows.
fn binary_map<T: Copy + Sync, U: Copy + Default + Send + Sync>(a: &[T], ash: &[usize], b: &[T], bsh: &[usize], f: impl Fn(T, T) -> U + Sync) -> Result<(Vec<usize>, Vec<U>)> {
    let out = broadcast_shape(&[ash, bsh])?;
    let n: usize = out.iter().product();
    let rank = out.len();
    let bstrides = |sh: &[usize]| -> Vec<usize> {
        let st = strides(sh);
        let mut v = vec![0usize; rank];
        for i in 0..sh.len() {
            v[rank - sh.len() + i] = if sh[i] == 1 { 0 } else { st[i] };
        }
        v
    };
    let (sa, sb) = (bstrides(ash), bstrides(bsh));
    // Merge adjacent dims (outer into inner) while both operands keep a single stride.
    let mut dims: Vec<(usize, usize, usize)> = vec![]; // (extent, stride a, stride b), outermost first
    for i in 0..rank {
        if out[i] == 1 {
            continue;
        }
        dims.push((out[i], sa[i], sb[i]));
    }
    let mut merged: Vec<(usize, usize, usize)> = vec![];
    for d in dims.into_iter().rev() {
        if let Some(inner) = merged.last_mut() {
            if d.1 == inner.1 * inner.0 && d.2 == inner.2 * inner.0 {
                inner.0 *= d.0;
                continue;
            }
        }
        merged.push(d);
    }
    merged.reverse();
    let (inner, ia, ib) = merged.pop().unwrap_or((1, 0, 0));
    let outer: Vec<(usize, usize, usize)> = merged;
    let rows = n / inner.max(1);
    let row = |r: usize, dst: &mut [U]| {
        let (mut oa, mut ob, mut rem) = (0usize, 0usize, r);
        for &(ext, s1, s2) in outer.iter().rev() {
            let i = rem % ext;
            rem /= ext;
            oa += i * s1;
            ob += i * s2;
        }
        match (ia, ib) {
            (1, 1) => {
                for ((d, &x), &y) in dst.iter_mut().zip(&a[oa..oa + inner]).zip(&b[ob..ob + inner]) {
                    *d = f(x, y);
                }
            }
            (1, 0) => {
                let y = b[ob];
                for (d, &x) in dst.iter_mut().zip(&a[oa..oa + inner]) {
                    *d = f(x, y);
                }
            }
            (0, 1) => {
                let x = a[oa];
                for (d, &y) in dst.iter_mut().zip(&b[ob..ob + inner]) {
                    *d = f(x, y);
                }
            }
            _ => {
                for (t, d) in dst.iter_mut().enumerate() {
                    *d = f(a[oa + t * ia], b[ob + t * ib]);
                }
            }
        }
    };
    let mut v = vec![U::default(); n];
    if n < 1 << 16 {
        for (r, dst) in v.chunks_mut(inner.max(1)).enumerate() {
            row(r, dst);
        }
    } else if rows == 1 {
        use rayon::prelude::*;
        let chunk = 1 << 15;
        v.par_chunks_mut(chunk).enumerate().for_each(|(c, dst)| {
            let s0 = c * chunk;
            for (t, d) in dst.iter_mut().enumerate() {
                *d = f(a[(s0 + t) * ia], b[(s0 + t) * ib]);
            }
        });
    } else {
        use rayon::prelude::*;
        let per = (1usize << 15).div_ceil(inner).max(1);
        v.par_chunks_mut(per * inner).enumerate().for_each(|(c, block)| {
            for (i, dst) in block.chunks_mut(inner).enumerate() {
                row(c * per + i, dst);
            }
        });
    }
    Ok((out, v))
}

fn arith(node: &Node, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let op = node.op.as_str();
    match (&*a.data, &*b.data) {
        (Data::F32(x), Data::F32(y)) => {
            // One instantiation per op so the inner loops inline and vectorize.
            let (s, v) = match op {
                "Add" => binary_map(x, &a.shape, y, &b.shape, |x: f32, y: f32| x + y)?,
                "Sub" => binary_map(x, &a.shape, y, &b.shape, |x: f32, y: f32| x - y)?,
                "Mul" => binary_map(x, &a.shape, y, &b.shape, |x: f32, y: f32| x * y)?,
                "Div" => binary_map(x, &a.shape, y, &b.shape, |x: f32, y: f32| x / y)?,
                "Pow" => binary_map(x, &a.shape, y, &b.shape, |x: f32, y: f32| if y == 2.0 { x * x } else if y == 0.5 { x.sqrt() } else { x.powf(y) })?,
                _ => bail!("{op} on float"),
            };
            Tensor::f32(s, v)
        }
        (Data::I64(x), Data::I64(y)) => {
            let f: fn(i64, i64) -> i64 = match op {
                "Add" => |x, y| x.wrapping_add(y),
                "Sub" => |x, y| x.wrapping_sub(y),
                "Mul" => |x, y| x.wrapping_mul(y),
                "Div" => |x, y| if y == 0 { 0 } else { x.div_euclid(y) - if x % y != 0 && (x < 0) != (y < 0) && x.div_euclid(y) * y != x { 0 } else { 0 } },
                "Pow" => |x, y| x.pow(y.max(0) as u32),
                _ => bail!("{op} on int64"),
            };
            // ONNX integer Div truncates toward zero
            if op == "Div" {
                let (s, v) = binary_map(x, &a.shape, y, &b.shape, |x: i64, y: i64| if y == 0 { 0 } else { x / y })?;
                return Tensor::i64(s, v);
            }
            let (s, v) = binary_map(x, &a.shape, y, &b.shape, f)?;
            Tensor::i64(s, v)
        }
        (l, r) => bail!("{op}: mismatched types {} and {}", l.kind(), r.kind()),
    }
}

fn unary_f32(op: &str, x: &Tensor) -> Result<Tensor> {
    let u = match op {
        "Erf" => k::Unary::Erf,
        "Exp" => k::Unary::Exp,
        "Tanh" => k::Unary::Tanh,
        "Sin" => k::Unary::Sin,
        "Cos" => k::Unary::Cos,
        "Softplus" => k::Unary::Softplus,
        "Relu" => k::Unary::Relu,
        "Reciprocal" => k::Unary::Reciprocal,
        "Neg" => k::Unary::Neg,
        "Sqrt" => k::Unary::Sqrt,
        "Sigmoid" => k::Unary::Sigmoid,
        "Log" => k::Unary::Log,
        "Abs" => k::Unary::Abs,
        "Gelu" => k::Unary::Gelu,
        _ => bail!("unknown unary {op}"),
    };
    if let Data::I64(v) = &*x.data {
        return match op {
            "Neg" => Tensor::i64(x.shape.clone(), v.iter().map(|a| -a).collect()),
            "Abs" => Tensor::i64(x.shape.clone(), v.iter().map(|a| a.abs()).collect()),
            "Relu" => Tensor::i64(x.shape.clone(), v.iter().map(|a| (*a).max(0)).collect()),
            _ => bail!("{op} on int64"),
        };
    }
    Tensor::f32(x.shape.clone(), k::unary(u, x.as_f32()?))
}

/// Batched matrix product with numpy broadcasting. `packed` is a pre-packed constant B.
pub fn matmul(a: &Tensor, b: &Tensor, packed: Option<&k::PackedB>) -> Result<Tensor> {
    let (av, bv) = (a.as_f32()?, b.as_f32()?);
    let mut ash = a.shape.clone();
    let mut bsh = b.shape.clone();
    let a1 = ash.len() == 1;
    let b1 = bsh.len() == 1;
    if a1 {
        ash.insert(0, 1);
    }
    if b1 {
        bsh.push(1);
    }
    ensure!(ash.len() >= 2 && bsh.len() >= 2, "matmul rank");
    let (m, kk) = (ash[ash.len() - 2], ash[ash.len() - 1]);
    let (k2, n) = (bsh[bsh.len() - 2], bsh[bsh.len() - 1]);
    ensure!(kk == k2, "matmul inner dims {:?} x {:?}", a.shape, b.shape);
    let abatch = &ash[..ash.len() - 2];
    let bbatch = &bsh[..bsh.len() - 2];
    let batch = broadcast_shape(&[abatch, bbatch])?;
    let nb: usize = batch.iter().product();
    let mut out_shape = batch.clone();
    if !a1 {
        out_shape.push(m);
    }
    if !b1 {
        out_shape.push(n);
    }
    let mut out = vec![0f32; nb * m * n];
    if bbatch.iter().product::<usize>() == 1 && abatch.len() >= bbatch.len() && batch == abatch {
        // B shared: fold every A batch into the rows of one GEMM
        let owned;
        let p = match packed {
            Some(p) => p,
            None => {
                owned = k::PackedB::new(kk, n, bv, n, false);
                &owned
            }
        };
        k::gemm_packed(nb * m, av, kk, false, p, &mut out, n, 1.0, 0.0);
    } else {
        let oa = broadcast_offsets(&batch, abatch);
        let ob = broadcast_offsets(&batch, bbatch);
        let mut cache: Option<(usize, k::PackedB)> = None;
        for i in 0..nb {
            let bo = ob[i];
            if cache.as_ref().is_none_or(|c| c.0 != bo) {
                cache = Some((bo, k::PackedB::new(kk, n, &bv[bo * kk * n..(bo + 1) * kk * n], n, false)));
            }
            let p = &cache.as_ref().unwrap().1;
            k::gemm_packed(m, &av[oa[i] * m * kk..], kk, false, p, &mut out[i * m * n..(i + 1) * m * n], n, 1.0, 0.0);
        }
    }
    Tensor::f32(out_shape, out)
}

fn conv(node: &Node, x: &Tensor, w: &Tensor, b: Option<&Tensor>, packed: Option<&k::PackedB>) -> Result<Tensor> {
    ensure!(x.rank() == 3 && w.rank() == 3, "only 1-D Conv is supported (got {:?})", x.shape);
    let (n, c, l) = (x.shape[0], x.shape[1], x.shape[2]);
    let (o, cg, ks) = (w.shape[0], w.shape[1], w.shape[2]);
    let group = node.int("group", 1) as usize;
    let dil = node.ints("dilations").map_or(1, |d| d[0] as usize);
    let stride = node.ints("strides").map_or(1, |d| d[0] as usize);
    let pads = node.ints("pads").map(|p| (p[0] as usize, p[1] as usize)).unwrap_or((0, 0));
    ensure!(node.string("auto_pad").is_none_or(|p| p == "NOTSET"), "auto_pad unsupported");
    ensure!(c == cg * group && o % group == 0, "conv channel mismatch");
    let xv = x.as_f32()?;
    let wv = w.as_f32()?;
    let bv = b.map(|b| b.as_f32()).transpose()?;
    let lp = l + pads.0 + pads.1;
    let span = (ks - 1) * dil + 1;
    ensure!(lp >= span, "conv input shorter than kernel");
    let lout = (lp - span) / stride + 1;
    let mut out = vec![0f32; n * o * lout];
    for bi in 0..n {
        let xb = &xv[bi * c * l..(bi + 1) * c * l];
        let padded;
        let xp: &[f32] = if pads == (0, 0) {
            xb
        } else {
            let mut p = vec![0f32; c * lp];
            for ci in 0..c {
                p[ci * lp + pads.0..ci * lp + pads.0 + l].copy_from_slice(&xb[ci * l..(ci + 1) * l]);
            }
            padded = p;
            &padded
        };
        let ob = &mut out[bi * o * lout..(bi + 1) * o * lout];
        if group == c && cg == 1 && o == c {
            let r = k::depthwise_conv1d(c, lp, xp, wv, ks, bv, dil, stride);
            ob.copy_from_slice(&r);
            continue;
        }
        let og = o / group;
        let rows = cg * ks;
        if let (Some(pw), 1) = (packed, group) {
            // outᵀ[lout, o] = colᵀ · Wᵀ with W packed at load; col is read transposed in place.
            let col_owned;
            let col: &[f32] = if ks == 1 && stride == 1 {
                &xp[..c * lp]
            } else {
                let mut cv = vec![0f32; rows * lout];
                im2col(xp, c, lp, ks, dil, stride, lout, &mut cv);
                col_owned = cv;
                &col_owned
            };
            let ld = if ks == 1 && stride == 1 { lp } else { lout };
            let mut ot = vec![0f32; lout * o];
            k::gemm_packed(lout, col, ld, true, pw, &mut ot, o, 1.0, 0.0);
            transpose_into(&ot, lout, o, ob);
            if let Some(bv) = bv {
                add_row_bias(ob, bv, lout);
            }
            continue;
        }
        let mut col = vec![0f32; rows * lout];
        for g in 0..group {
            for ci in 0..cg {
                let xc = &xp[(g * cg + ci) * lp..(g * cg + ci + 1) * lp];
                for kk in 0..ks {
                    let dst = &mut col[(ci * ks + kk) * lout..(ci * ks + kk + 1) * lout];
                    if stride == 1 {
                        dst.copy_from_slice(&xc[kk * dil..kk * dil + lout]);
                    } else {
                        for (t, d) in dst.iter_mut().enumerate() {
                            *d = xc[t * stride + kk * dil];
                        }
                    }
                }
            }
            let wg = &wv[g * og * rows..(g + 1) * og * rows];
            k::sgemm(og, lout, rows, wg, rows, false, &col, lout, false, &mut ob[g * og * lout..(g + 1) * og * lout], lout);
        }
        if let Some(bv) = bv {
            for oi in 0..o {
                for v in &mut ob[oi * lout..(oi + 1) * lout] {
                    *v += bv[oi];
                }
            }
        }
    }
    Tensor::f32(vec![n, o, lout], out)
}

fn im2col(xp: &[f32], c: usize, lp: usize, ks: usize, dil: usize, stride: usize, lout: usize, col: &mut [f32]) {
    for ci in 0..c {
        let xc = &xp[ci * lp..(ci + 1) * lp];
        for kk in 0..ks {
            let dst = &mut col[(ci * ks + kk) * lout..(ci * ks + kk + 1) * lout];
            if stride == 1 {
                dst.copy_from_slice(&xc[kk * dil..kk * dil + lout]);
            } else {
                for (t, d) in dst.iter_mut().enumerate() {
                    *d = xc[t * stride + kk * dil];
                }
            }
        }
    }
}

/// dst[c, r] = src[r, c] for a rows×cols source, in cache-sized tiles.
fn transpose_into(src: &[f32], rows: usize, cols: usize, dst: &mut [f32]) {
    const T: usize = 32;
    for r0 in (0..rows).step_by(T) {
        for c0 in (0..cols).step_by(T) {
            for r in r0..(r0 + T).min(rows) {
                for c in c0..(c0 + T).min(cols) {
                    dst[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
}

fn add_row_bias(out: &mut [f32], bias: &[f32], len: usize) {
    for (oi, &bb) in bias.iter().enumerate() {
        for v in &mut out[oi * len..(oi + 1) * len] {
            *v += bb;
        }
    }
}

fn transpose(t: &Tensor, perm: &[usize]) -> Result<Tensor> {
    let rank = t.rank();
    ensure!(perm.len() == rank, "transpose perm rank");
    let idx: Vec<Vec<Option<usize>>> = perm.iter().map(|&p| full(t.shape[p])).collect();
    // build via strides: gather through a permuted view
    let st = strides(&t.shape);
    let pst: Vec<usize> = perm.iter().map(|&p| st[p]).collect();
    let out_shape: Vec<usize> = perm.iter().map(|&p| t.shape[p]).collect();
    let n = t.numel();
    fn go<T: Copy>(src: &[T], out_shape: &[usize], pst: &[usize], n: usize) -> Vec<T> {
        let rank = out_shape.len();
        let mut out = Vec::with_capacity(n);
        if n == 0 {
            return out;
        }
        if rank == 0 {
            out.push(src[0]);
            return out;
        }
        let inner = out_shape[rank - 1];
        let is = pst[rank - 1];
        let outer = n / inner.max(1);
        let mut pos = vec![0usize; rank - 1];
        let mut base = 0usize;
        for _ in 0..outer {
            if is == 1 {
                out.extend_from_slice(&src[base..base + inner]);
            } else {
                out.extend((0..inner).map(|i| src[base + i * is]));
            }
            for d in (0..rank - 1).rev() {
                pos[d] += 1;
                base += pst[d];
                if pos[d] < out_shape[d] {
                    break;
                }
                base -= pst[d] * out_shape[d];
                pos[d] = 0;
            }
        }
        out
    }
    let _ = idx;
    let data = match &*t.data {
        Data::F32(v) => Data::F32(go(v, &out_shape, &pst, n)),
        Data::I64(v) => Data::I64(go(v, &out_shape, &pst, n)),
        Data::Bool(v) => Data::Bool(go(v, &out_shape, &pst, n)),
    };
    Tensor::new(out_shape, data)
}

fn concat(ts: &[&Tensor], ax: usize) -> Result<Tensor> {
    let first = ts[0];
    let mut shape = first.shape.clone();
    shape[ax] = ts.iter().map(|t| t.shape[ax]).sum();
    for t in ts {
        ensure!(t.rank() == first.rank() && (0..t.rank()).all(|d| d == ax || t.shape[d] == first.shape[d]), "concat shapes {:?}", ts.iter().map(|t| &t.shape).collect::<Vec<_>>());
    }
    let outer: usize = shape[..ax].iter().product();
    let inner: usize = shape[ax + 1..].iter().product();
    fn go<T: Copy>(parts: Vec<(&[T], usize)>, outer: usize, inner: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(parts.iter().map(|p| p.0.len()).sum());
        for o in 0..outer {
            for (v, d) in &parts {
                let len = d * inner;
                out.extend_from_slice(&v[o * len..(o + 1) * len]);
            }
        }
        out
    }
    let data = match &*first.data {
        Data::F32(_) => Data::F32(go(ts.iter().map(|t| Ok((t.as_f32()?, t.shape[ax]))).collect::<Result<_>>()?, outer, inner)),
        Data::I64(_) => Data::I64(go(ts.iter().map(|t| Ok((t.as_i64()?, t.shape[ax]))).collect::<Result<_>>()?, outer, inner)),
        Data::Bool(_) => Data::Bool(go(ts.iter().map(|t| Ok((t.as_bool()?, t.shape[ax]))).collect::<Result<_>>()?, outer, inner)),
    };
    Tensor::new(shape, data)
}

fn reshape_target(shape: &[usize], spec: &[i64], allowzero: bool) -> Result<Vec<usize>> {
    let n: usize = shape.iter().product();
    let mut out: Vec<usize> = Vec::with_capacity(spec.len());
    let mut infer = None;
    for (i, &s) in spec.iter().enumerate() {
        match s {
            -1 => {
                ensure!(infer.is_none(), "two -1 in reshape");
                infer = Some(i);
                out.push(1);
            }
            0 if !allowzero => out.push(*shape.get(i).context("reshape 0 beyond rank")?),
            s if s >= 0 => out.push(s as usize),
            s => bail!("bad reshape dim {s}"),
        }
    }
    if let Some(i) = infer {
        let rest: usize = out.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, d)| d).product();
        ensure!(rest > 0 && n % rest == 0, "cannot infer reshape {:?} -> {:?}", shape, spec);
        out[i] = n / rest;
    }
    Ok(out)
}

fn slice_indices(dim: usize, start: i64, end: i64, step: i64) -> Vec<Option<usize>> {
    let d = dim as i64;
    let clamp = |v: i64, lo: i64, hi: i64| v.max(lo).min(hi);
    let norm = |v: i64| if v < 0 { v + d } else { v };
    let mut out = vec![];
    if step > 0 {
        let (s, e) = (clamp(norm(start), 0, d), clamp(norm(end), 0, d));
        let mut i = s;
        while i < e {
            out.push(Some(i as usize));
            i += step;
        }
    } else {
        let (s, e) = (clamp(norm(start), -1, d - 1), clamp(norm(end), -1, d - 1));
        let mut i = s;
        while i > e {
            out.push(Some(i as usize));
            i += step;
        }
    }
    out
}

fn cast(t: &Tensor, to: i64) -> Result<Tensor> {
    let data = match (&*t.data, to) {
        (Data::F32(v), 1) => Data::F32(v.clone()),
        (Data::F32(v), 7 | 6) => Data::I64(v.iter().map(|&x| x as i64).collect()),
        (Data::F32(v), 9) => Data::Bool(v.iter().map(|&x| x != 0.0).collect()),
        (Data::I64(v), 1) => Data::F32(v.iter().map(|&x| x as f32).collect()),
        (Data::I64(v), 7 | 6) => Data::I64(v.clone()),
        (Data::I64(v), 9) => Data::Bool(v.iter().map(|&x| x != 0).collect()),
        (Data::Bool(v), 1) => Data::F32(v.iter().map(|&x| x as u8 as f32).collect()),
        (Data::Bool(v), 7 | 6) => Data::I64(v.iter().map(|&x| x as i64).collect()),
        (Data::Bool(v), 9) => Data::Bool(v.clone()),
        (_, t) => bail!("Cast to type {t} unsupported"),
    };
    Tensor::new(t.shape.clone(), data)
}

fn reduce_sum(t: &Tensor, axes: &[usize], keep: bool) -> Result<Tensor> {
    let v = t.as_f32()?;
    let mut out_shape = t.shape.clone();
    for &a in axes {
        out_shape[a] = 1;
    }
    let mut out = vec![0f32; out_shape.iter().product()];
    let offs = broadcast_offsets(&t.shape, &out_shape);
    for (i, &o) in offs.iter().enumerate() {
        out[o] += v[i];
    }
    if !keep {
        out_shape = out_shape.iter().enumerate().filter(|(i, _)| !axes.contains(i)).map(|(_, &d)| d).collect();
    }
    Tensor::f32(out_shape, out)
}

pub fn run(node: &Node, ins: Inputs, packed: Option<&k::PackedB>) -> Result<Vec<Tensor>> {
    let op = node.op.as_str();
    let one = |t: Tensor| Ok(vec![t]);
    match op {
        "Add" | "Sub" | "Mul" | "Div" | "Pow" => one(arith(node, req(ins, 0, node)?, req(ins, 1, node)?)?),
        "Erf" | "Exp" | "Tanh" | "Sin" | "Cos" | "Softplus" | "Relu" | "Reciprocal" | "Neg" | "Sqrt" | "Sigmoid" | "Log" | "Abs" | "Gelu" => one(unary_f32(op, req(ins, 0, node)?)?),
        "Identity" => one(req(ins, 0, node)?.clone()),
        "MatMul" => one(matmul(req(ins, 0, node)?, req(ins, 1, node)?, packed)?),
        "Gemm" => {
            let (a, b) = (req(ins, 0, node)?, req(ins, 1, node)?);
            let (ta, tb) = (node.int("transA", 0) != 0, node.int("transB", 0) != 0);
            let (alpha, beta) = (node.float("alpha", 1.0), node.float("beta", 1.0));
            ensure!(a.rank() == 2 && b.rank() == 2, "Gemm needs matrices");
            let (m, kk) = if ta { (a.shape[1], a.shape[0]) } else { (a.shape[0], a.shape[1]) };
            let n = if tb { b.shape[0] } else { b.shape[1] };
            let mut out = vec![0f32; m * n];
            if let Some(c) = opt(ins, 2) {
                let offs = broadcast_offsets(&[m, n], &c.shape);
                let cv = c.as_f32()?;
                for (o, &i) in out.iter_mut().zip(&offs) {
                    *o = cv[i];
                }
            }
            let owned;
            let p = match packed {
                Some(p) => p,
                None => {
                    owned = k::PackedB::new(kk, n, b.as_f32()?, b.shape[1], tb);
                    &owned
                }
            };
            k::gemm_packed(m, a.as_f32()?, a.shape[1], ta, p, &mut out, n, alpha, if opt(ins, 2).is_some() { beta } else { 0.0 });
            one(Tensor::f32(vec![m, n], out)?)
        }
        "Conv" => one(conv(node, req(ins, 0, node)?, req(ins, 1, node)?, opt(ins, 2), packed)?),
        "LayerNormalization" => {
            let x = req(ins, 0, node)?;
            let ax = axis(node.int("axis", -1), x.rank())?;
            ensure!(ax == x.rank() - 1, "LayerNormalization only over the last axis");
            let n = x.shape[ax];
            let rows = x.numel() / n.max(1);
            let g = opt(ins, 1).map(|t| t.as_f32()).transpose()?;
            let b = opt(ins, 2).map(|t| t.as_f32()).transpose()?;
            one(Tensor::f32(x.shape.clone(), k::layernorm(rows, n, x.as_f32()?, g, b, node.float("epsilon", 1e-5)))?)
        }
        "Softmax" => {
            let x = req(ins, 0, node)?;
            let ax = axis(node.int("axis", -1), x.rank())?;
            ensure!(ax == x.rank() - 1, "Softmax only over the last axis");
            let n = x.shape[ax];
            one(Tensor::f32(x.shape.clone(), k::softmax(x.numel() / n.max(1), n, x.as_f32()?))?)
        }
        "BatchNormalization" => {
            let x = req(ins, 0, node)?;
            let (s, b, m, v) = (req(ins, 1, node)?.as_f32()?, req(ins, 2, node)?.as_f32()?, req(ins, 3, node)?.as_f32()?, req(ins, 4, node)?.as_f32()?);
            let eps = node.float("epsilon", 1e-5);
            let c = x.shape[1];
            let inner: usize = x.shape[2..].iter().product();
            let xv = x.as_f32()?;
            let mut out = xv.to_vec();
            for (i, o) in out.iter_mut().enumerate() {
                let ch = (i / inner) % c;
                *o = (*o - m[ch]) / (v[ch] + eps).sqrt() * s[ch] + b[ch];
            }
            one(Tensor::f32(x.shape.clone(), out)?)
        }
        "PRelu" => {
            let (x, s) = (req(ins, 0, node)?, req(ins, 1, node)?);
            let (sh, v) = binary_map(x.as_f32()?, &x.shape, s.as_f32()?, &s.shape, |x, a| if x < 0.0 { a * x } else { x })?;
            one(Tensor::f32(sh, v)?)
        }
        "Clip" => {
            let x = req(ins, 0, node)?;
            match &*x.data {
                Data::F32(v) => {
                    let lo = opt(ins, 1).map(|t| t.as_f32().map(|v| v[0])).transpose()?.unwrap_or(f32::NEG_INFINITY);
                    let hi = opt(ins, 2).map(|t| t.as_f32().map(|v| v[0])).transpose()?.unwrap_or(f32::INFINITY);
                    one(Tensor::f32(x.shape.clone(), v.iter().map(|&a| a.max(lo).min(hi)).collect())?)
                }
                Data::I64(v) => {
                    let lo = opt(ins, 1).map(|t| t.as_i64().map(|v| v[0])).transpose()?.unwrap_or(i64::MIN);
                    let hi = opt(ins, 2).map(|t| t.as_i64().map(|v| v[0])).transpose()?.unwrap_or(i64::MAX);
                    one(Tensor::i64(x.shape.clone(), v.iter().map(|&a| a.max(lo).min(hi)).collect())?)
                }
                _ => bail!("Clip on bool"),
            }
        }
        "Equal" | "Less" | "Greater" => {
            let (a, b) = (req(ins, 0, node)?, req(ins, 1, node)?);
            let (sh, v) = match (&*a.data, &*b.data) {
                (Data::F32(x), Data::F32(y)) => binary_map(x, &a.shape, y, &b.shape, |x, y| match op { "Equal" => x == y, "Less" => x < y, _ => x > y })?,
                (Data::I64(x), Data::I64(y)) => binary_map(x, &a.shape, y, &b.shape, |x, y| match op { "Equal" => x == y, "Less" => x < y, _ => x > y })?,
                (Data::Bool(x), Data::Bool(y)) if op == "Equal" => binary_map(x, &a.shape, y, &b.shape, |x, y| x == y)?,
                _ => bail!("{op}: mismatched types"),
            };
            one(Tensor::new(sh, Data::Bool(v))?)
        }
        "Not" => {
            let a = req(ins, 0, node)?;
            one(Tensor::new(a.shape.clone(), Data::Bool(a.as_bool()?.iter().map(|x| !x).collect()))?)
        }
        "Where" => {
            let (c, x, y) = (req(ins, 0, node)?, req(ins, 1, node)?, req(ins, 2, node)?);
            let out = broadcast_shape(&[&c.shape, &x.shape, &y.shape])?;
            let (oc, ox, oy) = (broadcast_offsets(&out, &c.shape), broadcast_offsets(&out, &x.shape), broadcast_offsets(&out, &y.shape));
            let cv = c.as_bool()?;
            let data = match (&*x.data, &*y.data) {
                (Data::F32(a), Data::F32(b)) => Data::F32((0..oc.len()).map(|i| if cv[oc[i]] { a[ox[i]] } else { b[oy[i]] }).collect()),
                (Data::I64(a), Data::I64(b)) => Data::I64((0..oc.len()).map(|i| if cv[oc[i]] { a[ox[i]] } else { b[oy[i]] }).collect()),
                _ => bail!("Where: mismatched types"),
            };
            one(Tensor::new(out, data)?)
        }
        "Cast" => one(cast(req(ins, 0, node)?, node.int("to", 1))?),
        "Shape" => {
            let x = req(ins, 0, node)?;
            let r = x.rank() as i64;
            let norm = |v: i64| (if v < 0 { v + r } else { v }).clamp(0, r) as usize;
            let s = norm(node.int("start", 0));
            let e = norm(node.int("end", r));
            one(Tensor::i64(vec![e.saturating_sub(s)], x.shape[s..e.max(s)].iter().map(|&d| d as i64).collect())?)
        }
        "Size" => one(Tensor::i64(vec![], vec![req(ins, 0, node)?.numel() as i64])?),
        "ConstantOfShape" => {
            let shape: Vec<usize> = req(ins, 0, node)?.to_i64s()?.iter().map(|&d| d as usize).collect();
            let n = shape.iter().product();
            let data = match node.attrs.get("value") {
                Some(Attr::T(t)) => match &*t.data {
                    Data::F32(v) => Data::F32(vec![v[0]; n]),
                    Data::I64(v) => Data::I64(vec![v[0]; n]),
                    Data::Bool(v) => Data::Bool(vec![v[0]; n]),
                },
                _ => Data::F32(vec![0.0; n]),
            };
            one(Tensor::new(shape, data)?)
        }
        "Constant" => {
            let t = match (node.attrs.get("value"), node.attrs.get("value_float"), node.attrs.get("value_int"), node.attrs.get("value_ints"), node.attrs.get("value_floats")) {
                (Some(Attr::T(t)), ..) => t.clone(),
                (_, Some(Attr::F(f)), ..) => Tensor::scalar_f32(*f),
                (_, _, Some(Attr::I(i)), ..) => Tensor::i64(vec![], vec![*i])?,
                (_, _, _, Some(Attr::Is(v)), _) => Tensor::i64(vec![v.len()], v.clone())?,
                (_, _, _, _, Some(Attr::Fs(v))) => Tensor::f32(vec![v.len()], v.clone())?,
                _ => bail!("Constant {} without supported value", node.name),
            };
            one(t)
        }
        "Reshape" => {
            let x = req(ins, 0, node)?;
            let spec = req(ins, 1, node)?.to_i64s()?;
            one(x.reshaped(reshape_target(&x.shape, &spec, node.int("allowzero", 0) != 0)?)?)
        }
        "Flatten" => {
            let x = req(ins, 0, node)?;
            let a = axis(node.int("axis", 1), x.rank() + 1)?;
            let outer = x.shape[..a].iter().product();
            one(x.reshaped(vec![outer, x.numel() / outer.max(1)])?)
        }
        "Unsqueeze" => {
            let x = req(ins, 0, node)?;
            let axes = match opt(ins, 1) { Some(t) => t.to_i64s()?, None => node.ints("axes").context("Unsqueeze axes")?.to_vec() };
            let r = x.rank() + axes.len();
            let mut ax: Vec<usize> = axes.iter().map(|&a| axis(a, r)).collect::<Result<_>>()?;
            ax.sort();
            let mut shape = x.shape.clone();
            for a in ax {
                shape.insert(a, 1);
            }
            one(x.reshaped(shape)?)
        }
        "Squeeze" => {
            let x = req(ins, 0, node)?;
            let axes = match opt(ins, 1) { Some(t) => Some(t.to_i64s()?), None => node.ints("axes").map(|v| v.to_vec()) };
            let shape = match axes {
                Some(axes) => {
                    let ax: Vec<usize> = axes.iter().map(|&a| axis(a, x.rank())).collect::<Result<_>>()?;
                    for &a in &ax {
                        ensure!(x.shape[a] == 1, "Squeeze of non-1 dim");
                    }
                    x.shape.iter().enumerate().filter(|(i, _)| !ax.contains(i)).map(|(_, &d)| d).collect()
                }
                None => x.shape.iter().copied().filter(|&d| d != 1).collect(),
            };
            one(x.reshaped(shape)?)
        }
        "Transpose" => {
            let x = req(ins, 0, node)?;
            let perm: Vec<usize> = match node.ints("perm") {
                Some(p) => p.iter().map(|&v| v as usize).collect(),
                None => (0..x.rank()).rev().collect(),
            };
            one(transpose(x, &perm)?)
        }
        "Concat" => {
            let ts: Vec<&Tensor> = ins.iter().flatten().collect();
            ensure!(!ts.is_empty(), "Concat without inputs");
            let ax = axis(node.int("axis", 0), ts[0].rank())?;
            let ts: Vec<&Tensor> = ts.into_iter().filter(|t| t.numel() > 0 || t.rank() == ts_rank(ins)).collect();
            one(concat(&ts, ax)?)
        }
        "Gather" => {
            let (x, i) = (req(ins, 0, node)?, req(ins, 1, node)?);
            let ax = axis(node.int("axis", 0), x.rank())?;
            let d = x.shape[ax] as i64;
            let ids: Vec<Option<usize>> = i.to_i64s()?.iter().map(|&v| {
                let v = if v < 0 { v + d } else { v };
                ensure!(v >= 0 && v < d, "Gather index {v} out of range {d}");
                Ok(Some(v as usize))
            }).collect::<Result<_>>()?;
            let mut idx: Vec<Vec<Option<usize>>> = x.shape.iter().map(|&n| full(n)).collect();
            idx[ax] = ids;
            let t = take_tensor(x, &idx, 0.0)?;
            let mut shape = x.shape[..ax].to_vec();
            shape.extend_from_slice(&i.shape);
            shape.extend_from_slice(&x.shape[ax + 1..]);
            one(t.reshaped(shape)?)
        }
        "Slice" => {
            let x = req(ins, 0, node)?;
            let starts = req(ins, 1, node)?.to_i64s()?;
            let ends = req(ins, 2, node)?.to_i64s()?;
            let axes = match opt(ins, 3) { Some(t) => t.to_i64s()?, None => (0..starts.len() as i64).collect() };
            let steps = match opt(ins, 4) { Some(t) => t.to_i64s()?, None => vec![1; starts.len()] };
            let mut idx: Vec<Vec<Option<usize>>> = x.shape.iter().map(|&n| full(n)).collect();
            for i in 0..starts.len() {
                let a = axis(axes[i], x.rank())?;
                ensure!(steps[i] != 0, "Slice step 0");
                idx[a] = slice_indices(x.shape[a], starts[i], ends[i], steps[i]);
            }
            one(take_tensor(x, &idx, 0.0)?)
        }
        "Split" => {
            let x = req(ins, 0, node)?;
            let ax = axis(node.int("axis", 0), x.rank())?;
            let parts = node.outputs.len();
            let sizes: Vec<usize> = match opt(ins, 1) {
                Some(t) => t.to_i64s()?.iter().map(|&v| v as usize).collect(),
                None => match node.ints("split") {
                    Some(v) => v.iter().map(|&v| v as usize).collect(),
                    None => {
                        let each = x.shape[ax].div_ceil(parts);
                        (0..parts).map(|i| each.min(x.shape[ax] - (i * each).min(x.shape[ax]))).collect()
                    }
                },
            };
            ensure!(sizes.iter().sum::<usize>() == x.shape[ax], "Split sizes {:?} vs dim {}", sizes, x.shape[ax]);
            let mut start = 0;
            let mut outs = vec![];
            for s in sizes {
                let mut idx: Vec<Vec<Option<usize>>> = x.shape.iter().map(|&n| full(n)).collect();
                idx[ax] = (start..start + s).map(Some).collect();
                outs.push(take_tensor(x, &idx, 0.0)?);
                start += s;
            }
            Ok(outs)
        }
        "Pad" => {
            let x = req(ins, 0, node)?;
            let pads = req(ins, 1, node)?.to_i64s()?;
            let r = x.rank();
            let axes: Vec<usize> = match opt(ins, 3) { Some(t) => t.to_i64s()?.iter().map(|&a| axis(a, r)).collect::<Result<_>>()?, None => (0..r).collect() };
            ensure!(pads.len() == 2 * axes.len(), "Pad pads length");
            let value = opt(ins, 2).map(|t| t.to_i64s().map(|_| ())).transpose()?.map(|_| ());
            let fill = match opt(ins, 2) {
                Some(t) => match &*t.data { Data::F32(v) => v.first().copied().unwrap_or(0.0), Data::I64(v) => v.first().copied().unwrap_or(0) as f32, Data::Bool(v) => v.first().copied().unwrap_or(false) as u8 as f32 },
                None => 0.0,
            };
            let _ = value;
            let mode = node.string("mode").unwrap_or_else(|| "constant".into());
            let mut idx: Vec<Vec<Option<usize>>> = x.shape.iter().map(|&n| full(n)).collect();
            for (j, &a) in axes.iter().enumerate() {
                let (b, e) = (pads[j], pads[j + axes.len()]);
                let d = x.shape[a] as i64;
                let lo = -b;
                let hi = d + e;
                idx[a] = (lo..hi).map(|i| {
                    if (0..d).contains(&i) {
                        return Ok(Some(i as usize));
                    }
                    match mode.as_str() {
                        "constant" => Ok(None),
                        "edge" => Ok(Some(i.clamp(0, d - 1) as usize)),
                        "reflect" => {
                            ensure!(d > 1, "reflect pad of size-1 dim");
                            let p = 2 * (d - 1);
                            let m = i.rem_euclid(p);
                            Ok(Some((if m >= d { p - m } else { m }) as usize))
                        }
                        other => bail!("Pad mode {other} unsupported"),
                    }
                }).collect::<Result<_>>()?;
            }
            one(take_tensor(x, &idx, fill)?)
        }
        "Expand" => {
            let x = req(ins, 0, node)?;
            let spec: Vec<usize> = req(ins, 1, node)?.to_i64s()?.iter().map(|&d| d as usize).collect();
            let out = broadcast_shape(&[&x.shape, &spec])?;
            let mut xs = vec![1usize; out.len() - x.rank()];
            xs.extend_from_slice(&x.shape);
            let xr = x.reshaped(xs.clone())?;
            let idx: Vec<Vec<Option<usize>>> = out.iter().zip(&xs).map(|(&o, &d)| (0..o).map(|i| Some(if d == 1 { 0 } else { i })).collect()).collect();
            one(take_tensor(&xr, &idx, 0.0)?)
        }
        "Tile" => {
            let x = req(ins, 0, node)?;
            let reps = req(ins, 1, node)?.to_i64s()?;
            ensure!(reps.len() == x.rank(), "Tile repeats rank");
            let idx: Vec<Vec<Option<usize>>> = x.shape.iter().zip(&reps).map(|(&d, &r)| (0..d * r as usize).map(|i| Some(i % d)).collect()).collect();
            one(take_tensor(x, &idx, 0.0)?)
        }
        "ReduceSum" | "ReduceMean" => {
            let x = req(ins, 0, node)?;
            let axes = match opt(ins, 1) { Some(t) => Some(t.to_i64s()?), None => node.ints("axes").map(|v| v.to_vec()) };
            let keep = node.int("keepdims", 1) != 0;
            let ax: Vec<usize> = match axes {
                Some(a) if !a.is_empty() => a.iter().map(|&v| axis(v, x.rank())).collect::<Result<_>>()?,
                _ if node.int("noop_with_empty_axes", 0) != 0 => return one(x.clone()),
                _ => (0..x.rank()).collect(),
            };
            let mut t = reduce_sum(x, &ax, keep)?;
            if op == "ReduceMean" {
                let cnt: usize = ax.iter().map(|&a| x.shape[a]).product();
                let v: Vec<f32> = t.as_f32()?.iter().map(|v| v / cnt as f32).collect();
                t = Tensor::f32(t.shape.clone(), v)?;
            }
            one(t)
        }
        "Range" => {
            let (s, l, d) = (req(ins, 0, node)?, req(ins, 1, node)?, req(ins, 2, node)?);
            match &*s.data {
                Data::I64(_) => {
                    let (s, l, d) = (s.to_i64s()?[0], l.to_i64s()?[0], d.to_i64s()?[0]);
                    ensure!(d != 0, "Range delta 0");
                    let n = ((l - s) as f64 / d as f64).ceil().max(0.0) as usize;
                    one(Tensor::i64(vec![n], (0..n as i64).map(|i| s + i * d).collect())?)
                }
                _ => {
                    let (s, l, d) = (s.as_f32()?[0], l.as_f32()?[0], d.as_f32()?[0]);
                    let n = ((l - s) / d).ceil().max(0.0) as usize;
                    one(Tensor::f32(vec![n], (0..n).map(|i| s + i as f32 * d).collect())?)
                }
            }
        }
        _ => bail!("operator {op} is not implemented (node {})", node.name),
    }
}

fn ts_rank(ins: Inputs) -> usize {
    ins.iter().flatten().map(|t| t.rank()).max().unwrap_or(0)
}

#[allow(dead_code)]
fn _arc_check(t: &Tensor) -> usize {
    Arc::strong_count(&t.data)
}
