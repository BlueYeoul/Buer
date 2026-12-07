//! Each kernel against a plain CPU reference, at sizes that are not tile multiples.

use buer_image::ops::{Act, Batch, Ops, M};
use buer_image::rt::{bf16_to_f32, f32_to_bf16, Arg};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
    fn bf(&mut self, n: usize, s: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_bf16(self.f() * s)).collect()
    }
}
fn bf(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&x| bf16_to_f32(x)).collect()
}
fn r(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}
fn close(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    let mut worst = (0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let e = (g - w).abs() / (1.0 + w.abs());
        if !(e <= worst.0) {
            worst = (e, i);
        }
    }
    assert!(worst.0 <= tol, "{name}: rel err {} at {} (got {}, want {})", worst.0, worst.1, got[worst.1], want[worst.1]);
    eprintln!("{name}: max rel err {:.2e}", worst.0);
}

#[test]
fn gemm_odd_sizes_and_strides() {
    let ops = Ops::new().unwrap();
    let g = &ops.gpu;
    let mut rng = Rng(7);
    for &(m, n, k) in &[(4153usize, 64usize, 2560usize), (77, 300, 129), (1, 6144, 256), (130, 130, 64)] {
        let (ldx, ldw, ldy) = (k + 8, k + 16, n + 4);
        let xs = rng.bf(m * ldx, 0.5);
        let ws = rng.bf(n * ldw, 0.5);
        let (xb, wb) = (g.upload(&xs), g.upload(&ws));
        let yf = g.buffer(m * ldy * 4);
        let yb = g.buffer(m * ldy * 2);
        g.begin();
        ops.gemm(M::bf16(&xb, ldx), M::bf16(&wb, ldw), M::f32(&yf, ldy), m, n, k);
        ops.gemm(M::bf16(&xb, ldx), M::bf16(&wb, ldw), M::bf16(&yb, ldy), m, n, k);
        g.finish().unwrap();
        let (x, w) = (bf(&xs), bf(&ws));
        let rows: Vec<usize> = (0..m).step_by((m / 37).max(1)).chain([m - 1]).collect();
        let (mut got, mut gotb, mut want) = (vec![], vec![], vec![]);
        for &i in &rows {
            for j in 0..n {
                let s: f64 = (0..k).map(|t| x[i * ldx + t] as f64 * w[j * ldw + t] as f64).sum();
                want.push(s as f32);
                got.push(yf.slice::<f32>()[i * ldy + j]);
                gotb.push(bf16_to_f32(yb.slice::<u16>()[i * ldy + j]));
            }
        }
        close(&format!("gemm f32 {m}x{n}x{k}"), &got, &want, 1e-4);
        close(&format!("gemm bf16 {m}x{n}x{k}"), &gotb, &want, 1e-2);
    }
}

fn attn_ref(q: &[f32], k: &[f32], v: &[f32], g: Option<&[f32]>, lq: usize, lk: usize, h: usize, hkv: usize, ldq: usize, ldk: usize) -> Vec<f32> {
    attn_ref_c(q, k, v, g, lq, lk, h, hkv, ldq, ldk, false)
}

#[allow(clippy::too_many_arguments)]
fn attn_ref_c(q: &[f32], k: &[f32], v: &[f32], g: Option<&[f32]>, lq: usize, lk: usize, h: usize, hkv: usize, ldq: usize, ldk: usize, causal: bool) -> Vec<f32> {
    let mut o = vec![0f32; lq * h * 128];
    for hh in 0..h {
        let kh = hh / (h / hkv);
        for i in 0..lq {
            let lk = if causal { i + 1 } else { lk };
            let s: Vec<f64> = (0..lk).map(|j| (0..128).map(|d| q[i * ldq + hh * 128 + d] as f64 * k[j * ldk + kh * 128 + d] as f64).sum::<f64>() / (128f64).sqrt()).collect();
            let mx = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            for d in 0..128 {
                let mut acc: f64 = (0..lk).map(|j| e[j] * v[j * ldk + kh * 128 + d] as f64).sum::<f64>() / z;
                if let Some(g) = g {
                    acc /= 1.0 + (-(g[i * h * 128 + hh * 128 + d] as f64)).exp();
                }
                o[i * h * 128 + hh * 128 + d] = acc as f32;
            }
        }
    }
    o
}

#[test]
fn attention_gqa_gate_and_ragged_lengths() {
    let ops = Ops::new().unwrap();
    let gpu = &ops.gpu;
    let mut rng = Rng(11);
    for &(lq, h, hkv, gate) in &[(200usize, 8usize, 2usize, true), (64, 4, 4, false), (13, 2, 1, true), (390, 4, 1, false)] {
        let lk = lq;
        // One fused buffer per token: [q (h) | k (hkv) | v (hkv)], as the projection writes it.
        let ld = (h + 2 * hkv) * 128;
        let qkv = rng.bf(lq * ld, 2.0);
        let gs = rng.bf(lq * h * 128, 2.0);
        let (qb, gb) = (gpu.upload(&qkv), gpu.upload(&gs));
        let ob = gpu.buffer(lq * h * 128 * 2);
        gpu.begin();
        let base = M::bf16(&qb, ld);
        ops.attn(base, base.col(h * 128), base.col((h + hkv) * 128), M::bf16(&ob, h * 128), gate.then(|| M::bf16(&gb, h * 128)), lq, lk, h, hkv, Batch::default());
        gpu.finish().unwrap();
        let f = bf(&qkv);
        let want = attn_ref(&f, &f[h * 128..], &f[(h + hkv) * 128..], gate.then_some(&bf(&gs)[..]), lq, lk, h, hkv, ld, ld);
        close(&format!("attn lq={lq} h={h}/{hkv} gate={gate}"), &bf(ob.slice::<u16>()), &want, 2e-2);
    }
}

#[test]
fn attention_batched_short_sequences() {
    // Text fusion's layer-wise blocks: one tiny sequence (12 layers) per token.
    let ops = Ops::new().unwrap();
    let gpu = &ops.gpu;
    let mut rng = Rng(5);
    let (nb, l, h) = (9usize, 12usize, 3usize);
    let ld = 3 * h * 128;
    let qkv = rng.bf(nb * l * ld, 2.0);
    let qb = gpu.upload(&qkv);
    let ob = gpu.buffer(nb * l * h * 128 * 2);
    gpu.begin();
    let base = M::bf16(&qb, ld);
    ops.attn(base, base.col(h * 128), base.col(2 * h * 128), M::bf16(&ob, h * 128), None, l, l, h, h, Batch { n: nb, q: l * ld, kv: l * ld, o: l * h * 128, causal: false });
    gpu.finish().unwrap();
    let f = bf(&qkv);
    let mut want = vec![];
    for b in 0..nb {
        let s = &f[b * l * ld..];
        want.extend(attn_ref(s, &s[h * 128..], &s[2 * h * 128..], None, l, l, h, h, ld, ld));
    }
    close("attn batched", &bf(ob.slice::<u16>()), &want, 2e-2);
}

#[test]
fn norms_rope_and_elementwise() {
    let ops = Ops::new().unwrap();
    let gpu = &ops.gpu;
    let mut rng = Rng(3);
    let (l, d) = (37usize, 6144usize);
    // modulated RMSNorm from the f32 residual
    let x: Vec<f32> = (0..l * d).map(|_| rng.f() * 3.0).collect();
    let w: Vec<f32> = (0..d).map(|_| rng.f() * 0.2).collect();
    let sc: Vec<f32> = (0..d).map(|_| rng.f() * 0.5).collect();
    let sh: Vec<f32> = (0..d).map(|_| rng.f() * 0.5).collect();
    let (xb, wb, sb, hb) = (gpu.upload(&x), gpu.upload(&w), gpu.upload(&sc), gpu.upload(&sh));
    let yb = gpu.buffer(l * d * 2);
    gpu.begin();
    ops.rmsnorm(M::f32(&xb, d), &wb, M::bf16(&yb, d), l, d, 1e-5, true, Some((Arg(&sb, 0), Arg(&hb, 0))));
    gpu.finish().unwrap();
    let mut want = vec![];
    for t in 0..l {
        let row = &x[t * d..(t + 1) * d];
        let rr = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-5).sqrt();
        want.extend((0..d).map(|i| r(row[i] * rr * (1.0 + w[i])) * (1.0 + sc[i]) + sh[i]));
    }
    close("rmsnorm mod", &bf(yb.slice::<u16>()), &want, 1e-2);

    // q/k norm + interleaved rope, in place on a qkv buffer
    let (nq, nk, nv) = (4usize, 2usize, 2usize);
    let ld = (nq + nk + nv) * 128;
    let qkv = rng.bf(l * ld, 2.0);
    let wq: Vec<f32> = (0..128).map(|_| rng.f() * 0.3).collect();
    let wk: Vec<f32> = (0..128).map(|_| rng.f() * 0.3).collect();
    let ang: Vec<f32> = (0..l * 64).map(|_| rng.f() * 3.0).collect();
    let (cs, sn): (Vec<f32>, Vec<f32>) = ang.iter().map(|a| (a.cos(), a.sin())).unzip();
    let (qb, wqb, wkb, cb, snb) = (gpu.upload(&qkv), gpu.upload(&wq), gpu.upload(&wk), gpu.upload(&cs), gpu.upload(&sn));
    gpu.begin();
    ops.qk_norm_rope(M::bf16(&qb, ld), &wqb, &wkb, Some((&cb, &snb)), l, nq, nk, 1e-5, true, true);
    gpu.finish().unwrap();
    let f = bf(&qkv);
    let mut want = f.clone();
    for t in 0..l {
        for hh in 0..nq + nk {
            let w = if hh < nq { &wq } else { &wk };
            let p = &f[t * ld + hh * 128..t * ld + hh * 128 + 128];
            let rr = 1.0 / (p.iter().map(|v| v * v).sum::<f32>() / 128.0 + 1e-5).sqrt();
            let n: Vec<f32> = (0..128).map(|i| r(p[i] * rr * (1.0 + w[i]))).collect();
            for j in 0..64 {
                let (c, s) = (cs[t * 64 + j], sn[t * 64 + j]);
                want[t * ld + hh * 128 + 2 * j] = n[2 * j] * c - n[2 * j + 1] * s;
                want[t * ld + hh * 128 + 2 * j + 1] = n[2 * j + 1] * c + n[2 * j] * s;
            }
        }
    }
    close("qk norm rope", &bf(qb.slice::<u16>()), &want, 1e-2);

    // silu(g) * u, residual with gate, bias + gelu
    let f2 = 300usize;
    let gu = rng.bf(l * 2 * f2, 3.0);
    let gub = gpu.upload(&gu);
    let sm = gpu.buffer(l * f2 * 2);
    let res: Vec<f32> = (0..l * d).map(|_| rng.f()).collect();
    let resb = gpu.upload(&res);
    let yv = rng.bf(l * d, 1.0);
    let yvb = gpu.upload(&yv);
    let pre: Vec<f32> = (0..l * f2).map(|_| rng.f() * 4.0).collect();
    let bias: Vec<f32> = (0..f2).map(|_| rng.f()).collect();
    let (preb, biasb) = (gpu.upload(&pre), gpu.upload(&bias));
    let act = gpu.buffer(l * f2 * 4);
    gpu.begin();
    ops.silu_mul(M::bf16(&gub, 2 * f2), M::bf16(&sm, f2), l, f2);
    ops.residual(M::f32(&resb, d), M::bf16(&yvb, d), Some(Arg(&sb, 0)), l, d);
    ops.bias_act(M::f32(&preb, f2), Some(&biasb), M::f32(&act, f2), l, f2, Act::GeluTanh);
    gpu.finish().unwrap();
    let g = bf(&gu);
    let want: Vec<f32> = (0..l * f2).map(|i| {
        let (t, j) = (i / f2, i % f2);
        let gv = g[t * 2 * f2 + j];
        r(gv / (1.0 + (-gv).exp())) * g[t * 2 * f2 + f2 + j]
    }).collect();
    close("silu mul", &bf(sm.slice::<u16>()), &want, 1e-2);
    let yvf = bf(&yv);
    let want: Vec<f32> = (0..l * d).map(|i| res[i] + sc[i % d] * yvf[i]).collect();
    close("gated residual", resb.slice::<f32>(), &want, 1e-5);
    let want: Vec<f32> = (0..l * f2).map(|i| {
        let v = pre[i] + bias[i % f2];
        0.5 * v * (1.0 + (0.7978845608f32 * (v + 0.044715 * v * v * v)).tanh())
    }).collect();
    close("bias gelu", act.slice::<f32>(), &want, 1e-5);
}

#[test]
fn attention_causal() {
    let ops = Ops::new().unwrap();
    let gpu = &ops.gpu;
    let mut rng = Rng(21);
    for &(l, h, hkv) in &[(150usize, 4usize, 1usize), (40, 2, 2)] {
        let ld = (h + 2 * hkv) * 128;
        let qkv = rng.bf(l * ld, 2.0);
        let qb = gpu.upload(&qkv);
        let ob = gpu.buffer(l * h * 128 * 2);
        gpu.begin();
        let b = M::bf16(&qb, ld);
        ops.attn(b, b.col(h * 128), b.col((h + hkv) * 128), M::bf16(&ob, h * 128), None, l, l, h, hkv, Batch { causal: true, ..Default::default() });
        gpu.finish().unwrap();
        let f = bf(&qkv);
        let want = attn_ref_c(&f, &f[h * 128..], &f[(h + hkv) * 128..], None, l, l, h, hkv, ld, ld, true);
        close(&format!("attn causal l={l}"), &bf(ob.slice::<u16>()), &want, 2e-2);
    }
}

#[test]
fn int8_gemm_matches_quantized_reference() {
    let ops = Ops::new().unwrap();
    let g = &ops.gpu;
    let mut rng = Rng(9);
    let (m, n, k) = (130usize, 300usize, 520usize);
    let xs = rng.bf(m * k, 1.0);
    let ws = rng.bf(n * k, 0.1);
    let (xb, wb) = (g.upload(&xs), g.upload(&ws));
    let (xq, wq) = (g.buffer(m * k), g.buffer(n * k));
    let (sx, sw) = (g.buffer(m * 4), g.buffer(n * 4));
    let y = g.buffer(m * n * 4);
    g.begin();
    ops.quant_rows(M::bf16(&xb, k), M::i8(&xq, k), Arg(&sx, 0), m, k);
    ops.quant_rows(M::bf16(&wb, k), M::i8(&wq, k), Arg(&sw, 0), n, k);
    ops.gemm_q8(M::i8(&xq, k), Arg(&sx, 0), M::i8(&wq, k), Arg(&sw, 0), M::f32(&y, n), m, n, k);
    g.finish().unwrap();
    // exact against the same quantization done on the CPU
    let (x, w) = (bf(&xs), bf(&ws));
    let q = |v: &[f32]| {
        let s = v.iter().fold(0f32, |a, b| a.max(b.abs())) / 127.0;
        (v.iter().map(|x| (x / s).round().clamp(-127.0, 127.0)).collect::<Vec<f32>>(), s)
    };
    let qx: Vec<_> = (0..m).map(|i| q(&x[i * k..(i + 1) * k])).collect();
    let qw: Vec<_> = (0..n).map(|j| q(&w[j * k..(j + 1) * k])).collect();
    let mut want = vec![];
    let mut exact = vec![];
    for i in 0..m {
        for j in 0..n {
            let acc: f64 = (0..k).map(|t| qx[i].0[t] as f64 * qw[j].0[t] as f64).sum();
            want.push((acc * qx[i].1 as f64 * qw[j].1 as f64) as f32);
            exact.push((0..k).map(|t| x[i * k + t] as f64 * w[j * k + t] as f64).sum::<f64>() as f32);
        }
    }
    // isolate: quantization, then the GEMM on the GPU's own int8 values
    let gx = xq.slice::<i8>();
    let mism = (0..m * k).filter(|&i| gx[i] as f32 != qx[i / k].0[i % k]).count();
    let sxg = sx.slice::<f32>();
    eprintln!("int8 values differing: {mism} of {}; scale0 gpu {} cpu {}", m * k, sxg[0], qx[0].1);
    let gw = wq.slice::<i8>();
    let swg = sw.slice::<f32>();
    let own: Vec<f32> = (0..m * n).map(|e| {
        let (i, j) = (e / n, e % n);
        let acc: i64 = (0..k).map(|t| gx[i * k + t] as i64 * gw[j * k + t] as i64).sum();
        acc as f32 * sxg[i] * swg[j]
    }).collect();
    close("int8 gemm vs GPU-quantized ints", y.slice::<f32>(), &own, 1e-4);
    assert!(mism * 20 < m * k, "quantization differs on {mism} values");
    close("int8 gemm vs quantized reference", y.slice::<f32>(), &want, 2e-2);
    close("int8 gemm vs exact", y.slice::<f32>(), &exact, 5e-2);
}

#[test]
fn layernorm_scale_only() {
    let ops = Ops::new().unwrap();
    let gpu = &ops.gpu;
    let mut rng = Rng(11);
    let (l, d) = (29usize, 4096usize);
    let x: Vec<f32> = (0..l * d).map(|_| rng.f() * 4.0 + 1.5).collect();
    let sc: Vec<f32> = (0..d).map(|_| rng.f() * 0.5).collect();
    let (xb, sb) = (gpu.upload(&x), gpu.upload(&sc));
    let (y1, y2) = (gpu.buffer(l * d * 2), gpu.buffer(l * d * 2));
    gpu.begin();
    ops.layernorm(M::f32(&xb, d), M::bf16(&y1, d), l, d, 1e-6, Some(Arg(&sb, 0)));
    ops.layernorm(M::f32(&xb, d), M::bf16(&y2, d), l, d, 1e-6, None);
    gpu.finish().unwrap();
    let (mut w1, mut w2) = (vec![], vec![]);
    for t in 0..l {
        let row = &x[t * d..(t + 1) * d];
        let mu = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / d as f32;
        let rr = 1.0 / (var + 1e-6).sqrt();
        w1.extend((0..d).map(|i| r((row[i] - mu) * rr) * (1.0 + sc[i])));
        w2.extend((0..d).map(|i| (row[i] - mu) * rr));
    }
    close("layernorm scale", &bf(y1.slice::<u16>()), &w1, 1e-2);
    close("layernorm plain", &bf(y2.slice::<u16>()), &w2, 1e-2);
}
