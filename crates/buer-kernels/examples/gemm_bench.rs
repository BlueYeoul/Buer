//! GEMM throughput on shapes from Whisper and Supertonic: `cargo run --release --example gemm_bench`.
use buer_kernels::{gemm_packed, sgemm_reference, PackedB};
use std::time::Instant;

fn main() {
    let shapes = [(1500, 1280, 1280), (1500, 5120, 1280), (1500, 1280, 5120), (300, 512, 512), (64, 1024, 256), (8, 1280, 1280), (1, 1280, 5120)];
    let mut seed = 1u32;
    let mut rnd = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
    };
    for (m, n, k) in shapes {
        let a: Vec<f32> = (0..m * k).map(|_| rnd()).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rnd()).collect();
        let pb = PackedB::new(k, n, &b, n, false);
        let mut c = vec![0f32; m * n];
        gemm_packed(m, &a, k, false, &pb, &mut c, n, 1.0, 0.0);
        let reps = ((4e9 / (2.0 * (m * n * k) as f64)) as usize).clamp(3, 2000);
        let t = Instant::now();
        for _ in 0..reps {
            gemm_packed(m, &a, k, false, &pb, &mut c, n, 1.0, 0.0);
        }
        let secs = t.elapsed().as_secs_f64() / reps as f64;
        // Spot-check against the reference on a few rows.
        let rows = m.min(3);
        let r = sgemm_reference(rows, n, k, &a[..rows * k], &b);
        let err = r.iter().zip(&c[..rows * n]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("{m:>5}x{n:>5}x{k:>5}  {:>8.3} ms  {:>7.0} GFLOP/s  max|err| {err:.2e}", secs * 1e3, 2.0 * (m * n * k) as f64 / secs / 1e9);
    }
}
