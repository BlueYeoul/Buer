//! Compare Buer's executor with reference tensors: `parity <manifest.json>`.
use buer_onnx::{Model, Profile, Tensor};
use std::time::Instant;

fn load(e: &serde_json::Value) -> Tensor {
    let shape: Vec<usize> = e["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let bytes = std::fs::read(e["file"].as_str().unwrap()).unwrap();
    match e["dtype"].as_str().unwrap() {
        "float32" => Tensor::f32(shape, bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()).unwrap(),
        "int64" => Tensor::i64(shape, bytes.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()).unwrap(),
        d => panic!("dtype {d}"),
    }
}

fn main() {
    let path = std::env::args().nth(1).expect("manifest");
    let man: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut worst = 0f32;
    for ent in man.as_array().unwrap() {
        let t0 = Instant::now();
        let model = Model::load(ent["model"].as_str().unwrap()).unwrap();
        let load_ms = t0.elapsed().as_secs_f64() * 1e3;
        let feeds: Vec<(String, Tensor)> = ent["inputs"].as_array().unwrap().iter().map(|i| (i["name"].as_str().unwrap().to_string(), load(i))).collect();
        let refs: Vec<(String, Tensor)> = ent["outputs"].as_array().unwrap().iter().map(|i| (i["name"].as_str().unwrap().to_string(), load(i))).collect();
        let fr: Vec<(&str, Tensor)> = feeds.iter().map(|(n, t)| (n.as_str(), t.clone())).collect();
        let _ = model.run(&fr).unwrap(); // warm
        let mut prof = Profile::default();
        let t1 = Instant::now();
        let outs = model.run_profiled(&fr, Some(&mut prof)).unwrap();
        let run_ms = t1.elapsed().as_secs_f64() * 1e3;
        for ((name, r), o) in refs.iter().zip(&outs) {
            assert_eq!(r.shape, o.shape, "{name} shape");
            let (a, b) = (r.as_f32().unwrap(), o.as_f32().unwrap());
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let max_abs = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let rel = max_abs / scale;
            worst = worst.max(rel);
            println!("{:>3} {:<18} nodes {:>4} load {:>7.1}ms run {:>8.2}ms  {name} {:?} max|Δ| {:.3e} (rel {:.3e})",
                ent["tag"].as_str().unwrap(), model.name, model.node_count(), load_ms, run_ms, o.shape, max_abs, rel);
        }
        if std::env::var("BUER_PROFILE").is_ok() {
            println!("{}", prof.report());
        }
    }
    println!("worst relative error {worst:.3e}");
    assert!(worst < 1e-3, "parity failed");
}
