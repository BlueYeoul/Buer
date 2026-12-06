//! End-to-end Supertonic parity: same text and noise as the reference SDK, compare waveforms.
use buer_voice::tts::Supertonic;
use std::time::Instant;

fn f32s(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let dir = std::env::args().nth(1).expect("parity dir");
    let model = std::env::args().nth(2).unwrap_or("/Volumes/Osaka/Buer/models/supertonic-3".into());
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(format!("{dir}/e2e.json")).unwrap()).unwrap();
    let t0 = Instant::now();
    let tts = Supertonic::load(&model).unwrap();
    println!("load {:.0}ms", t0.elapsed().as_secs_f64() * 1e3);
    let noise = f32s(&format!("{dir}/e2e_noise.bin"));
    let want = f32s(&format!("{dir}/e2e_wav.bin"));
    let style = tts.style(meta["voice"].as_str().unwrap()).unwrap();
    let t1 = Instant::now();
    let (got, secs) = tts
        .synthesize_chunk(meta["text"].as_str().unwrap(), meta["lang"].as_str().unwrap(), &style, meta["steps"].as_u64().unwrap() as usize, meta["speed"].as_f64().unwrap() as f32, &mut |n| {
            assert_eq!(n, noise.len());
            noise.clone()
        })
        .unwrap();
    let el = t1.elapsed().as_secs_f64();
    let n = got.len().min(want.len());
    let max = want[..n].iter().zip(&got[..n]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let snr = 10.0 * (want[..n].iter().map(|v| (v * v) as f64).sum::<f64>() / want[..n].iter().zip(&got[..n]).map(|(a, b)| ((a - b) * (a - b)) as f64).sum::<f64>().max(1e-30)).log10();
    println!("audio {secs:.3}s (ref {:.3}s) samples {} vs {} | synth {:.0}ms RTF {:.3} | max|Δ| {max:.2e} peak {peak:.3} SNR {snr:.1} dB",
        meta["dur"].as_f64().unwrap() / meta["speed"].as_f64().unwrap() * 0.0 + secs as f64, got.len(), want.len(), el * 1e3, el / secs as f64);
    buer_voice::wav::write_wav(format!("{dir}/buer_e2e.wav"), &got, tts.sample_rate).unwrap();
    assert!((secs as f64 - meta["dur"].as_f64().unwrap()).abs() < 1e-3, "duration mismatch");
    assert!(snr > 60.0, "waveform mismatch");
    println!("PASS");
}
