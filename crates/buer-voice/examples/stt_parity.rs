//! Whisper parity against HF reference dumps.
//!   stt_parity prep <wav> <out.f32>          write 16 kHz mono audio
//!   stt_parity check <model_dir> <dump_dir>  compare mel / encoder / logits, then transcribe
use buer_voice::{wav, whisper::{DecodeOptions, Whisper}};
use std::time::Instant;

fn f32s(p: &str) -> Vec<f32> {
    std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn cmp(name: &str, a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "{name} length");
    let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("{name:<10} n={:<9} max|Δ| {max:.3e} scale {scale:.3} rel {:.3e}", a.len(), max / scale);
    max / scale
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args[1].as_str() {
        "prep" => {
            let (x, r) = wav::read_wav(&args[2]).unwrap();
            let y = wav::resample(&x, r, 16000);
            std::fs::write(&args[3], y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            println!("{} samples at 16k", y.len());
        }
        "check" => {
            let t0 = Instant::now();
            let w = Whisper::load(&args[2]).unwrap();
            println!("load {:.0}ms", t0.elapsed().as_secs_f64() * 1e3);
            let dir = &args[3];
            let audio = f32s(&format!("{dir}/audio16.f32"));
            let t = Instant::now();
            let mel = w.log_mel(&audio);
            let mel_ms = t.elapsed().as_secs_f64() * 1e3;
            let r1 = cmp("mel", &f32s(&format!("{dir}/mel.f32")), &mel);
            let t = Instant::now();
            let (frames, enc) = w.encode(&f32s(&format!("{dir}/mel.f32"))).unwrap();
            let enc_ms = t.elapsed().as_secs_f64() * 1e3;
            let r2 = cmp("encoder", &f32s(&format!("{dir}/enc.f32")), &enc);
            let prompt: Vec<u32> = std::fs::read_to_string(format!("{dir}/prompt.txt")).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
            let logits = w.first_logits(&f32s(&format!("{dir}/enc.f32")), frames, &prompt).unwrap();
            let r3 = cmp("logits", &f32s(&format!("{dir}/logits.f32")), &logits);
            println!("mel {mel_ms:.0}ms encoder {enc_ms:.0}ms");
            let t = Instant::now();
            let tr = w.transcribe(&audio, &DecodeOptions::default()).unwrap();
            println!("transcribe {:.0}ms [{}] {}", t.elapsed().as_secs_f64() * 1e3, tr.language, tr.text);
            let want = std::fs::read_to_string(format!("{dir}/ref_text.txt")).unwrap();
            println!("reference      {}", want.trim());
            assert!(r1 < 1e-4 && r2 < 1e-3 && r3 < 1e-3, "parity failed");
            assert_eq!(tr.text.trim(), want.trim(), "transcript differs from reference greedy decode");
            println!("PASS");
        }
        _ => panic!("usage"),
    }
}
