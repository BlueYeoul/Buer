//! Mux CoreAudio's Opus into Ogg and check that independent decoders accept it with the
//! right duration (afconvert always; ffmpeg too when installed, which verifies page CRCs).
use buer_voice::{ogg, wav};
use std::process::Command;

#[test]
fn caf_opus_to_ogg_decodes() {
    let dir = std::env::temp_dir().join(format!("buer-ogg-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let sr = 44_100;
    let secs = 2.5f32;
    let tone: Vec<f32> = (0..(sr as f32 * secs) as usize).map(|i| 0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / sr as f32).sin()).collect();
    let (src, caf, out, back) = (dir.join("a.wav"), dir.join("a.caf"), dir.join("a.ogg"), dir.join("b.wav"));
    wav::write_wav(&src, &tone, sr).unwrap();
    assert!(Command::new("afconvert").args(["-f", "caff", "-d", "opus", "-b", "32000"]).arg(&src).arg(&caf).status().unwrap().success());
    let bytes = ogg::caf_opus_to_ogg(&std::fs::read(&caf).unwrap()).unwrap();
    assert_eq!(&bytes[..4], b"OggS");
    std::fs::write(&out, &bytes).unwrap();
    assert!(Command::new("afconvert").args(["-f", "WAVE", "-d", "LEF32@16000", "-c", "1"]).arg(&out).arg(&back).status().unwrap().success(), "CoreAudio rejected our Ogg");
    let (pcm, rate) = wav::read_wav(&back).unwrap();
    let got = pcm.len() as f32 / rate as f32;
    assert!((got - secs).abs() < 0.03, "decoded {got}s, want {secs}s");
    // The tone survives: RMS near 0.3/√2.
    let mid = &pcm[pcm.len() / 4..pcm.len() * 3 / 4];
    let rms = (mid.iter().map(|v| v * v).sum::<f32>() / mid.len() as f32).sqrt();
    assert!((rms - 0.212).abs() < 0.03, "rms {rms}");
    if let Ok(o) = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(&out).args(["-f", "null", "-"]).output() {
        assert!(o.status.success() && o.stderr.is_empty(), "ffmpeg: {}", String::from_utf8_lossy(&o.stderr));
    }
    let _ = std::fs::remove_dir_all(&dir);
}
