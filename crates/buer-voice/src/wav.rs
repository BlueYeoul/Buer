//! 16-bit / float PCM WAV reading and writing, plus resampling.

use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

pub fn write_wav(path: impl AsRef<Path>, samples: &[f32], rate: u32) -> Result<()> {
    let mut b = Vec::with_capacity(44 + samples.len() * 2);
    let data_len = (samples.len() * 2) as u32;
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data_len).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data_len.to_le_bytes());
    for &s in samples {
        b.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    std::fs::write(path.as_ref(), b).with_context(|| format!("write {}", path.as_ref().display()))
}

/// Read a PCM WAV (8/16/24/32-bit int or 32-bit float), mixing channels down to mono.
pub fn read_wav(path: impl AsRef<Path>) -> Result<(Vec<f32>, u32)> {
    let b = std::fs::read(path.as_ref()).with_context(|| format!("read {}", path.as_ref().display()))?;
    parse_wav(&b)
}

pub fn parse_wav(b: &[u8]) -> Result<(Vec<f32>, u32)> {
    ensure!(b.len() >= 12 && &b[0..4] == b"RIFF" && &b[8..12] == b"WAVE", "not a RIFF/WAVE file");
    let (mut fmt, mut data) = (None, None);
    let mut p = 12;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let len = u32::from_le_bytes(b[p + 4..p + 8].try_into()?) as usize;
        let body = &b[p + 8..(p + 8 + len).min(b.len())];
        match id {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        p += 8 + len + (len & 1);
    }
    let fmt = fmt.context("missing fmt chunk")?;
    let data = data.context("missing data chunk")?;
    ensure!(fmt.len() >= 16, "short fmt chunk");
    let mut tag = u16::from_le_bytes(fmt[0..2].try_into()?);
    let ch = u16::from_le_bytes(fmt[2..4].try_into()?) as usize;
    let rate = u32::from_le_bytes(fmt[4..8].try_into()?);
    let bits = u16::from_le_bytes(fmt[14..16].try_into()?);
    if tag == 0xFFFE && fmt.len() >= 26 {
        tag = u16::from_le_bytes(fmt[24..26].try_into()?);
    }
    ensure!(ch > 0, "zero channels");
    let width = (bits / 8) as usize;
    let frames = data.len() / (width * ch);
    let sample = |i: usize| -> Result<f32> {
        let s = &data[i * width..(i + 1) * width];
        Ok(match (tag, bits) {
            (1, 8) => (s[0] as f32 - 128.0) / 128.0,
            (1, 16) => i16::from_le_bytes(s.try_into()?) as f32 / 32768.0,
            (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8388608.0,
            (1, 32) => i32::from_le_bytes(s.try_into()?) as f32 / 2147483648.0,
            (3, 32) => f32::from_le_bytes(s.try_into()?),
            _ => bail!("unsupported WAV encoding tag {tag} with {bits} bits"),
        })
    };
    let mut out = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut acc = 0f32;
        for c in 0..ch {
            acc += sample(f * ch + c)?;
        }
        out.push(acc / ch as f32);
    }
    Ok((out, rate))
}

/// Band-limited resampling with a windowed-sinc filter.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let n = (x.len() as f64 * ratio).round() as usize;
    let cutoff = ratio.min(1.0) * 0.97;
    let half = 24.0 / cutoff.min(1.0);
    let half_i = half.ceil() as isize;
    (0..n)
        .map(|i| {
            let t = i as f64 / ratio;
            let c = t.floor() as isize;
            let mut acc = 0f64;
            let mut wsum = 0f64;
            for j in c - half_i..=c + half_i {
                if j < 0 || j as usize >= x.len() {
                    continue;
                }
                let d = t - j as f64;
                if d.abs() > half {
                    continue;
                }
                let s = if d == 0.0 { 1.0 } else { (std::f64::consts::PI * d * cutoff).sin() / (std::f64::consts::PI * d * cutoff) };
                let w = 0.5 + 0.5 * (std::f64::consts::PI * d / half).cos();
                acc += x[j as usize] as f64 * s * w;
                wsum += s * w;
            }
            (if wsum.abs() > 1e-9 { acc / wsum } else { 0.0 }) as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip_and_resample() {
        let x: Vec<f32> = (0..4410).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let dir = std::env::temp_dir().join(format!("buer-wav-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.wav");
        write_wav(&p, &x, 44100).unwrap();
        let (y, r) = read_wav(&p).unwrap();
        assert_eq!(r, 44100);
        assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-4));
        let tone: Vec<f32> = (0..44100).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44100.0).sin()).collect();
        let d = resample(&tone, 44100, 16000);
        assert_eq!(d.len(), 16000);
        let ref16: Vec<f32> = (0..16000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16000.0).sin()).collect();
        let err = d[100..15900].iter().zip(&ref16[100..15900]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(err < 0.01, "resample err {err}");
        std::fs::remove_dir_all(dir).ok();
    }
}
