//! Condition-image preprocessing for Qwen-Image 2.1 editing, matching what the diffusers
//! pipeline does with PIL: decode (macOS ImageIO, EXIF orientation applied), resize to an area
//! of res² at the image's aspect ratio in multiples of 32 with PIL's Lanczos filter, and flatten
//! the alpha over white for the vision encoder.

use anyhow::{bail, Result};
use std::ffi::{c_char, CString};
use std::path::Path;

extern "C" {
    fn bim_image_load(path: *const c_char, out: *mut *mut u8, w: *mut u32, h: *mut u32, orient: *mut u32, err: *mut c_char, errlen: usize) -> i32;
    fn bim_image_free(p: *mut u8);
}

/// Straight-alpha RGBA8, row-major.
#[derive(Clone)]
pub struct Rgba {
    pub px: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

impl Rgba {
    pub fn opaque(&self) -> bool {
        self.px.chunks(4).all(|p| p[3] == 255)
    }
}

/// Decode any image macOS can read, upright.
pub fn load(path: &Path) -> Result<Rgba> {
    let c = CString::new(path.to_string_lossy().as_bytes())?;
    let (mut p, mut w, mut h, mut o) = (std::ptr::null_mut(), 0u32, 0u32, 1u32);
    let mut err = vec![0 as c_char; 512];
    let rc = unsafe { bim_image_load(c.as_ptr(), &mut p, &mut w, &mut h, &mut o, err.as_mut_ptr(), err.len()) };
    if rc != 0 {
        let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy().into_owned();
        bail!("{}: {msg}", path.display());
    }
    let (w, h) = (w as usize, h as usize);
    let px = unsafe { std::slice::from_raw_parts(p, w * h * 4) }.to_vec();
    unsafe { bim_image_free(p) };
    Ok(orient(&Rgba { px, w, h }, o))
}

/// Apply an EXIF orientation (1–8) so the pixels are upright.
pub fn orient(img: &Rgba, o: u32) -> Rgba {
    if o <= 1 || o > 8 {
        return img.clone();
    }
    let (w, h) = (img.w, img.h);
    let swap = o >= 5;
    let (ow, oh) = if swap { (h, w) } else { (w, h) };
    let mut px = vec![0u8; ow * oh * 4];
    for y in 0..oh {
        for x in 0..ow {
            let (sx, sy) = match o {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x), // 8
            };
            let (d, s) = ((y * ow + x) * 4, (sy * w + sx) * 4);
            px[d..d + 4].copy_from_slice(&img.px[s..s + 4]);
        }
    }
    Rgba { px, w: ow, h: oh }
}

/// diffusers' `calculate_dimensions`: the size of area `area` at aspect `ratio` (w/h), each side
/// rounded (half to even, like Python) to a multiple of 32.
pub fn dimensions(area: f64, ratio: f64) -> (usize, usize) {
    let w = (area * ratio).sqrt();
    let h = w / ratio;
    let r = |v: f64| ((v / 32.0).round_ties_even() * 32.0).max(32.0) as usize;
    (r(w), r(h))
}

const PRECISION: u32 = 22; // PIL: 32 - 8 - 2

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let x = x * std::f64::consts::PI;
        x.sin() / x
    }
}

fn lanczos(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// PIL's `precompute_coeffs` + `normalize_coeffs_8bpc`: per output pixel, the first input pixel
/// and fixed-point weights.
fn coeffs(inn: usize, out: usize) -> Vec<(usize, Vec<i32>)> {
    let scale = inn as f64 / out as f64;
    let fs = scale.max(1.0);
    let support = 3.0 * fs;
    let ss = 1.0 / fs;
    (0..out)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize; // C truncation, then clamp
            let xmax = (((center + support + 0.5) as i64).min(inn as i64) as usize).saturating_sub(xmin);
            let mut k: Vec<f64> = (0..xmax).map(|x| lanczos((x as f64 + xmin as f64 - center + 0.5) * ss)).collect();
            let ww: f64 = k.iter().sum();
            if ww != 0.0 {
                for v in k.iter_mut() {
                    *v /= ww;
                }
            }
            let one = (1u64 << PRECISION) as f64;
            (xmin, k.iter().map(|&v| if v < 0.0 { (-0.5 + v * one) as i32 } else { (0.5 + v * one) as i32 }).collect())
        })
        .collect()
}

fn clip8(v: i64) -> u8 {
    (v >> PRECISION).clamp(0, 255) as u8
}

/// One separable pass over 4-channel rows: `inn` → `out` along the axis given by the strides.
fn pass(src: &[u8], n: usize, inn: usize, out: usize, along: impl Fn(usize, usize) -> usize, dst_at: impl Fn(usize, usize) -> usize, dst: &mut [u8]) {
    let cs = coeffs(inn, out);
    for line in 0..n {
        for (o, (x0, k)) in cs.iter().enumerate() {
            for c in 0..4 {
                let mut s: i64 = 1 << (PRECISION - 1);
                for (i, &w) in k.iter().enumerate() {
                    s += src[along(line, x0 + i) * 4 + c] as i64 * w as i64;
                }
                dst[dst_at(line, o) * 4 + c] = clip8(s);
            }
        }
    }
}

/// PIL `Image.resize(..., LANCZOS)` for RGBA: horizontal pass then vertical, 8-bit between
/// passes; non-opaque images are resized premultiplied (PIL's RGBa) and un-premultiplied after.
pub fn resize(img: &Rgba, nw: usize, nh: usize) -> Rgba {
    if nw == img.w && nh == img.h {
        return img.clone();
    }
    let opaque = img.opaque();
    let mut src = img.px.clone();
    if !opaque {
        for p in src.chunks_mut(4) {
            let a = p[3] as u32;
            for v in &mut p[..3] {
                let t = *v as u32 * a + 128;
                *v = ((t + (t >> 8)) >> 8) as u8;
            }
        }
    }
    let (w, h) = (img.w, img.h);
    let mut mid = vec![0u8; nw * h * 4];
    pass(&src, h, w, nw, |y, x| y * w + x, |y, x| y * nw + x, &mut mid);
    let mut out = vec![0u8; nw * nh * 4];
    pass(&mid, nw, h, nh, |x, y| y * nw + x, |x, y| y * nw + x, &mut out);
    if !opaque {
        for p in out.chunks_mut(4) {
            let a = p[3] as u32;
            if a == 0 {
                p[..3].fill(0);
            } else if a < 255 {
                for v in &mut p[..3] {
                    *v = ((*v as u32 * 255 + a / 2) / a).min(255) as u8;
                }
            }
        }
    }
    Rgba { px: out, w: nw, h: nh }
}

/// RGB8 with the alpha composited over white (PIL `paste(img, mask=alpha)` onto white).
pub fn over_white(img: &Rgba) -> Vec<u8> {
    let mut o = Vec::with_capacity(img.w * img.h * 3);
    for p in img.px.chunks(4) {
        let a = p[3] as u32;
        for &v in &p[..3] {
            let t = 255 * (255 - a) + v as u32 * a + 128;
            o.push(((t + (t >> 8)) >> 8) as u8);
        }
    }
    o
}

/// The VAE's input: RGBA in [-1, 1], channel-major [4, h, w].
pub fn to_vae(img: &Rgba) -> Vec<f32> {
    let n = img.w * img.h;
    let mut o = vec![0f32; 4 * n];
    for i in 0..n {
        for c in 0..4 {
            o[c * n + i] = img.px[i * 4 + c] as f32 / 255.0 * 2.0 - 1.0;
        }
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_follow_diffusers() {
        assert_eq!(dimensions(1024.0 * 1024.0, 1.0), (1024, 1024));
        // 3:2 → w = 1254.1 → 1248, h = 836.1 → 832
        assert_eq!(dimensions(1024.0 * 1024.0, 1.5), (1248, 832));
        assert_eq!(dimensions(512.0 * 512.0, 0.75), (448, 576));
    }

    #[test]
    fn orientation_six_rotates_clockwise() {
        // 2x1: red, green → rotated 90° CW gives a 1x2 column: red on top
        let img = Rgba { px: vec![255, 0, 0, 255, 0, 255, 0, 255], w: 2, h: 1 };
        let r = orient(&img, 6);
        assert_eq!((r.w, r.h), (1, 2));
        assert_eq!(&r.px[..4], &[255, 0, 0, 255]);
        let r = orient(&img, 8);
        assert_eq!(&r.px[..4], &[0, 255, 0, 255]);
    }

    #[test]
    fn resize_keeps_flat_colour_and_weights_sum_to_one() {
        let img = Rgba { px: [10u8, 200, 30, 255].repeat(37 * 23), w: 37, h: 23 };
        let r = resize(&img, 16, 9);
        assert!(r.px.chunks(4).all(|p| p == [10, 200, 30, 255]));
        for (_, k) in coeffs(37, 16) {
            let s: i64 = k.iter().map(|&v| v as i64).sum();
            assert!((s - (1 << PRECISION)).abs() <= k.len() as i64);
        }
    }

    #[test]
    fn white_flattening() {
        let img = Rgba { px: vec![0, 0, 0, 0, 0, 0, 0, 255, 100, 50, 0, 128], w: 3, h: 1 };
        let o = over_white(&img);
        assert_eq!(&o[..6], &[255, 255, 255, 0, 0, 0]);
        assert_eq!(o[6], 177); // 100*128 + 255*127 over 255
    }
}
