//! Seeded Gaussian noise for the initial latents (xoshiro256** + Box–Muller).

pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in s.iter_mut() {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *v = x ^ (x >> 31);
        }
        Rng(s)
    }
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }
    fn unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn normal_pair(&mut self) -> (f32, f32) {
        let (u, v) = (self.unit(), self.unit());
        let r = (-2.0 * u.ln()).sqrt();
        let a = std::f64::consts::TAU * v;
        ((r * a.cos()) as f32, (r * a.sin()) as f32)
    }
}

/// Noise [c, h, w] packed into 2×2 patches: [(h/2)(w/2), c·4], as the pipelines pack latents.
pub fn packed_latents(seed: u64, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut r = Rng::new(seed);
    let mut z = vec![0f32; c * h * w];
    for p in z.chunks_mut(2) {
        let (a, b) = r.normal_pair();
        p[0] = a;
        if p.len() > 1 {
            p[1] = b;
        }
    }
    let (gh, gw) = (h / 2, w / 2);
    let mut o = vec![0f32; c * h * w];
    for i in 0..gh {
        for j in 0..gw {
            for ch in 0..c {
                for py in 0..2 {
                    for px in 0..2 {
                        o[(i * gw + j) * c * 4 + ch * 4 + py * 2 + px] = z[ch * h * w + (2 * i + py) * w + 2 * j + px];
                    }
                }
            }
        }
    }
    o
}
