//! Reader for the safetensors weight format (F32 / F16 / BF16 converted to f32).

use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use std::path::Path;

pub struct SafeTensors {
    bytes: Vec<u8>,
    base: usize,
    entries: HashMap<String, (String, Vec<usize>, usize, usize)>,
}

fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

impl SafeTensors {
    pub fn open(path: impl AsRef<Path>) -> Result<SafeTensors> {
        let bytes = std::fs::read(path.as_ref()).with_context(|| format!("read {}", path.as_ref().display()))?;
        ensure!(bytes.len() >= 8, "file too small");
        let n = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
        ensure!(8 + n <= bytes.len(), "bad header length");
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n])?;
        let mut entries = HashMap::new();
        for (k, v) in header.as_object().context("header")? {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v["dtype"].as_str().context("dtype")?.to_string();
            let shape = v["shape"].as_array().context("shape")?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
            let off = v["data_offsets"].as_array().context("offsets")?;
            let (a, b) = (off[0].as_u64().unwrap_or(0) as usize, off[1].as_u64().unwrap_or(0) as usize);
            ensure!(a <= b && 8 + n + b <= bytes.len(), "tensor {k} out of bounds");
            entries.insert(k.clone(), (dtype, shape, a, b));
        }
        Ok(SafeTensors { bytes, base: 8 + n, entries })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// A tensor as a one-row-product weight, keeping float16 storage when the file has it.
    pub fn gemv(&self, name: &str) -> Result<buer_kernels::Gemv> {
        let (dtype, shape, a, b) = self.entries.get(name).with_context(|| format!("missing tensor {name}"))?;
        ensure!(shape.len() == 2, "{name}: gemv needs a matrix");
        if dtype == "F16" {
            let raw = &self.bytes[self.base + a..self.base + b];
            let bits: Vec<u16> = raw.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect();
            ensure!(bits.len() == shape[0] * shape[1], "{name}: size mismatch");
            return Ok(buer_kernels::Gemv::f16(shape[0], shape[1], bits));
        }
        let (s, v) = self.get(name)?;
        Ok(buer_kernels::Gemv::f32(s[0], s[1], v))
    }

    pub fn get(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, a, b) = self.entries.get(name).with_context(|| format!("missing tensor {name}"))?;
        let raw = &self.bytes[self.base + a..self.base + b];
        let n: usize = shape.iter().product();
        let v: Vec<f32> = match dtype.as_str() {
            "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            "F16" => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            "BF16" => raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16)).collect(),
            d => bail!("{name}: unsupported dtype {d}"),
        };
        ensure!(v.len() == n, "{name}: size mismatch");
        Ok((shape.clone(), v))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn half_floats() {
        use super::f16_to_f32 as h;
        assert_eq!(h(0x3c00), 1.0);
        assert_eq!(h(0xc000), -2.0);
        assert_eq!(h(0x7bff), 65504.0);
        assert!((h(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
        assert!(h(0x7c00).is_infinite());
    }
}
