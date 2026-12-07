//! safetensors reader: a model directory (sharded with an index, or one file), tensors read
//! with pread straight into GPU-visible memory, converted to the dtype the kernels want.

use anyhow::{bail, Context, Result};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dt {
    F32,
    BF16,
    F16,
}

impl Dt {
    pub fn size(self) -> usize {
        match self {
            Dt::F32 => 4,
            _ => 2,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Info {
    pub file: usize,
    pub dtype: Dt,
    pub shape: Vec<usize>,
    pub start: u64,
    pub len: usize,
}

impl Info {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct SafeTensors {
    files: Vec<File>,
    pub tensors: HashMap<String, Info>,
}

impl SafeTensors {
    /// Every *.safetensors in `dir` (a sharded model or a single file).
    pub fn open_dir(dir: &Path) -> Result<SafeTensors> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
        paths.sort();
        if paths.is_empty() {
            bail!("no .safetensors in {}", dir.display());
        }
        Self::open(&paths)
    }

    pub fn open(paths: &[PathBuf]) -> Result<SafeTensors> {
        let mut files = vec![];
        let mut tensors = HashMap::new();
        for (fi, p) in paths.iter().enumerate() {
            let f = File::open(p).with_context(|| format!("open {}", p.display()))?;
            // Weights are read once into GPU memory: going through the page cache would hold a
            // second copy and evict everything else.
            unsafe {
                use std::os::fd::AsRawFd;
                libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
            }
            let mut n = [0u8; 8];
            f.read_exact_at(&mut n, 0)?;
            let n = u64::from_le_bytes(n);
            let mut h = vec![0u8; n as usize];
            f.read_exact_at(&mut h, 8)?;
            let v: serde_json::Value = serde_json::from_slice(&h).with_context(|| format!("header of {}", p.display()))?;
            for (name, t) in v.as_object().context("header")? {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = match t["dtype"].as_str() {
                    Some("F32") => Dt::F32,
                    Some("BF16") => Dt::BF16,
                    Some("F16") => Dt::F16,
                    d => bail!("{name}: unsupported dtype {d:?}"),
                };
                let shape = t["shape"].as_array().context("shape")?.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect();
                let off = t["data_offsets"].as_array().context("offsets")?;
                let (a, b) = (off[0].as_u64().unwrap_or(0), off[1].as_u64().unwrap_or(0));
                tensors.insert(name.clone(), Info { file: fi, dtype, shape, start: 8 + n + a, len: (b - a) as usize });
            }
            files.push(f);
        }
        Ok(SafeTensors { files, tensors })
    }

    pub fn info(&self, name: &str) -> Result<&Info> {
        self.tensors.get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Raw bytes of a slice of rows: rows `r0..r0+n` of a tensor whose leading dimension is rows.
    pub fn read_rows_raw(&self, name: &str, r0: usize, n: usize, dst: &mut [u8]) -> Result<()> {
        let i = self.info(name)?;
        let row = i.len / i.shape[0];
        if dst.len() != n * row {
            bail!("{name}: {} bytes for {n} rows of {row}", dst.len());
        }
        self.files[i.file].read_exact_at(dst, i.start + (r0 * row) as u64)?;
        Ok(())
    }

    fn read_raw(&self, i: &Info, dst: &mut [u8]) -> Result<()> {
        // Large reads in parallel chunks: one pread stream does not saturate the SSD.
        const CH: usize = 8 << 20;
        let f = &self.files[i.file];
        if dst.len() <= CH {
            return Ok(f.read_exact_at(dst, i.start)?);
        }
        use rayon::prelude::*;
        dst.par_chunks_mut(CH).enumerate().try_for_each(|(k, c)| f.read_exact_at(c, i.start + (k * CH) as u64))?;
        Ok(())
    }

    /// Tensor as bf16 into `dst` (u16 bits), converting from f32 or f16.
    pub fn read_bf16(&self, name: &str, dst: &mut [u16]) -> Result<()> {
        let i = self.info(name)?.clone();
        if dst.len() != i.numel() {
            bail!("{name}: shape {:?} into {} elements", i.shape, dst.len());
        }
        match i.dtype {
            Dt::BF16 => self.read_raw(&i, unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, dst.len() * 2) }),
            _ => {
                let v = self.f32(name)?;
                for (d, x) in dst.iter_mut().zip(v) {
                    *d = crate::rt::f32_to_bf16(x);
                }
                Ok(())
            }
        }
    }

    /// Tensor as f32, converting from bf16 or f16.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let i = self.info(name)?.clone();
        let mut raw = vec![0u8; i.len];
        self.read_raw(&i, &mut raw)?;
        Ok(match i.dtype {
            Dt::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            Dt::BF16 => raw.chunks_exact(2).map(|c| crate::rt::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            Dt::F16 => raw.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
        })
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) as u32) << 31;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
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
