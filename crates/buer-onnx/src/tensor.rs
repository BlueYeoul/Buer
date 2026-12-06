//! Dense tensors shared by reference: reshapes and pass-through ops never copy data.

use anyhow::{bail, Result};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F32(Vec<f32>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
}

impl Data {
    pub fn len(&self) -> usize {
        match self {
            Data::F32(v) => v.len(),
            Data::I64(v) => v.len(),
            Data::Bool(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn kind(&self) -> &'static str {
        match self {
            Data::F32(_) => "float32",
            Data::I64(_) => "int64",
            Data::Bool(_) => "bool",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Arc<Data>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Data) -> Result<Tensor> {
        let n: usize = shape.iter().product();
        if n != data.len() {
            bail!("shape {:?} needs {} values, got {}", shape, n, data.len());
        }
        Ok(Tensor { shape, data: Arc::new(data) })
    }
    pub fn f32(shape: Vec<usize>, v: Vec<f32>) -> Result<Tensor> {
        Tensor::new(shape, Data::F32(v))
    }
    pub fn i64(shape: Vec<usize>, v: Vec<i64>) -> Result<Tensor> {
        Tensor::new(shape, Data::I64(v))
    }
    pub fn scalar_f32(v: f32) -> Tensor {
        Tensor { shape: vec![], data: Arc::new(Data::F32(vec![v])) }
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn rank(&self) -> usize {
        self.shape.len()
    }
    pub fn as_f32(&self) -> Result<&[f32]> {
        match &*self.data {
            Data::F32(v) => Ok(v),
            d => bail!("expected float32 tensor, got {}", d.kind()),
        }
    }
    pub fn as_i64(&self) -> Result<&[i64]> {
        match &*self.data {
            Data::I64(v) => Ok(v),
            d => bail!("expected int64 tensor, got {}", d.kind()),
        }
    }
    pub fn as_bool(&self) -> Result<&[bool]> {
        match &*self.data {
            Data::Bool(v) => Ok(v),
            d => bail!("expected bool tensor, got {}", d.kind()),
        }
    }
    pub fn reshaped(&self, shape: Vec<usize>) -> Result<Tensor> {
        if shape.iter().product::<usize>() != self.numel() {
            bail!("cannot reshape {:?} to {:?}", self.shape, shape);
        }
        Ok(Tensor { shape, data: self.data.clone() })
    }
    /// Integer view of a small index tensor (int64, or float/bool converted).
    pub fn to_i64s(&self) -> Result<Vec<i64>> {
        Ok(match &*self.data {
            Data::I64(v) => v.clone(),
            Data::F32(v) => v.iter().map(|&x| x as i64).collect(),
            Data::Bool(v) => v.iter().map(|&x| x as i64).collect(),
        })
    }
}

pub fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

/// Numpy-style broadcast of several shapes.
pub fn broadcast_shape(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    let rank = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut out = vec![1; rank];
    for s in shapes {
        for (i, &d) in s.iter().enumerate() {
            let o = &mut out[rank - s.len() + i];
            if *o == 1 {
                *o = d;
            } else if d != 1 && d != *o {
                bail!("cannot broadcast shapes {:?}", shapes);
            }
        }
    }
    Ok(out)
}

/// For every element of `out`, the flat offset into a tensor of shape `shape` broadcast to it.
pub fn broadcast_offsets(out: &[usize], shape: &[usize]) -> Vec<usize> {
    let n: usize = out.iter().product();
    if out == shape {
        return (0..n).collect();
    }
    let rank = out.len();
    let st = strides(shape);
    let mut bs = vec![0usize; rank];
    for i in 0..shape.len() {
        let oi = rank - shape.len() + i;
        bs[oi] = if shape[i] == 1 { 0 } else { st[i] };
    }
    let mut offs = Vec::with_capacity(n);
    let mut idx = vec![0usize; rank];
    let mut off = 0usize;
    for _ in 0..n {
        offs.push(off);
        for d in (0..rank).rev() {
            idx[d] += 1;
            off += bs[d];
            if idx[d] < out[d] {
                break;
            }
            off -= bs[d] * out[d];
            idx[d] = 0;
        }
    }
    offs
}
