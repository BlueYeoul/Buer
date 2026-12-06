//! A small protobuf wire-format decoder and the subset of the ONNX schema Buer needs.

use crate::tensor::{Data, Tensor};
use anyhow::{bail, Context, Result};
use std::collections::HashMap;

pub enum Wire<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let b = *self.buf.get(self.pos).context("truncated varint")?;
            self.pos += 1;
            v |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        bail!("varint too long")
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).context("length overflow")?;
        let s = self.buf.get(self.pos..end).context("truncated field")?;
        self.pos = end;
        Ok(s)
    }

    pub fn next(&mut self) -> Result<Option<(u32, Wire<'a>)>> {
        if self.pos >= self.buf.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let field = (key >> 3) as u32;
        let wire = match key & 7 {
            0 => Wire::Varint(self.varint()?),
            1 => Wire::Fixed64(u64::from_le_bytes(self.take(8)?.try_into()?)),
            2 => {
                let n = self.varint()? as usize;
                Wire::Bytes(self.take(n)?)
            }
            5 => Wire::Fixed32(u32::from_le_bytes(self.take(4)?.try_into()?)),
            t => bail!("unsupported wire type {t}"),
        };
        Ok(Some((field, wire)))
    }
}

fn string(w: Wire) -> Result<String> {
    match w {
        Wire::Bytes(b) => Ok(String::from_utf8(b.to_vec())?),
        _ => bail!("expected string"),
    }
}

fn bytes<'a>(w: Wire<'a>) -> Result<&'a [u8]> {
    match w {
        Wire::Bytes(b) => Ok(b),
        _ => bail!("expected bytes"),
    }
}

fn push_i64s(w: Wire, out: &mut Vec<i64>) -> Result<()> {
    match w {
        Wire::Varint(v) => out.push(v as i64),
        Wire::Bytes(b) => {
            let mut r = Reader::new(b);
            while r.pos < b.len() {
                out.push(r.varint()? as i64);
            }
        }
        _ => bail!("expected int64 list"),
    }
    Ok(())
}

fn push_f32s(w: Wire, out: &mut Vec<f32>) -> Result<()> {
    match w {
        Wire::Fixed32(v) => out.push(f32::from_bits(v)),
        Wire::Bytes(b) => {
            if b.len() % 4 != 0 {
                bail!("packed floats not a multiple of 4 bytes");
            }
            out.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())));
        }
        _ => bail!("expected float list"),
    }
    Ok(())
}

pub fn parse_tensor(buf: &[u8]) -> Result<(String, Tensor)> {
    let mut r = Reader::new(buf);
    let (mut dims, mut dtype, mut name) = (Vec::new(), 0i64, String::new());
    let (mut raw, mut floats, mut ints, mut int32s) = (None, Vec::new(), Vec::new(), Vec::new());
    let mut external = false;
    while let Some((f, w)) = r.next()? {
        match f {
            1 => push_i64s(w, &mut dims)?,
            2 => if let Wire::Varint(v) = w { dtype = v as i64 },
            4 => push_f32s(w, &mut floats)?,
            5 => push_i64s(w, &mut int32s)?,
            7 => push_i64s(w, &mut ints)?,
            8 => name = string(w)?,
            9 => raw = Some(bytes(w)?),
            13 => external = true,
            14 => if let Wire::Varint(1) = w { external = true },
            _ => {}
        }
    }
    if external {
        bail!("tensor {name} uses external data, which is not supported");
    }
    let shape: Vec<usize> = dims.iter().map(|&d| usize::try_from(d)).collect::<Result<_, _>>()?;
    let n: usize = shape.iter().product();
    let data = match dtype {
        1 => Data::F32(match raw {
            Some(b) => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            None => floats,
        }),
        7 => Data::I64(match raw {
            Some(b) => b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect(),
            None => ints,
        }),
        6 => Data::I64(match raw {
            Some(b) => b.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect(),
            None => int32s,
        }),
        9 => Data::Bool(match raw {
            Some(b) => b.iter().map(|&x| x != 0).collect(),
            None => int32s.iter().map(|&x| x != 0).collect(),
        }),
        t => bail!("tensor {name}: unsupported data type {t}"),
    };
    let t = Tensor::new(shape, data)?;
    if t.numel() != n {
        bail!("tensor {name}: size mismatch");
    }
    Ok((name, t))
}

#[derive(Clone, Debug)]
pub enum Attr {
    F(f32),
    I(i64),
    S(Vec<u8>),
    T(Tensor),
    Fs(Vec<f32>),
    Is(Vec<i64>),
}

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, Attr>,
}

impl Node {
    pub fn int(&self, k: &str, default: i64) -> i64 {
        match self.attrs.get(k) {
            Some(Attr::I(v)) => *v,
            _ => default,
        }
    }
    pub fn float(&self, k: &str, default: f32) -> f32 {
        match self.attrs.get(k) {
            Some(Attr::F(v)) => *v,
            _ => default,
        }
    }
    pub fn ints(&self, k: &str) -> Option<&[i64]> {
        match self.attrs.get(k) {
            Some(Attr::Is(v)) => Some(v),
            _ => None,
        }
    }
    pub fn string(&self, k: &str) -> Option<String> {
        match self.attrs.get(k) {
            Some(Attr::S(v)) => Some(String::from_utf8_lossy(v).into_owned()),
            _ => None,
        }
    }
}

fn parse_attr(buf: &[u8]) -> Result<(String, Attr)> {
    let mut r = Reader::new(buf);
    let (mut name, mut ty) = (String::new(), 0u64);
    let (mut f, mut i, mut s, mut t) = (None, None, None, None);
    let (mut fs, mut is) = (Vec::new(), Vec::new());
    while let Some((field, w)) = r.next()? {
        match field {
            1 => name = string(w)?,
            2 => if let Wire::Fixed32(v) = w { f = Some(f32::from_bits(v)) },
            3 => if let Wire::Varint(v) = w { i = Some(v as i64) },
            4 => s = Some(bytes(w)?.to_vec()),
            5 => t = Some(parse_tensor(bytes(w)?)?.1),
            7 => push_f32s(w, &mut fs)?,
            8 => push_i64s(w, &mut is)?,
            20 => if let Wire::Varint(v) = w { ty = v },
            _ => {}
        }
    }
    let attr = match ty {
        1 => Attr::F(f.unwrap_or(0.0)),
        2 => Attr::I(i.unwrap_or(0)),
        3 => Attr::S(s.unwrap_or_default()),
        4 => Attr::T(t.context("tensor attribute without tensor")?),
        6 => Attr::Fs(fs),
        7 => Attr::Is(is),
        5 | 10 => bail!("attribute {name}: subgraphs are not supported"),
        other => bail!("attribute {name}: unsupported type {other}"),
    };
    Ok((name, attr))
}

fn parse_node(buf: &[u8]) -> Result<Node> {
    let mut r = Reader::new(buf);
    let mut n = Node { name: String::new(), op: String::new(), inputs: vec![], outputs: vec![], attrs: HashMap::new() };
    let mut domain = String::new();
    while let Some((f, w)) = r.next()? {
        match f {
            1 => n.inputs.push(string(w)?),
            2 => n.outputs.push(string(w)?),
            3 => n.name = string(w)?,
            4 => n.op = string(w)?,
            5 => {
                let (k, v) = parse_attr(bytes(w)?)?;
                n.attrs.insert(k, v);
            }
            7 => domain = string(w)?,
            _ => {}
        }
    }
    if !domain.is_empty() && domain != "ai.onnx" {
        bail!("node {} uses custom domain {domain}", n.name);
    }
    Ok(n)
}

fn value_info_name(buf: &[u8]) -> Result<String> {
    let mut r = Reader::new(buf);
    while let Some((f, w)) = r.next()? {
        if f == 1 {
            return string(w);
        }
    }
    bail!("value info without name")
}

pub struct Graph {
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub opset: i64,
}

pub fn parse_model(buf: &[u8]) -> Result<Graph> {
    let mut r = Reader::new(buf);
    let mut graph = None;
    let mut opset = 0;
    while let Some((f, w)) = r.next()? {
        match f {
            7 => graph = Some(bytes(w)?),
            8 => {
                let mut rr = Reader::new(bytes(w)?);
                let (mut domain, mut version) = (String::new(), 0);
                while let Some((ff, ww)) = rr.next()? {
                    match (ff, ww) {
                        (1, w) => domain = string(w)?,
                        (2, Wire::Varint(v)) => version = v as i64,
                        _ => {}
                    }
                }
                if domain.is_empty() || domain == "ai.onnx" {
                    opset = version;
                }
            }
            _ => {}
        }
    }
    let mut r = Reader::new(graph.context("model has no graph")?);
    let mut g = Graph { nodes: vec![], initializers: HashMap::new(), inputs: vec![], outputs: vec![], opset };
    while let Some((f, w)) = r.next()? {
        match f {
            1 => g.nodes.push(parse_node(bytes(w)?)?),
            5 => {
                let (name, t) = parse_tensor(bytes(w)?)?;
                g.initializers.insert(name, t);
            }
            11 => g.inputs.push(value_info_name(bytes(w)?)?),
            12 => g.outputs.push(value_info_name(bytes(w)?)?),
            _ => {}
        }
    }
    g.inputs.retain(|i| !g.initializers.contains_key(i));
    Ok(g)
}
