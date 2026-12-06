//! Buer's ONNX interpreter: parses a model, folds everything that does not depend on runtime
//! inputs, pre-packs constant matrix operands and then executes nodes in order on
//! `buer-kernels`. No external inference runtime is involved.

pub mod ops;
pub mod proto;
pub mod tensor;

pub use tensor::{Data, Tensor};

use anyhow::{bail, Context, Result};
use buer_kernels::PackedB;
use proto::{Graph, Node};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub struct Model {
    pub name: String,
    nodes: Vec<Node>,
    constants: HashMap<String, Tensor>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// For node i, the values whose last reader is node i (freed afterwards).
    frees: Vec<Vec<String>>,
    packed: HashMap<usize, Arc<PackedB>>,
}

/// Replace erf-based GELU written out as elementwise ops with one `Gelu` node:
/// y = x·0.5·(1 + erf(x/√2)) in its common orders (Div by √2 or Mul by 1/√2; the 0.5 applied
/// to x first or to the product last). Every intermediate must have exactly one reader.
fn fuse_gelu(nodes: &mut Vec<Node>, constants: &HashMap<String, Tensor>, outputs: &[String]) -> usize {
    let scalar = |name: &str| -> Option<f32> {
        let t = constants.get(name)?;
        (t.numel() == 1).then(|| t.as_f32().ok().map(|v| v[0])).flatten()
    };
    let near = |v: Option<f32>, want: f32| v.map_or(false, |v| (v - want).abs() < 1e-4 * want.abs().max(1.0));
    let mut readers: HashMap<String, Vec<usize>> = HashMap::new();
    for (i, n) in nodes.iter().enumerate() {
        for x in &n.inputs {
            readers.entry(x.clone()).or_default().push(i);
        }
    }
    let only = |v: &str| -> Option<usize> {
        if outputs.iter().any(|o| o == v) {
            return None;
        }
        match readers.get(v).map(|r| r.as_slice()) {
            Some([one]) => Some(*one),
            _ => None,
        }
    };
    let producer: HashMap<String, usize> = nodes.iter().enumerate().flat_map(|(i, n)| n.outputs.iter().map(move |o| (o.clone(), i))).collect();
    let other = |n: &Node, v: &str| -> Option<String> {
        match n.inputs.as_slice() {
            [a, b] if a == v => Some(b.clone()),
            [a, b] if b == v => Some(a.clone()),
            _ => None,
        }
    };
    let mut remove = HashSet::new();
    let mut fused = 0;
    for e in 0..nodes.len() {
        if nodes[e].op != "Erf" {
            continue;
        }
        let pat = (|| {
            // scale: x / √2 or x · (1/√2)
            let s = *producer.get(&nodes[e].inputs[0])?;
            let sn = &nodes[s];
            let x = match sn.op.as_str() {
                "Div" if near(scalar(&sn.inputs[1]), std::f32::consts::SQRT_2) => sn.inputs[0].clone(),
                "Mul" => {
                    let (a, b) = (&sn.inputs[0], &sn.inputs[1]);
                    if near(scalar(b), std::f32::consts::FRAC_1_SQRT_2) { a.clone() } else if near(scalar(a), std::f32::consts::FRAC_1_SQRT_2) { b.clone() } else { return None }
                }
                _ => return None,
            };
            only(&sn.outputs[0])?;
            // 1 + erf
            let ad = only(&nodes[e].outputs[0])?;
            if nodes[ad].op != "Add" || !near(scalar(&other(&nodes[ad], &nodes[e].outputs[0])?), 1.0) {
                return None;
            }
            let m1 = only(&nodes[ad].outputs[0])?;
            if nodes[m1].op != "Mul" {
                return None;
            }
            let lhs = other(&nodes[m1], &nodes[ad].outputs[0])?;
            if lhs == x {
                // (x · (1+erf)) · 0.5
                let m2 = only(&nodes[m1].outputs[0])?;
                if nodes[m2].op != "Mul" || !near(scalar(&other(&nodes[m2], &nodes[m1].outputs[0])?), 0.5) {
                    return None;
                }
                return Some((x, vec![s, e, ad, m1], m2));
            }
            // (x · 0.5) · (1+erf)
            let h = *producer.get(&lhs)?;
            let hn = &nodes[h];
            if hn.op == "Mul" && other(hn, &x).map_or(false, |c| near(scalar(&c), 0.5)) && only(&hn.outputs[0]).is_some() {
                return Some((x, vec![s, e, ad, h], m1));
            }
            None
        })();
        if let Some((x, dead, last)) = pat {
            if dead.iter().chain([&last]).any(|i| remove.contains(i)) {
                continue;
            }
            remove.extend(dead);
            let n = &mut nodes[last];
            n.op = "Gelu".into();
            n.inputs = vec![x];
            n.attrs.clear();
            fused += 1;
        }
    }
    let mut i = 0;
    nodes.retain(|_| {
        i += 1;
        !remove.contains(&(i - 1))
    });
    fused
}

/// True when BUER_PROFILE=1: models print per-op timings.
pub fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BUER_PROFILE").map_or(false, |v| v == "1"))
}

#[derive(Default, Debug, Clone)]
pub struct Profile {
    pub by_op: HashMap<String, (usize, f64)>,
}

impl Profile {
    pub fn report(&self) -> String {
        let mut v: Vec<_> = self.by_op.iter().collect();
        v.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap());
        v.iter().take(12).map(|(k, (n, t))| format!("{k:>20} {n:>6} {:>9.2}ms", t * 1e3)).collect::<Vec<_>>().join("\n")
    }
}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Model> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let graph = proto::parse_model(&bytes).with_context(|| format!("parse {}", path.display()))?;
        Model::from_graph(path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), graph)
    }

    pub fn from_graph(name: String, g: Graph) -> Result<Model> {
        let mut constants = g.initializers;
        let input_set: HashSet<&String> = g.inputs.iter().collect();
        let mut nodes = Vec::with_capacity(g.nodes.len());
        // Constant folding: any node whose inputs are all known constants runs once now.
        for node in g.nodes {
            let foldable = node.op != "Shape" || node.inputs.iter().all(|i| constants.contains_key(i));
            let all_const = node.inputs.iter().all(|i| i.is_empty() || (constants.contains_key(i) && !input_set.contains(i)));
            if foldable && all_const {
                let ins: Vec<Option<Tensor>> = node.inputs.iter().map(|i| if i.is_empty() { None } else { constants.get(i).cloned() }).collect();
                let outs = ops::run(&node, &ins, None).with_context(|| format!("folding {} ({})", node.name, node.op))?;
                for (o, t) in node.outputs.iter().zip(outs) {
                    constants.insert(o.clone(), t);
                }
            } else {
                nodes.push(node);
            }
        }
        let fused = fuse_gelu(&mut nodes, &constants, &g.outputs);
        if profiling() && fused > 0 {
            eprintln!("[profile] {name}: fused {fused} GELU subgraphs");
        }
        // Drop constants nobody reads any more.
        let mut used: HashSet<String> = nodes.iter().flat_map(|n| n.inputs.iter().cloned()).collect();
        used.extend(g.outputs.iter().cloned());
        constants.retain(|k, _| used.contains(k));
        // Pre-pack constant right-hand matrices.
        let mut packed = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            match n.op.as_str() {
                "MatMul" => {
                    if let Some(b) = n.inputs.get(1).and_then(|b| constants.get(b)) {
                        if b.rank() == 2 {
                            packed.insert(i, Arc::new(PackedB::new(b.shape[0], b.shape[1], b.as_f32()?, b.shape[1], false)));
                        }
                    }
                }
                "Gemm" => {
                    if let Some(b) = n.inputs.get(1).and_then(|b| constants.get(b)) {
                        let tb = n.int("transB", 0) != 0;
                        let (kk, nn) = if tb { (b.shape[1], b.shape[0]) } else { (b.shape[0], b.shape[1]) };
                        packed.insert(i, Arc::new(PackedB::new(kk, nn, b.as_f32()?, b.shape[1], tb)));
                    }
                }
                "Conv" => {
                    // Dense 1-D conv weights [O, C/g·K] become the right-hand side of colᵀ·Wᵀ.
                    if let Some(w) = n.inputs.get(1).and_then(|w| constants.get(w)) {
                        if w.rank() == 3 && n.int("group", 1) == 1 {
                            let (o, rows) = (w.shape[0], w.shape[1] * w.shape[2]);
                            packed.insert(i, Arc::new(PackedB::new(rows, o, w.as_f32()?, rows, true)));
                        }
                    }
                }
                _ => {}
            }
        }
        let mut last: HashMap<&str, usize> = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            for inp in &n.inputs {
                if !inp.is_empty() && !constants.contains_key(inp) {
                    last.insert(inp, i);
                }
            }
        }
        let mut frees = vec![vec![]; nodes.len()];
        for (k, i) in last {
            if !g.outputs.iter().any(|o| o == k) {
                frees[i].push(k.to_string());
            }
        }
        Ok(Model { name, nodes, constants, inputs: g.inputs, outputs: g.outputs, frees, packed })
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Run the graph. With BUER_PROFILE=1 the time per op type is printed to stderr.
    pub fn run(&self, feeds: &[(&str, Tensor)]) -> Result<Vec<Tensor>> {
        if !profiling() {
            return self.run_profiled(feeds, None);
        }
        let mut p = Profile::default();
        let t = Instant::now();
        let out = self.run_profiled(feeds, Some(&mut p));
        eprintln!("[profile] {} {:.1}ms\n{}", self.name, t.elapsed().as_secs_f64() * 1e3, p.report());
        out
    }

    pub fn run_profiled(&self, feeds: &[(&str, Tensor)], mut profile: Option<&mut Profile>) -> Result<Vec<Tensor>> {
        let mut values: HashMap<String, Tensor> = HashMap::new();
        for name in &self.inputs {
            let t = feeds.iter().find(|(n, _)| n == name).with_context(|| format!("{}: missing input {name}", self.name))?;
            values.insert(name.clone(), t.1.clone());
        }
        for (i, node) in self.nodes.iter().enumerate() {
            let ins: Vec<Option<Tensor>> = node
                .inputs
                .iter()
                .map(|n| {
                    if n.is_empty() {
                        Ok(None)
                    } else if let Some(t) = values.get(n).or_else(|| self.constants.get(n)) {
                        Ok(Some(t.clone()))
                    } else {
                        bail!("{}: value {n} needed by {} is undefined", self.name, node.name)
                    }
                })
                .collect::<Result<_>>()?;
            let start = profile.as_ref().map(|_| Instant::now());
            let outs = ops::run(node, &ins, self.packed.get(&i).map(|p| p.as_ref()))
                .with_context(|| format!("{}: node {} ({}) inputs {:?}", self.name, node.name, node.op, ins.iter().map(|t| t.as_ref().map(|t| t.shape.clone())).collect::<Vec<_>>()))?;
            if let (Some(p), Some(s)) = (profile.as_deref_mut(), start) {
                let key = if node.op == "Conv" {
                    let w = ins.get(1).and_then(|t| t.as_ref()).map(|t| t.shape.clone()).unwrap_or_default();
                    let x = ins.first().and_then(|t| t.as_ref()).map(|t| t.shape.clone()).unwrap_or_default();
                    format!("Conv{:?}x{:?}g{}", w, x.get(2), node.int("group", 1))
                } else if matches!(node.op.as_str(), "Mul" | "Add" | "Sub" | "Div") {
                    let sh: Vec<_> = ins.iter().map(|t| t.as_ref().map(|t| t.shape.clone()).unwrap_or_default()).collect();
                    format!("{}{:?}", node.op, sh)
                } else {
                    node.op.clone()
                };
                let e = p.by_op.entry(key).or_default();
                e.0 += 1;
                e.1 += s.elapsed().as_secs_f64();
            }
            drop(ins);
            for (o, t) in node.outputs.iter().zip(outs) {
                if !o.is_empty() {
                    values.insert(o.clone(), t);
                }
            }
            for f in &self.frees[i] {
                values.remove(f);
            }
        }
        self.outputs
            .iter()
            .map(|o| values.get(o).or_else(|| self.constants.get(o)).cloned().with_context(|| format!("output {o} not produced")))
            .collect()
    }
}
