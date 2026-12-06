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

    pub fn run(&self, feeds: &[(&str, Tensor)]) -> Result<Vec<Tensor>> {
        self.run_profiled(feeds, None)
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
                let e = p.by_op.entry(node.op.clone()).or_default();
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
