//! Tool interface and the shared runtime every tool sees.

pub mod fs;
pub mod gui;
pub mod image;
pub mod memory;
pub mod schedule;
pub mod shell;
pub mod task;
pub mod todos;
pub mod xlsx;

use crate::config::Config;
use crate::journal::Journal;
use crate::llm::Llm;
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

#[derive(Default, Clone, Debug)]
pub struct ToolOutput {
    pub text: String,
    /// data: URLs of images for the model to look at.
    pub images: Vec<String>,
}

impl ToolOutput {
    pub fn text(s: impl Into<String>) -> ToolOutput {
        ToolOutput { text: s.into(), images: vec![] }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Todo {
    pub content: String,
    pub status: String,
}

/// Per-agent mutable state (each subagent has its own).
#[derive(Default)]
pub struct AgentState {
    pub todos: Vec<Todo>,
}

#[derive(Clone, Debug)]
pub enum Event {
    Text(String),
    ToolStart { name: String, args: String },
    /// `output`: the tool's full text result (clipped), for front ends that can show it on demand.
    ToolEnd { name: String, ok: bool, summary: String, output: String },
    Todos(Vec<Todo>),
    Notice(String),
    /// One streamed piece of reasoning or of a tool call: progress only, nothing to print.
    Progress(Stage),
    /// A running tool's live progress, replacing the previous one (an image job's record:
    /// see `buer_models::image::progress_line`).
    ToolStatus(serde_json::Value),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Reasoning,
    ToolCall,
}

pub type EventSink = Arc<dyn Fn(&str, Event) + Send + Sync>;

/// Decides whether a sensitive action may run. Interactive front ends ask the user;
/// unattended runs (cron) refuse.
pub trait Approver: Send + Sync {
    fn approve(&self, action: &str, detail: &str) -> bool;
}

pub struct AutoApprove(pub bool);
impl Approver for AutoApprove {
    fn approve(&self, _: &str, _: &str) -> bool {
        self.0
    }
}

pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> String;
    fn parameters(&self) -> Value;
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput>;
    fn schema(&self) -> Value {
        json!({"type": "function", "function": {"name": self.name(), "description": self.description(), "parameters": self.parameters()}})
    }
}

/// Builds the tool set for a given agent depth (front ends add their own tools, e.g. voice).
pub type ToolFactory = Arc<dyn Fn() -> Vec<Arc<dyn Tool>> + Send + Sync>;

pub struct Runtime {
    pub cfg: Config,
    pub llm: Arc<dyn Llm>,
    pub journal: Journal,
    pub approver: Arc<dyn Approver>,
    pub events: EventSink,
    pub extra_tools: Mutex<Vec<ToolFactory>>,
    /// Working directory for relative paths and shell commands.
    pub cwd: PathBuf,
    pub unattended: bool,
}

pub struct Cx<'a> {
    pub rt: &'a Arc<Runtime>,
    pub state: &'a Mutex<AgentState>,
    pub label: &'a str,
    pub depth: usize,
}

impl Cx<'_> {
    pub fn emit(&self, e: Event) {
        (self.rt.events)(self.label, e)
    }

    /// Resolve a user/model supplied path against the working directory.
    pub fn resolve(&self, p: &str) -> PathBuf {
        let p = p.trim();
        let expanded = if let Some(rest) = p.strip_prefix("~/") { crate::config::home_dir().join(rest) } else if p == "~" { crate::config::home_dir() } else { PathBuf::from(p) };
        let abs = if expanded.is_absolute() { expanded } else { self.rt.cwd.join(expanded) };
        normalize(&abs)
    }

    /// Writes outside the workspace, Buer's home and configured roots need approval.
    pub fn check_writable(&self, path: &Path) -> Result<()> {
        let rt = &self.rt;
        let (approvals, roots) = rt.cfg.live_policy();
        let ok = [&rt.cwd, &rt.cfg.workspace, &rt.cfg.home].into_iter().chain(roots.iter()).any(|r| path.starts_with(normalize(r)));
        if ok || (!rt.unattended && approvals.outside_writes == crate::config::Ask::Allow) {
            return Ok(());
        }
        if rt.approver.approve("write outside allowed folders", &path.display().to_string()) {
            return Ok(());
        }
        bail!("writing {} was not approved (outside the workspace and allowed folders)", path.display())
    }
}

pub fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c.as_os_str()),
        }
    }
    out
}

pub fn arg_str<'a>(args: &'a Value, k: &str) -> Result<&'a str> {
    match args.get(k).and_then(|v| v.as_str()) {
        Some(s) => Ok(s),
        None => bail!("missing string argument `{k}`"),
    }
}

pub fn arg_opt_str<'a>(args: &'a Value, k: &str) -> Option<&'a str> {
    args.get(k).and_then(|v| v.as_str()).filter(|s| !s.is_empty())
}

pub fn arg_u64(args: &Value, k: &str) -> Option<u64> {
    args.get(k).and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)).or_else(|| v.as_str().and_then(|s| s.trim().parse().ok())))
}

pub fn arg_bool(args: &Value, k: &str) -> Option<bool> {
    args.get(k).and_then(|v| v.as_bool().or_else(|| v.as_str().map(|s| s == "true")))
}

/// Keep outputs within a budget, preserving head and tail.
pub fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max * 2 / 3).collect();
    let tail: String = s.chars().rev().take(max / 3).collect::<Vec<_>>().into_iter().rev().collect();
    format!("{head}\n… [{} characters omitted] …\n{tail}", s.chars().count() - head.chars().count() - tail.chars().count())
}

/// The standard tool set (front ends may append more through `Runtime::extra_tools`).
pub fn standard_tools() -> Vec<Arc<dyn Tool>> {
    let mut v: Vec<Arc<dyn Tool>> = vec![Arc::new(todos::WriteTodos), Arc::new(task::Task), Arc::new(task::DefineSubagent)];
    v.extend(fs::tools());
    v.extend(shell::tools());
    v.extend(xlsx::tools());
    v.extend(memory::tools());
    v.extend(schedule::tools());
    v.extend(gui::tools());
    v
}

pub fn all_tools(rt: &Runtime) -> Vec<Arc<dyn Tool>> {
    let mut v = standard_tools();
    let images = crate::models::image_models(&rt.cfg.home);
    if !images.is_empty() {
        v.push(Arc::new(image::GenerateImage { models: images }));
    }
    for f in rt.extra_tools.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        v.extend(f());
    }
    v
}
