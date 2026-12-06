//! Long-term memory: `MEMORY.md` (always in the system prompt) plus topic files.

use super::{arg_opt_str, arg_str, Cx, Tool, ToolOutput};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::io::Write;
use std::sync::Arc;

pub fn tools() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(Remember), Arc::new(Recall)]
}

pub struct Remember;
impl Tool for Remember {
    fn name(&self) -> &str {
        "remember"
    }
    fn description(&self) -> String {
        "Save a durable fact about the user, their preferences or ongoing projects to long-term memory (shown in every future session). Keep each fact to one line; do not store secrets.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"fact": {"type": "string"}, "topic": {"type": "string", "description": "optional topic file name for longer notes"}}, "required": ["fact"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let fact = arg_str(args, "fact")?.trim().replace('\n', " ");
        if fact.is_empty() {
            bail!("empty fact");
        }
        if crate::journal::redact(&fact) != fact {
            bail!("that looks like a secret; not stored");
        }
        let dir = cx.rt.cfg.memory_dir();
        std::fs::create_dir_all(&dir)?;
        let file = match arg_opt_str(args, "topic") {
            Some(t) => dir.join(format!("{}.md", t.chars().filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_').collect::<String>())),
            None => dir.join("MEMORY.md"),
        };
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&file)?;
        writeln!(f, "- [{}] {fact}", chrono::Local::now().format("%Y-%m-%d"))?;
        Ok(ToolOutput::text(format!("Remembered in {}", file.display())))
    }
}

pub struct Recall;
impl Tool for Recall {
    fn name(&self) -> &str {
        "recall"
    }
    fn description(&self) -> String {
        "Search long-term memory files for a word or phrase (case-insensitive).".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let q = arg_str(args, "query")?.to_lowercase();
        let mut hits = vec![];
        for e in std::fs::read_dir(cx.rt.cfg.memory_dir())?.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with("._") {
                continue;
            }
            if let Ok(t) = std::fs::read_to_string(e.path()) {
                for l in t.lines().filter(|l| l.to_lowercase().contains(&q)) {
                    hits.push(format!("{name}: {l}"));
                }
            }
        }
        Ok(ToolOutput::text(if hits.is_empty() { "Nothing found in memory.".into() } else { hits.join("\n") }))
    }
}
