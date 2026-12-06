//! `task`: spawn a subagent with fresh context (Deep Agents' context quarantine).

use super::{arg_opt_str, arg_str, Cx, Tool, ToolOutput};
use crate::agent::{Agent, MAX_DEPTH};
use crate::config::SubagentSpec;
use crate::llm::Message;
use crate::prompts;
use anyhow::{bail, Result};
use serde_json::{json, Value};

pub struct Task;

fn builtin(name: &str) -> Option<SubagentSpec> {
    match name {
        "general-purpose" | "general" | "" => Some(SubagentSpec { name: "general-purpose".into(), description: "Any multi-step subtask".into(), prompt: prompts::GENERAL_SUBAGENT.into(), tools: vec![], model: None, max_steps: Some(30) }),
        "verifier" => Some(SubagentSpec {
            name: "verifier".into(),
            description: "Independent check of finished work".into(),
            prompt: prompts::VERIFIER_SUBAGENT.into(),
            tools: ["ls", "read_file", "glob", "grep", "shell", "run_code", "xlsx_read", "xlsx_recalc", "gui_screenshot"].iter().map(|s| s.to_string()).collect(),
            model: None,
            max_steps: Some(20),
        }),
        _ => None,
    }
}

impl Tool for Task {
    fn name(&self) -> &str {
        "task"
    }
    fn description(&self) -> String {
        "Launch a subagent with a fresh context to complete a self-contained subtask and return its final report. Types: `general-purpose` (all tools), `verifier` (independent read-only check of finished work), plus any configured types. The description must be complete and standalone: the subagent cannot see this conversation.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {
            "description": {"type": "string", "description": "Full instructions for the subagent, including file paths and the expected report"},
            "subagent_type": {"type": "string", "description": "general-purpose, verifier, or a configured type"}}, "required": ["description"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        if cx.depth >= MAX_DEPTH {
            bail!("subagents may not nest deeper than {MAX_DEPTH} levels; do this work directly");
        }
        let desc = arg_str(args, "description")?;
        let kind = arg_opt_str(args, "subagent_type").unwrap_or("general-purpose");
        let spec = cx.rt.cfg.subagents.iter().find(|s| s.name == kind).cloned().or_else(|| builtin(kind));
        let Some(spec) = spec else {
            let mut names = vec!["general-purpose".to_string(), "verifier".into()];
            names.extend(cx.rt.cfg.subagents.iter().map(|s| s.name.clone()));
            bail!("unknown subagent_type `{kind}`; available: {}", names.join(", "));
        };
        let label = format!("{}>{}", cx.label, spec.name);
        let mut agent = Agent::sub(cx.rt.clone(), &spec, cx.depth + 1, label);
        let (text, stats) = agent.run(Message::user(desc))?;
        Ok(ToolOutput::text(format!("[{} subagent finished in {} steps, {} tool calls]\n{}", spec.name, stats.steps, stats.tool_calls, if text.trim().is_empty() { "(no report)" } else { text.trim() })))
    }
}
