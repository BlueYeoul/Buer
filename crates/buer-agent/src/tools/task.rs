//! `task`: spawn a subagent with fresh context (Deep Agents' context quarantine).

use super::{arg_opt_str, arg_str, Cx, Tool, ToolOutput};
use crate::agent::{Agent, MAX_DEPTH};
use crate::config::SubagentSpec;
use crate::llm::Message;
use crate::prompts;
use anyhow::{bail, Context, Result};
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
        "Launch a subagent with a fresh context to complete a self-contained subtask and return its final report. Types: `general-purpose` (all tools), `verifier` (independent read-only check of finished work), plus types created with `define_subagent`. The description must be complete and standalone: the subagent cannot see this conversation.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {
            "description": {"type": "string", "description": "Full instructions for the subagent, including file paths and the expected report"},
            "subagent_type": {"type": "string", "description": "general-purpose, verifier, or a defined type"},
            "model": {"type": "string", "enum": ["main", "fast"], "description": "Override the type's model: main (default) or fast (local LFM3-VL)"}}, "required": ["description"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        if cx.depth >= MAX_DEPTH {
            bail!("subagents may not nest deeper than {MAX_DEPTH} levels; do this work directly");
        }
        let desc = arg_str(args, "description")?;
        let kind = arg_opt_str(args, "subagent_type").unwrap_or("general-purpose");
        let types = cx.rt.cfg.subagent_types();
        let spec = types.iter().find(|s| s.name == kind).cloned().or_else(|| builtin(kind));
        let Some(mut spec) = spec else {
            let mut names = vec!["general-purpose".to_string(), "verifier".into()];
            names.extend(types.iter().map(|s| s.name.clone()));
            bail!("unknown subagent_type `{kind}`; available: {}", names.join(", "));
        };
        match arg_opt_str(args, "model") {
            Some("fast") => spec.model = Some(cx.rt.cfg.fast_model.clone()),
            Some("main") => spec.model = None,
            _ => {}
        }
        let label = format!("{}>{}", cx.label, spec.name);
        let mut agent = Agent::sub(cx.rt.clone(), &spec, cx.depth + 1, label);
        let (text, stats) = agent.run(Message::user(desc))?;
        Ok(ToolOutput::text(format!("[{} subagent finished in {} steps, {} tool calls]\n{}", spec.name, stats.steps, stats.tool_calls, if text.trim().is_empty() { "(no report)" } else { text.trim() })))
    }
}

/// `define_subagent`: the agent creates a reusable specialist at runtime (persisted in subagents.json).
pub struct DefineSubagent;

impl Tool for DefineSubagent {
    fn name(&self) -> &str {
        "define_subagent"
    }
    fn description(&self) -> String {
        "Create or replace a reusable subagent type for a specific repetitive job, then run it with `task` (subagent_type = name). It is saved and available in later sessions. Model `fast` runs on the local LFM3-VL-2B (quick, sees images, small: keep tools few and instructions exact); `main` uses the main model.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {
            "name": {"type": "string", "description": "Short kebab-case name"},
            "description": {"type": "string", "description": "One line: what it is for"},
            "instructions": {"type": "string", "description": "Its system prompt: the procedure, output format and an example"},
            "tools": {"type": "array", "items": {"type": "string"}, "description": "Tool names it may use (empty = all)"},
            "model": {"type": "string", "enum": ["fast", "main"]},
            "max_steps": {"type": "integer"},
            "remove": {"type": "boolean", "description": "Delete this type instead"}}, "required": ["name"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let name = arg_str(args, "name")?.trim().to_string();
        if name.is_empty() || builtin(&name).is_some() || !name.chars().all(|c| c.is_alphanumeric() || c == '-' || c == '_') {
            bail!("choose a new name of letters, digits, - or _ (not general-purpose or verifier)");
        }
        let path = cx.rt.cfg.home.join("subagents.json");
        let mut defined: Vec<SubagentSpec> = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        defined.retain(|s| s.name != name);
        if args["remove"].as_bool() == Some(true) {
            std::fs::write(&path, serde_json::to_string_pretty(&defined)?)?;
            return Ok(ToolOutput::text(format!("Removed subagent type `{name}`.")));
        }
        let instructions = arg_str(args, "instructions").context("instructions are required when defining")?;
        let tools: Vec<String> = args["tools"].as_array().map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect()).unwrap_or_default();
        let known: Vec<String> = super::all_tools(cx.rt).iter().map(|t| t.name().to_string()).collect();
        if let Some(bad) = tools.iter().find(|t| !known.contains(t)) {
            bail!("unknown tool `{bad}`; available: {}", known.join(", "));
        }
        let fast = arg_opt_str(args, "model") == Some("fast");
        let spec = SubagentSpec {
            name: name.clone(),
            description: arg_opt_str(args, "description").unwrap_or("").to_string(),
            prompt: instructions.to_string(),
            tools,
            model: fast.then(|| cx.rt.cfg.fast_model.clone()),
            max_steps: args["max_steps"].as_u64().map(|n| n.clamp(1, 60) as usize),
        };
        defined.push(spec);
        std::fs::write(&path, serde_json::to_string_pretty(&defined)?)?;
        Ok(ToolOutput::text(format!("Defined subagent type `{name}` on the {} model. Run it with task(subagent_type=\"{name}\").", if fast { "fast" } else { "main" })))
    }
}
