//! `schedule`: let the agent create, list and remove its own recurring jobs.

use super::{arg_bool, arg_opt_str, arg_str, Cx, Tool, ToolOutput};
use crate::cron::Store;
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::sync::Arc;

pub fn tools() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(ScheduleTool)]
}

pub struct ScheduleTool;
impl Tool for ScheduleTool {
    fn name(&self) -> &str {
        "schedule"
    }
    fn description(&self) -> String {
        "Manage scheduled jobs that Buer runs unattended (the daemon `buer daemon` must be running). action=add needs name, schedule and prompt; schedule is a cron expression (`0 9 * * mon-fri`), an interval (`every 30m`, `every 2h`) or a one-shot (`at 2026-12-07 09:00`, `at 18:30`). The prompt must be complete instructions. Other actions: list, remove, pause, resume (by id or name).".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {
            "action": {"type": "string", "enum": ["add", "list", "remove", "pause", "resume"]},
            "name": {"type": "string"}, "schedule": {"type": "string"}, "prompt": {"type": "string"},
            "speak": {"type": "boolean", "description": "read the result aloud when done"}, "id": {"type": "string"}}, "required": ["action"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let store = Store::new(&cx.rt.cfg.home);
        let id = || arg_opt_str(args, "id").or_else(|| arg_opt_str(args, "name")).map(String::from).ok_or_else(|| anyhow::anyhow!("give `id` or `name`"));
        let text = match arg_str(args, "action")? {
            "add" => {
                if cx.rt.unattended {
                    bail!("scheduled runs may not create new schedules");
                }
                let j = store.add(arg_str(args, "name")?, arg_str(args, "schedule")?, arg_str(args, "prompt")?, arg_bool(args, "speak").unwrap_or(false), Some(cx.rt.cwd.clone()))?;
                format!("Scheduled `{}` ({}) — next run {}", j.name, j.id, j.next_run.map(|t| t.format("%Y-%m-%d %H:%M").to_string()).unwrap_or_default())
            }
            "list" => {
                let jobs = store.load()?;
                if jobs.is_empty() {
                    "No scheduled jobs.".into()
                } else {
                    jobs.iter().map(|j| format!("{} `{}` [{}] {} next={} last={}\n    {}", j.id, j.name, if j.enabled { "on" } else { "off" }, j.schedule,
                        j.next_run.map(|t| t.format("%m-%d %H:%M").to_string()).unwrap_or("-".into()), j.last_status.clone().unwrap_or("-".into()), j.prompt.chars().take(120).collect::<String>())).collect::<Vec<_>>().join("\n")
                }
            }
            "remove" => if store.remove(&id()?)? { "Removed.".into() } else { "No such job.".into() },
            "pause" => if store.set_enabled(&id()?, false)? { "Paused.".into() } else { "No such job.".into() },
            "resume" => if store.set_enabled(&id()?, true)? { "Resumed.".into() } else { "No such job.".into() },
            other => bail!("unknown action {other}"),
        };
        Ok(ToolOutput::text(text))
    }
}
