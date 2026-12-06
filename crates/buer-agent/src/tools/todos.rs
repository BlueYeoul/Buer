//! `write_todos`: the planning tool of the Deep Agents pattern.

use super::{Cx, Event, Todo, Tool, ToolOutput};
use anyhow::{bail, Result};
use serde_json::{json, Value};

pub struct WriteTodos;

pub fn render(todos: &[Todo]) -> String {
    if todos.is_empty() {
        return "(no todos)".into();
    }
    todos
        .iter()
        .enumerate()
        .map(|(i, t)| format!("{}. [{}] {}", i + 1, match t.status.as_str() { "completed" => "x", "in_progress" => "~", _ => " " }, t.content))
        .collect::<Vec<_>>()
        .join("\n")
}

impl Tool for WriteTodos {
    fn name(&self) -> &str {
        "write_todos"
    }
    fn description(&self) -> String {
        "Create or replace your task plan. Use it for any request that needs 3 or more steps: list the steps, mark exactly one `in_progress` while you work on it, and mark steps `completed` as soon as they are done. Send the whole list every time.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"todos": {"type": "array", "items": {"type": "object", "properties": {
            "content": {"type": "string", "description": "Short imperative description of the step"},
            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}}, "required": ["content", "status"]}}}, "required": ["todos"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let todos: Vec<Todo> = match args.get("todos") {
            Some(Value::String(s)) => serde_json::from_str(s)?,
            Some(v) => serde_json::from_value(v.clone())?,
            None => bail!("missing `todos`"),
        };
        for t in &todos {
            if !["pending", "in_progress", "completed"].contains(&t.status.as_str()) {
                bail!("invalid status `{}` (use pending, in_progress or completed)", t.status);
            }
        }
        let active = todos.iter().filter(|t| t.status == "in_progress").count();
        let text = render(&todos);
        cx.state.lock().unwrap_or_else(|e| e.into_inner()).todos = todos.clone();
        cx.emit(Event::Todos(todos));
        let note = if active > 1 { "\nNote: keep only one step in_progress at a time." } else { "" };
        Ok(ToolOutput::text(format!("Plan updated:\n{text}{note}")))
    }
}
