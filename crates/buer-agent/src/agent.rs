//! The Deep-Agents loop: model ↔ tools, with planning state, subagents, context compaction
//! and crash isolation for tools.

use crate::config::SubagentSpec;
use crate::llm::{Delta, Llm, Message, Reply, ToolCall};
use crate::prompts;
use crate::tools::{self, clip, AgentState, Cx, Event, Runtime, Tool, ToolOutput};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex};

pub struct Agent {
    pub rt: Arc<Runtime>,
    pub llm: Arc<dyn Llm>,
    pub tools: Vec<Arc<dyn Tool>>,
    pub messages: Vec<Message>,
    pub state: Mutex<AgentState>,
    pub label: String,
    pub depth: usize,
    pub max_steps: usize,
}

#[derive(Debug, Default, Clone)]
pub struct RunStats {
    pub steps: usize,
    pub tool_calls: usize,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

pub const MAX_DEPTH: usize = 2;

impl Agent {
    pub fn main(rt: Arc<Runtime>, extra_prompt: &str) -> Agent {
        let system = prompts::main_system(&rt.cfg, &rt.cwd, extra_prompt);
        let tools = tools::all_tools(&rt);
        Agent { llm: rt.llm.clone(), max_steps: rt.cfg.max_steps, rt, tools, messages: vec![Message::system(system)], state: Mutex::default(), label: "buer".into(), depth: 0 }
    }

    /// A subagent with fresh context. `spec` selects prompt, tools and model.
    pub fn sub(rt: Arc<Runtime>, spec: &SubagentSpec, depth: usize, label: String) -> Agent {
        let all = tools::all_tools(&rt);
        let tools: Vec<Arc<dyn Tool>> = all
            .into_iter()
            .filter(|t| if spec.tools.is_empty() { t.name() != "task" || depth < MAX_DEPTH } else { spec.tools.iter().any(|n| n == t.name()) && (t.name() != "task" || depth < MAX_DEPTH) })
            .collect();
        let llm: Arc<dyn Llm> = match &spec.model {
            Some(m) => crate::llm::client_for(m),
            None => rt.llm.clone(),
        };
        let system = format!("{}\n\nWorking directory: {}\nDate: {}", spec.prompt, rt.cwd.display(), chrono::Local::now().format("%Y-%m-%d %H:%M"));
        Agent { llm, max_steps: spec.max_steps.unwrap_or(30), rt, tools, messages: vec![Message::system(system)], state: Mutex::default(), label, depth }
    }

    fn emit(&self, e: Event) {
        (self.rt.events)(&self.label, e)
    }

    fn schemas(&self) -> Vec<Value> {
        self.tools.iter().map(|t| t.schema()).collect()
    }

    fn call_tool(&self, call: &ToolCall) -> (bool, ToolOutput) {
        let Some(tool) = self.tools.iter().find(|t| t.name() == call.name) else {
            let names: Vec<&str> = self.tools.iter().map(|t| t.name()).collect();
            return (false, ToolOutput::text(format!("Error: unknown tool `{}`. Available: {}", call.name, names.join(", "))));
        };
        let args: Value = match serde_json::from_str(&call.arguments) {
            Ok(v @ Value::Object(_)) => v,
            Ok(Value::Null) => json!({}),
            Ok(other) => return (false, ToolOutput::text(format!("Error: arguments must be a JSON object, got {other}"))),
            Err(e) => return (false, ToolOutput::text(format!("Error: invalid JSON arguments ({e}). Send valid JSON matching the schema."))),
        };
        self.emit(Event::ToolStart { name: call.name.clone(), args: clip(&call.arguments, 400) });
        let cx = Cx { rt: &self.rt, state: &self.state, label: &self.label, depth: self.depth };
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| tool.run(&args, &cx)));
        let (ok, out) = match result {
            Ok(Ok(o)) => (true, o),
            Ok(Err(e)) => (false, ToolOutput::text(format!("Error: {e:#}"))),
            Err(p) => {
                let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                (false, ToolOutput::text(format!("Error: the tool crashed ({msg}); the agent recovered")))
            }
        };
        let summary: String = out.text.lines().next().unwrap_or("").chars().take(160).collect();
        self.emit(Event::ToolEnd { name: call.name.clone(), ok, summary, output: clip(&out.text, 20_000) });
        self.rt.journal.record("tool", json!({"agent": self.label, "tool": call.name, "args": clip(&call.arguments, 4000), "ok": ok, "result": clip(&out.text, 4000)}));
        (ok, out)
    }

    /// Store oversized results in a file and give the model a clipped view plus the path.
    fn spill(&self, name: &str, mut out: ToolOutput) -> ToolOutput {
        const LIMIT: usize = 24_000;
        if out.text.chars().count() > LIMIT {
            let dir = self.rt.cfg.home.join("outputs");
            let _ = std::fs::create_dir_all(&dir);
            let path = dir.join(format!("{}-{name}.txt", chrono::Local::now().format("%Y%m%d-%H%M%S%3f")));
            if std::fs::write(&path, &out.text).is_ok() {
                out.text = format!("{}\n[full output saved to {} — use read_file with offset/limit to see more]", clip(&out.text, LIMIT), path.display());
            } else {
                out.text = clip(&out.text, LIMIT);
            }
        }
        out
    }

    fn compact(&mut self) -> Result<()> {
        // keep the system prompt and the recent tail starting at a user turn
        let n = self.messages.len();
        let cut = (1..n.saturating_sub(6)).rev().find(|&i| matches!(self.messages[i], Message::User { .. }));
        let Some(cut) = cut.filter(|&c| c > 2) else { return Ok(()) };
        let transcript: String = self.messages[1..cut]
            .iter()
            .map(|m| match m {
                Message::User { content, .. } => format!("USER: {content}"),
                Message::Assistant { content, tool_calls } => format!("ASSISTANT: {content}{}", tool_calls.iter().map(|c| format!("\n  -> {}({})", c.name, clip(&c.arguments, 300))).collect::<String>()),
                Message::Tool { name, content, .. } => format!("TOOL {name}: {}", clip(content, 800)),
                Message::System { .. } => String::new(),
            })
            .collect::<Vec<_>>()
            .join("\n");
        let req = vec![Message::system(prompts::COMPACT), Message::user(clip(&transcript, 60_000))];
        let summary = self.llm.chat(&req, &[], &mut |_| {})?.content;
        let tail = self.messages.split_off(cut);
        self.messages.truncate(1);
        let mut tail = tail.into_iter();
        if let Some(Message::User { content, images }) = tail.next() {
            self.messages.push(Message::User { content: format!("[Summary of earlier conversation]\n{summary}\n\n[Current message]\n{content}"), images });
        }
        self.messages.extend(tail);
        self.emit(Event::Notice(format!("compacted {cut} earlier messages")));
        Ok(())
    }

    fn chat(&self, with_tools: bool) -> Result<Reply> {
        let schemas = if with_tools { self.schemas() } else { vec![] };
        let rt = self.rt.clone();
        let label = self.label.clone();
        self.llm.chat(&self.messages, &schemas, &mut |d| {
            let e = match d {
                Delta::Text(t) => Event::Text(t.to_string()),
                Delta::Reasoning(_) => Event::Progress(tools::Stage::Reasoning),
                Delta::ToolCall(_) => Event::Progress(tools::Stage::ToolCall),
            };
            (rt.events)(&label, e)
        })
    }

    /// Run one user turn to completion and return the final answer.
    pub fn run(&mut self, input: Message) -> Result<(String, RunStats)> {
        let mut stats = RunStats::default();
        self.rt.journal.record("turn", json!({"agent": self.label, "input": clip(input.text(), 8000)}));
        self.messages.push(input);
        let mut nudged = false;
        loop {
            if stats.steps >= self.max_steps {
                self.messages.push(Message::user("You have reached the step limit. Stop using tools and report what you completed, what remains, and why."));
                let r = self.chat(false)?;
                stats.prompt_tokens = r.prompt_tokens;
                self.messages.push(Message::Assistant { content: r.content.clone(), tool_calls: vec![] });
                return Ok((r.content, stats));
            }
            let reply = match crate::interrupt::check().and_then(|_| self.chat(true)) {
                Ok(r) => r,
                Err(e) if crate::interrupt::is(&e) => {
                    self.messages.push(Message::Assistant { content: "(interrupted by the user)".into(), tool_calls: vec![] });
                    self.rt.journal.record("interrupted", json!({"agent": self.label, "steps": stats.steps}));
                    return Err(e);
                }
                Err(e) => return Err(e),
            };
            stats.steps += 1;
            stats.prompt_tokens = reply.prompt_tokens;
            stats.completion_tokens += reply.completion_tokens;
            let calls = reply.tool_calls.clone();
            self.messages.push(Message::Assistant { content: reply.content.clone(), tool_calls: calls.clone() });
            if calls.is_empty() {
                if reply.content.trim().is_empty() && !nudged {
                    nudged = true;
                    self.messages.push(Message::user("(Your last reply was empty. Continue: either call a tool or give your final answer.)"));
                    continue;
                }
                self.rt.journal.record("answer", json!({"agent": self.label, "text": clip(&reply.content, 8000), "steps": stats.steps}));
                return Ok((reply.content, stats));
            }
            stats.tool_calls += calls.len();
            let results: Vec<(bool, ToolOutput)> = if calls.len() > 1 && calls.iter().all(|c| c.name == "task") {
                let this: &Agent = self;
                let flag = crate::interrupt::current();
                std::thread::scope(|s| {
                    let hs: Vec<_> = calls.iter().map(|c| {
                        let flag = flag.clone();
                        s.spawn(move || crate::interrupt::scoped(flag, || this.call_tool(c)))
                    }).collect();
                    hs.into_iter().map(|h| h.join().unwrap_or_else(|_| (false, ToolOutput::text("Error: subagent thread crashed")))).collect()
                })
            } else {
                calls.iter().map(|c| if crate::interrupt::requested() { (false, ToolOutput::text("Not run: the user interrupted the turn.")) } else { self.call_tool(c) }).collect()
            };
            for (c, (_, out)) in calls.iter().zip(results) {
                let out = self.spill(&c.name, out);
                self.messages.push(Message::Tool { tool_call_id: c.id.clone(), name: c.name.clone(), content: out.text, images: out.images });
            }
            // Old screenshots are expensive; keep only the latest two images in context.
            let mut seen = 0;
            for m in self.messages.iter_mut().rev() {
                if let Message::Tool { images, content, .. } = m {
                    if !images.is_empty() {
                        seen += 1;
                        if seen > 2 {
                            images.clear();
                            content.push_str("\n[older screenshot removed from context]");
                        }
                    }
                }
            }
            if crate::interrupt::requested() {
                self.rt.journal.record("interrupted", json!({"agent": self.label, "steps": stats.steps}));
                return Err(crate::interrupt::Interrupted.into());
            }
            if reply.prompt_tokens > self.rt.cfg.compact_tokens {
                if let Err(e) = self.compact() {
                    self.emit(Event::Notice(format!("compaction failed: {e}")));
                }
            }
        }
    }

    pub fn todos(&self) -> Vec<tools::Todo> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).todos.clone()
    }

    pub fn save_session(&self, path: &std::path::Path) -> Result<()> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(path, serde_json::to_vec_pretty(&self.messages)?)?;
        Ok(())
    }

    pub fn load_session(&mut self, path: &std::path::Path) -> Result<()> {
        let msgs: Vec<Message> = serde_json::from_slice(&std::fs::read(path)?)?;
        if msgs.is_empty() {
            bail!("empty session");
        }
        // keep the fresh system prompt, restore the conversation
        self.messages.truncate(1);
        self.messages.extend(msgs.into_iter().skip(1));
        Ok(())
    }
}
