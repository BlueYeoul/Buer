//! Agent loop behaviour with a scripted model (no network).
use anyhow::Result;
use buer_agent::agent::Agent;
use buer_agent::config::Config;
use buer_agent::journal::Journal;
use buer_agent::llm::{Delta, Llm, Message, Reply, ToolCall};
use buer_agent::tools::{AutoApprove, Cx, Event, Runtime, Tool, ToolOutput};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

/// Replies are chosen by the last message so parallel subagents get their own script.
struct Scripted {
    f: Box<dyn Fn(&[Message], &[Value]) -> Reply + Send + Sync>,
    calls: Mutex<usize>,
}
impl Llm for Scripted {
    fn chat(&self, m: &[Message], t: &[Value], on: &mut dyn FnMut(Delta)) -> Result<Reply> {
        *self.calls.lock().unwrap() += 1;
        let r = (self.f)(m, t);
        on(Delta::Text(&r.content));
        Ok(r)
    }
    fn name(&self) -> String {
        "scripted".into()
    }
}

fn call(name: &str, args: Value) -> Reply {
    Reply { tool_calls: vec![ToolCall { id: format!("c-{name}"), name: name.into(), arguments: args.to_string() }], prompt_tokens: 100, ..Default::default() }
}
fn say(t: &str) -> Reply {
    Reply { content: t.into(), prompt_tokens: 100, ..Default::default() }
}

fn runtime(llm: Arc<dyn Llm>, events: Arc<Mutex<Vec<(String, String)>>>) -> (Arc<Runtime>, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("buer-loop-{}-{}", std::process::id(), rand_suffix()));
    let cfg = Config::load_from(&dir).unwrap();
    let ev = events.clone();
    let rt = Runtime {
        journal: Journal::new(dir.join("journal")),
        cwd: cfg.workspace.clone(),
        cfg,
        llm,
        approver: Arc::new(AutoApprove(false)),
        events: Arc::new(move |label: &str, e: Event| {
            let s = match e { Event::ToolStart { name, .. } => format!("start:{name}"), Event::ToolEnd { name, ok, .. } => format!("end:{name}:{ok}"), Event::Todos(t) => format!("todos:{}", t.len()), Event::Text(_) | Event::Progress(_) | Event::ToolStatus(_) => return, Event::Notice(n) => format!("notice:{n}") };
            ev.lock().unwrap().push((label.to_string(), s));
        }),
        extra_tools: Mutex::new(vec![]),
        unattended: false,
    };
    (Arc::new(rt), dir)
}

fn rand_suffix() -> u128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
}

fn last_user_or_tool(m: &[Message]) -> String {
    m.last().map(|m| m.text().to_string()).unwrap_or_default()
}

#[test]
fn plans_writes_verifies_and_answers() {
    let events = Arc::new(Mutex::new(vec![]));
    let llm = Arc::new(Scripted {
        calls: Mutex::new(0),
        f: Box::new(|m, tools| {
            assert!(tools.iter().any(|t| t["function"]["name"] == "write_todos"));
            let n = m.iter().filter(|x| matches!(x, Message::Assistant { .. })).count();
            match n {
                0 => call("write_todos", json!({"todos": [{"content": "write file", "status": "in_progress"}, {"content": "check", "status": "pending"}]})),
                1 => call("write_file", json!({"path": "notes/a.txt", "content": "hello\nworld\n"})),
                2 => call("edit_file", json!({"path": "notes/a.txt", "old_string": "world", "new_string": "buer"})),
                3 => call("read_file", json!({"path": "notes/a.txt"})),
                4 => {
                    assert!(last_user_or_tool(m).contains("buer"), "read_file result should show the edit");
                    call("write_todos", json!({"todos": [{"content": "write file", "status": "completed"}, {"content": "check", "status": "completed"}]}))
                }
                _ => say("Done: notes/a.txt says hello buer."),
            }
        }),
    });
    let (rt, dir) = runtime(llm, events.clone());
    let mut a = Agent::main(rt.clone(), "");
    let (text, stats) = a.run(Message::user("make a note")).unwrap();
    assert_eq!(text, "Done: notes/a.txt says hello buer.");
    assert_eq!(stats.tool_calls, 5);
    assert_eq!(std::fs::read_to_string(rt.cfg.workspace.join("notes/a.txt")).unwrap(), "hello\nbuer\n");
    assert!(a.todos().iter().all(|t| t.status == "completed"));
    let ev = events.lock().unwrap();
    assert!(ev.iter().any(|(_, e)| e == "todos:2"));
    assert!(std::fs::read_dir(dir.join("journal")).unwrap().count() >= 1);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn recovers_from_bad_calls_and_crashing_tools() {
    struct Boom;
    impl Tool for Boom {
        fn name(&self) -> &str { "boom" }
        fn description(&self) -> String { "panics".into() }
        fn parameters(&self) -> Value { json!({"type": "object"}) }
        fn run(&self, _: &Value, _: &Cx) -> Result<ToolOutput> { panic!("kaboom") }
    }
    let events = Arc::new(Mutex::new(vec![]));
    let llm = Arc::new(Scripted {
        calls: Mutex::new(0),
        f: Box::new(|m, _| {
            let n = m.iter().filter(|x| matches!(x, Message::Assistant { .. })).count();
            let last = last_user_or_tool(m);
            match n {
                0 => Reply { tool_calls: vec![ToolCall { id: "x".into(), name: "read_file".into(), arguments: "{not json".into() }], ..Default::default() },
                1 => { assert!(last.contains("invalid JSON")); call("no_such_tool", json!({})) }
                2 => { assert!(last.contains("unknown tool")); call("boom", json!({})) }
                3 => { assert!(last.contains("crashed") && last.contains("kaboom")); call("edit_file", json!({"path": "missing.txt", "old_string": "a", "new_string": "b"})) }
                4 => { assert!(last.starts_with("Error:")); call("shell", json!({"command": "rm -rf /tmp/buer-should-not-run"})) }
                5 => { assert!(last.contains("not approve"), "{last}"); say("") }
                _ => say("recovered"),
            }
        }),
    });
    let (rt, dir) = runtime(llm, events);
    rt.extra_tools.lock().unwrap().push(Arc::new(|| vec![Arc::new(Boom) as Arc<dyn Tool>]));
    let mut a = Agent::main(rt, "");
    let (text, _) = a.run(Message::user("go")).unwrap();
    assert_eq!(text, "recovered", "empty reply should be nudged once");
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn parallel_subagents_have_isolated_context() {
    let events = Arc::new(Mutex::new(vec![]));
    let seen_main_in_sub = Arc::new(Mutex::new(false));
    let flag = seen_main_in_sub.clone();
    let llm = Arc::new(Scripted {
        calls: Mutex::new(0),
        f: Box::new(move |m, _| {
            let system = m[0].text();
            if system.starts_with("You are a Buer subagent") {
                // a subagent: must not see the parent's conversation
                if m.iter().any(|x| x.text().contains("SECRET-PARENT-CONTEXT")) {
                    *flag.lock().unwrap() = true;
                }
                let task = m[1].text().to_string();
                if m.len() == 2 {
                    let file = if task.contains("alpha") { "alpha.txt" } else { "beta.txt" };
                    return call("write_file", json!({"path": file, "content": task}));
                }
                return say(&format!("wrote file for: {task}"));
            }
            let n = m.iter().filter(|x| matches!(x, Message::Assistant { .. })).count();
            match n {
                0 => Reply {
                    tool_calls: vec![
                        ToolCall { id: "t1".into(), name: "task".into(), arguments: json!({"description": "alpha job"}).to_string() },
                        ToolCall { id: "t2".into(), name: "task".into(), arguments: json!({"description": "beta job"}).to_string() },
                    ],
                    ..Default::default()
                },
                _ => {
                    let reports: Vec<&Message> = m.iter().filter(|x| matches!(x, Message::Tool { .. })).collect();
                    assert_eq!(reports.len(), 2);
                    assert!(reports[0].text().contains("alpha job") && reports[1].text().contains("beta job"));
                    say("both done")
                }
            }
        }),
    });
    let (rt, dir) = runtime(llm, events.clone());
    let mut a = Agent::main(rt.clone(), "");
    let (text, _) = a.run(Message::user("SECRET-PARENT-CONTEXT: run two jobs")).unwrap();
    assert_eq!(text, "both done");
    assert!(!*seen_main_in_sub.lock().unwrap(), "subagent saw parent context");
    assert!(rt.cfg.workspace.join("alpha.txt").exists() && rt.cfg.workspace.join("beta.txt").exists());
    assert!(events.lock().unwrap().iter().any(|(l, _)| l == "buer>general-purpose"));
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn step_limit_forces_a_summary() {
    let events = Arc::new(Mutex::new(vec![]));
    let llm = Arc::new(Scripted {
        calls: Mutex::new(0),
        f: Box::new(|m, tools| {
            if tools.is_empty() {
                return say("stopped at limit");
            }
            let _ = m;
            call("ls", json!({}))
        }),
    });
    let (rt, dir) = runtime(llm.clone(), events);
    let mut a = Agent::main(rt, "");
    a.max_steps = 3;
    let (text, stats) = a.run(Message::user("loop forever")).unwrap();
    assert_eq!(text, "stopped at limit");
    assert_eq!(stats.steps, 3);
    std::fs::remove_dir_all(dir).ok();
}

#[test]
fn compaction_keeps_recent_turns() {
    let events = Arc::new(Mutex::new(vec![]));
    let llm = Arc::new(Scripted {
        calls: Mutex::new(0),
        f: Box::new(|m, tools| {
            if tools.is_empty() {
                return say("SUMMARY-OF-EARLIER");
            }
            let mut r = say(&format!("answer {}", m.len()));
            r.prompt_tokens = 50_000; // over the default threshold
            if matches!(m.last(), Some(Message::User { content, .. }) if content.contains("use a tool")) {
                r = call("ls", json!({}));
                r.prompt_tokens = 50_000;
            }
            r
        }),
    });
    let (rt, dir) = runtime(llm, events.clone());
    let mut a = Agent::main(rt, "");
    for i in 0..6 {
        a.run(Message::user(format!("turn {i}"))).unwrap();
    }
    a.run(Message::user("use a tool now")).unwrap();
    assert!(a.messages.iter().any(|m| m.text().contains("SUMMARY-OF-EARLIER")), "compaction did not run");
    assert!(!a.messages.iter().any(|m| m.text() == "turn 0"), "old turns should be summarised");
    assert!(events.lock().unwrap().iter().any(|(_, e)| e.starts_with("notice:compacted")));
    std::fs::remove_dir_all(dir).ok();
}

/// `approvals.risky_commands = allow` (written by `buer setup`) applies to a running session
/// at once; unattended runs still refuse.
#[test]
fn risky_command_policy_is_read_live() {
    let seen = Arc::new(Mutex::new(String::new()));
    let s2 = seen.clone();
    let llm: Arc<dyn Llm> = Arc::new(Scripted {
        calls: Mutex::new(0),
        f: Box::new(move |m, _| match m.last() {
            Some(Message::Tool { content, .. }) => {
                *s2.lock().unwrap() = content.clone();
                say("done")
            }
            _ => call("shell", json!({"command": "echo allowed-ran # sudo"})),
        }),
    });
    let shell_result = |rt: &Arc<Runtime>| -> String {
        Agent::main(rt.clone(), "").run(Message::user("go")).unwrap();
        seen.lock().unwrap().clone()
    };
    let (rt, dir) = runtime(llm, Arc::new(Mutex::new(vec![])));
    assert!(shell_result(&rt).contains("not approve"), "asks (and AutoApprove(false) says no) by default");
    Config::patch_file(&dir, |o| {
        o.insert("approvals".into(), json!({"risky_commands": "allow"}));
    })
    .unwrap();
    assert!(shell_result(&rt).contains("allowed-ran"), "the same session now runs it without asking");
    let unattended = Arc::new(Runtime { unattended: true, ..Arc::try_unwrap(rt).ok().unwrap() });
    assert!(shell_result(&unattended).contains("unattended"), "cron still refuses");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_scoped_interrupt_stops_one_turn_and_the_next_turn_continues_it() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let events = Arc::new(Mutex::new(vec![]));
    let flag = Arc::new(AtomicBool::new(false));
    let f2 = flag.clone();
    let llm = Arc::new(Scripted {
        calls: Mutex::new(0),
        f: Box::new(move |m, _| {
            let text: Vec<String> = m.iter().map(|x| x.text().to_string()).collect();
            if text.iter().any(|t| t.contains("and make it blue")) {
                // The continuing turn sees the first request and the work already done.
                assert!(text.iter().any(|t| t == "draw a fox"), "{text:?}");
                assert!(m.iter().any(|x| matches!(x, Message::Tool { .. })), "earlier tool results kept");
                return say("one answer: a blue fox");
            }
            // First turn: a new message arrives during the second tool call.
            if m.iter().filter(|x| matches!(x, Message::Tool { .. })).count() == 1 {
                f2.store(true, Ordering::SeqCst);
            }
            call("ls", json!({}))
        }),
    });
    let (rt, dir) = runtime(llm, events);
    let mut a = Agent::main(rt, "");
    let r = buer_agent::interrupt::scoped(Some(flag.clone()), || {
        // The flag is this conversation's only: another thread does not see it.
        let other = std::thread::spawn(|| buer_agent::interrupt::requested());
        let r = a.run(Message::user("draw a fox"));
        assert!(!other.join().unwrap());
        r
    });
    assert!(buer_agent::interrupt::is(&r.unwrap_err()));
    assert!(!buer_agent::interrupt::requested(), "the scope ended with the call");
    flag.store(false, Ordering::SeqCst);
    let (text, _) = buer_agent::interrupt::scoped(Some(flag), || a.run(Message::user("(more) and make it blue"))).unwrap();
    assert_eq!(text, "one answer: a blue fox");
    std::fs::remove_dir_all(dir).ok();
}
