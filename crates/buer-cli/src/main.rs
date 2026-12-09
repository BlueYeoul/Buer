//! `buer`: a local, always-available assistant agent.

mod discord;
mod discord_auto;
mod models;
mod service;
mod setup;
mod tui;
mod voice;

use anyhow::{bail, Context, Result};
use buer_agent::agent::Agent;
use buer_agent::config::Config;
use buer_agent::cron::Store;
use buer_agent::journal::Journal;
use buer_agent::llm::{Llm, Message, OpenAiClient};
use buer_agent::tools::{self, Approver, Event, Runtime, Tool};
use serde_json::json;
use std::io::{BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use voice::Voice;

const HELP: &str = "buer — local personal agent (Deep Agents harness, local Qwen, voice)

USAGE
  buer                         interactive chat (same as `buer chat`)
  buer chat [--resume]         chat; --resume continues the last session
  buer run \"task\" [--json] [--yes] [--cwd DIR]
                               run one task to completion and print the answer
  buer voice [--text]          talk with Buer (microphone → Whisper → agent → Supertonic)
  buer say \"text\" [--voice F1] [--lang ko] [--out file.wav]
  buer listen [file.wav] [--lang ko]   transcribe a file, or one utterance from the microphone
  buer daemon                  run scheduled jobs and the model scheduler (keep running)
  buer models [status|serve|preload|unload|image|enable|manage|budget]
                               memory-budgeted model loading (see `buer models help`)
  buer cron list | add NAME \"SCHEDULE\" \"PROMPT\" [--speak] | rm ID | pause ID | resume ID | run ID
  buer discord                 run the Discord bot (owner-only; see `buer discord help`)
  buer service install         start buer daemon (and the Discord bot) at login; uninstall | status
  buer setup                   macOS permissions (one grant for Buer.app), approvals, writable folders
  buer doctor                  check model server, helper, permissions and speech models
  buer tools                   list the agent's tools

Options: --cwd DIR sets the working directory (default: current directory for chat/run).
Config: ~/.buer/config.json (BUER_HOME overrides ~/.buer). Model: BUER_API_BASE / BUER_MODEL.";

struct TtyApprover {
    auto_yes: bool,
}
impl Approver for TtyApprover {
    fn approve(&self, action: &str, detail: &str) -> bool {
        if self.auto_yes {
            return true;
        }
        let Ok(tty) = std::fs::OpenOptions::new().read(true).write(true).open("/dev/tty") else { return false };
        let mut w = &tty;
        let _ = write!(w, "\n\x1b[33m⚠ Buer wants to: {action}\n  {detail}\n  Allow? [y/N] \x1b[0m");
        let _ = w.flush();
        let mut line = String::new();
        let _ = std::io::BufReader::new(&tty).read_line(&mut line);
        matches!(line.trim().to_lowercase().as_str(), "y" | "yes" | "ㅛ" | "네" | "응")
    }
}

fn arg_value(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn has(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// Positional arguments (skipping `--flag value` pairs for known value flags).
fn positionals(args: &[String]) -> Vec<String> {
    let valued = ["--cwd", "--voice", "--lang", "--out", "--model"];
    let mut out = vec![];
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
            continue;
        }
        if valued.contains(&a.as_str()) {
            skip = true;
            continue;
        }
        if a.starts_with("--") {
            continue;
        }
        out.push(a.clone());
    }
    out
}

struct Printer {
    json: bool,
    in_text: Mutex<bool>,
}

impl Printer {
    fn sink(self: &Arc<Self>) -> tools::EventSink {
        let p = self.clone();
        Arc::new(move |label: &str, e: Event| p.show(label, e))
    }
    fn show(&self, label: &str, e: Event) {
        if self.json {
            return;
        }
        let sub = label != "buer";
        let mut in_text = self.in_text.lock().unwrap_or_else(|e| e.into_inner());
        let mut err = std::io::stderr();
        match e {
            Event::Text(t) if !sub => {
                print!("{t}");
                let _ = std::io::stdout().flush();
                *in_text = true;
                return;
            }
            Event::Text(_) | Event::Progress(_) | Event::ToolStatus(_) => return,
            _ => {}
        }
        if *in_text {
            println!();
            *in_text = false;
        }
        let tag = if sub { format!("\x1b[35m[{}]\x1b[0m ", label.trim_start_matches("buer>")) } else { String::new() };
        let _ = match e {
            Event::ToolStart { name, args } => writeln!(err, "{tag}\x1b[2m→ {name} {}\x1b[0m", args.chars().take(160).collect::<String>().replace('\n', " ")),
            Event::ToolEnd { name, ok, summary, .. } => writeln!(err, "{tag}\x1b[2m{} {name}: {}\x1b[0m", if ok { "✓" } else { "✗" }, summary),
            Event::Todos(t) => writeln!(err, "{tag}\x1b[36m{}\x1b[0m", tools::todos::render(&t)),
            Event::Notice(n) => writeln!(err, "{tag}\x1b[2m({n})\x1b[0m"),
            Event::Text(_) | Event::Progress(_) | Event::ToolStatus(_) => Ok(()),
        };
    }
}

fn runtime(cfg: Config, cwd: PathBuf, approver: Arc<dyn Approver>, events: tools::EventSink, unattended: bool, voice: Option<Arc<Voice>>) -> Arc<Runtime> {
    let llm: Arc<dyn Llm> = buer_agent::llm::client_for(&cfg.model);
    let rt = Runtime { journal: Journal::new(cfg.home.join("journal")), llm, approver, events, extra_tools: Mutex::new(vec![]), cwd, unattended, cfg };
    if let Some(v) = voice {
        rt.extra_tools.lock().unwrap().push(Arc::new(move || vec![Arc::new(voice::SpeakTool(v.clone())) as Arc<dyn Tool>, Arc::new(voice::TranscribeTool(v.clone()))]));
    }
    Arc::new(rt)
}

fn cwd_from(args: &[String]) -> Result<PathBuf> {
    Ok(match arg_value(args, "--cwd") {
        Some(d) => std::fs::canonicalize(&d).with_context(|| format!("--cwd {d}"))?,
        None => std::env::current_dir()?,
    })
}

fn cmd_run(cfg: Config, args: &[String]) -> Result<()> {
    let task = positionals(args).join(" ");
    if task.trim().is_empty() {
        bail!("usage: buer run \"task\"");
    }
    let json = has(args, "--json");
    let printer = Arc::new(Printer { json, in_text: Mutex::new(false) });
    let v = Voice::new(cfg.clone());
    let rt = runtime(cfg, cwd_from(args)?, Arc::new(TtyApprover { auto_yes: has(args, "--yes") }), printer.sink(), false, Some(v));
    let mut agent = Agent::main(rt, "");
    let started = std::time::Instant::now();
    let (text, stats) = agent.run(Message::user(task))?;
    if json {
        println!("{}", json!({"text": text, "steps": stats.steps, "tool_calls": stats.tool_calls, "prompt_tokens": stats.prompt_tokens, "seconds": started.elapsed().as_secs_f64(), "todos": agent.todos()}));
    } else {
        println!();
    }
    Ok(())
}

fn session_path(cfg: &Config) -> PathBuf {
    cfg.home.join("sessions").join("last.json")
}

fn history_path(cfg: &Config) -> PathBuf {
    cfg.home.join("history.jsonl")
}

fn load_history(cfg: &Config) -> Vec<String> {
    let text = std::fs::read_to_string(history_path(cfg)).unwrap_or_default();
    let mut h: Vec<String> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let n = h.len().saturating_sub(1000);
    h.drain(..n);
    h
}

fn save_history(cfg: &Config, line: &str) {
    use std::os::unix::fs::OpenOptionsExt;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).mode(0o600).open(history_path(cfg)) {
        let _ = writeln!(f, "{}", serde_json::Value::String(line.to_string()));
    }
}

/// The interactive terminal (see tui.rs); `cmd_chat` falls back to plain lines without a tty.
fn chat_tui(cfg: Config, args: &[String]) -> Result<()> {
    let ui = tui::Ui::new();
    let v = Voice::new(cfg.clone());
    let u2 = ui.clone();
    let sink: tools::EventSink = Arc::new(move |label: &str, e: Event| u2.event(label, e));
    let rt = runtime(cfg.clone(), cwd_from(args)?, Arc::new(tui::TuiApprover { ui: ui.clone(), auto_yes: has(args, "--yes") }), sink, false, Some(v.clone()));
    let mut agent = Agent::main(rt.clone(), "");
    let home = std::env::var("HOME").unwrap_or_default();
    let cwd = rt.cwd.display().to_string();
    let cwd = if !home.is_empty() && cwd.starts_with(&home) { format!("~{}", &cwd[home.len()..]) } else { cwd };
    let (cols, _) = tui::size();
    let model = cfg.model.model.clone();
    ui.say(&format!(
        "\n{} {}  {}\n  {}\n  {}\n",
        ui.accent("●"),
        ui.bold("Buer"),
        ui.dim(&format!("v{}", env!("CARGO_PKG_VERSION"))),
        tui::clip(&format!("{model} · {cwd}"), cols.saturating_sub(4)),
        ui.dim(&tui::clip("/help for commands · Ctrl+C interrupts a turn · Ctrl+D quits", cols.saturating_sub(4)))
    ));
    if has(args, "--resume") && session_path(&cfg).exists() {
        agent.load_session(&session_path(&cfg))?;
        ui.say(&format!("  {}\n", ui.dim(&format!("resumed {} messages", agent.messages.len() - 1))));
    }
    let mut ed = tui::Editor::with_history(load_history(&cfg));
    let mut speak = false;
    let short = |m: &str| m.rsplit('/').next().unwrap_or(m).to_string();
    loop {
        ui.say("\n");
        let status = format!("{}{}", short(&model), if speak { " · speaking" } else { "" });
        let Some(line) = ui.read_line(&mut ed, &status) else { break };
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        save_history(&cfg, &line);
        match input {
            "/exit" | "/quit" => break,
            "/help" => {
                let mut s = format!("\n{} {}\n", ui.accent("●"), ui.bold("Commands"));
                for (c, h) in tui::COMMANDS {
                    s.push_str(&format!("  {c:<10} {}\n", ui.dim(h)));
                }
                s.push_str(&format!("\n{} {}\n", ui.accent("●"), ui.bold("Keys")));
                for (k, h) in [("Enter", "send"), ("Ctrl+J, Alt+Enter", "new line"), ("↑ ↓", "history (or the command menu)"), ("Ctrl+A/E, Alt+←/→", "line start/end, word left/right"), ("Ctrl+W/U/K", "delete word, to start, to end"), ("Ctrl+O", "last tool output in full"), ("Ctrl+L", "clear the screen"), ("Ctrl+C", "clear the line; during a turn, interrupt it"), ("Ctrl+D", "quit")] {
                    s.push_str(&format!("  {k:<18} {}\n", ui.dim(h)));
                }
                ui.say(&s);
                continue;
            }
            "/new" | "/clear" => {
                agent = Agent::main(rt.clone(), "");
                ui.say(&format!("  {}\n", ui.dim("new conversation")));
                continue;
            }
            "/todos" => {
                ui.say(&format!("\n{} {}\n{}", ui.accent("●"), ui.bold("Plan"), ui.todos(&agent.todos())));
                continue;
            }
            "/output" => {
                ui.say(&ui.last_output());
                continue;
            }
            "/setup" => {
                match setup::run(&cfg) {
                    Ok(s) => ui.say(&format!("  {}\n", ui.dim(&s))),
                    Err(e) => ui.say(&format!("  {}\n", ui.paint(&format!("{e:#}"), "31"))),
                }
                continue;
            }
            "/status" => {
                if let Err(e) = models::cmd(cfg.clone(), &["status".to_string()]) {
                    ui.say(&format!("  {}\n", ui.paint(&format!("{e:#}"), "31")));
                }
                continue;
            }
            "/speak" => {
                speak = !speak;
                ui.say(&format!("  {}\n", ui.dim(&format!("reading answers aloud: {}", if speak { "on" } else { "off" }))));
                continue;
            }
            _ if input.starts_with('/') && !input.contains(char::is_whitespace) && input != "/listen" => {
                ui.say(&format!("  {}\n", ui.paint(&format!("unknown command {input} (/help)"), "33")));
                continue;
            }
            _ => {}
        }
        let text = if input == "/listen" {
            ui.say(&format!("  {}\n", ui.dim("listening… speak now")));
            match v.record(30.0)? {
                Some(p) => {
                    let t = v.transcribe_file(&p, cfg.voice.language.as_deref())?;
                    let _ = std::fs::remove_file(&p);
                    ui.say(&format!("  {}\n", ui.dim(&format!("you said: {}", tui::clean(&t.text)))));
                    t.text
                }
                None => {
                    ui.say(&format!("  {}\n", ui.dim("no speech detected")));
                    continue;
                }
            }
        } else {
            line.clone()
        };
        tui::arm_interrupt();
        let quiet = tui::Quiet::new();
        ui.begin_turn();
        let r = agent.run(Message::user(text));
        drop(quiet);
        match &r {
            Ok((answer, stats)) => {
                ui.end_turn(Some(stats), None);
                if speak {
                    if let Err(e) = v.speak(answer) {
                        ui.say(&format!("  {}\n", ui.dim(&format!("speech failed: {e}"))));
                    }
                }
            }
            Err(e) => ui.end_turn(None, Some(e)),
        }
        buer_agent::interrupt::clear();
        let _ = agent.save_session(&session_path(&cfg));
    }
    ui.say("\n");
    Ok(())
}

fn cmd_chat(cfg: Config, args: &[String]) -> Result<()> {
    if tui::is_tty() {
        return chat_tui(cfg, args);
    }
    let printer = Arc::new(Printer { json: false, in_text: Mutex::new(false) });
    let v = Voice::new(cfg.clone());
    let rt = runtime(cfg.clone(), cwd_from(args)?, Arc::new(TtyApprover { auto_yes: has(args, "--yes") }), printer.sink(), false, Some(v.clone()));
    let mut agent = Agent::main(rt.clone(), "");
    if has(args, "--resume") && session_path(&cfg).exists() {
        agent.load_session(&session_path(&cfg))?;
        eprintln!("(resumed {} messages)", agent.messages.len() - 1);
    }
    let interactive = std::io::stdin().is_terminal();
    let mut speak = false;
    if interactive {
        eprintln!("\x1b[1mBuer\x1b[0m · {} · {}  (/help for commands)", cfg.model.model, rt.cwd.display());
    }
    let stdin = std::io::stdin();
    loop {
        if interactive {
            eprint!("\n\x1b[1;34m›\x1b[0m ");
            let _ = std::io::stderr().flush();
        }
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/exit" | "/quit" => break,
            "/help" => {
                eprintln!("/new  start over · /todos  show plan · /speak  toggle reading answers aloud · /listen  speak one message · /exit");
                continue;
            }
            "/new" => {
                agent = Agent::main(rt.clone(), "");
                eprintln!("(new conversation)");
                continue;
            }
            "/todos" => {
                eprintln!("{}", tools::todos::render(&agent.todos()));
                continue;
            }
            "/speak" => {
                speak = !speak;
                eprintln!("(reading answers aloud: {})", if speak { "on" } else { "off" });
                continue;
            }
            _ => {}
        }
        let text = if input == "/listen" {
            eprintln!("(listening… speak now)");
            match v.record(30.0)? {
                Some(p) => {
                    let t = v.transcribe_file(&p, cfg.voice.language.as_deref())?;
                    let _ = std::fs::remove_file(&p);
                    eprintln!("\x1b[2m[you said] {}\x1b[0m", t.text);
                    t.text
                }
                None => {
                    eprintln!("(no speech detected)");
                    continue;
                }
            }
        } else {
            input.to_string()
        };
        match agent.run(Message::user(text)) {
            Ok((answer, _)) => {
                println!();
                if speak {
                    if let Err(e) = v.speak(&answer) {
                        eprintln!("(speech failed: {e})");
                    }
                }
            }
            Err(e) => eprintln!("\x1b[31merror: {e:#}\x1b[0m"),
        }
        let _ = agent.save_session(&session_path(&cfg));
    }
    Ok(())
}

fn cmd_voice(cfg: Config, args: &[String]) -> Result<()> {
    let printer = Arc::new(Printer { json: false, in_text: Mutex::new(false) });
    let v = Voice::new(cfg.clone());
    eprintln!("Loading speech models…");
    let t0 = std::time::Instant::now();
    v.warm()?;
    eprintln!("ready in {:.1}s — speak after the prompt; say \"끝\" or \"goodbye\" to stop.", t0.elapsed().as_secs_f64());
    let rt = runtime(cfg.clone(), cwd_from(args)?, Arc::new(TtyApprover { auto_yes: false }), printer.sink(), false, Some(v.clone()));
    let mut agent = Agent::main(rt, "The user is talking to you by voice and hears your reply through text-to-speech: answer in short spoken sentences without markdown, lists or code unless asked.");
    loop {
        let heard = if has(args, "--text") {
            eprint!("\n(you) ");
            let mut l = String::new();
            if std::io::stdin().read_line(&mut l)? == 0 {
                break;
            }
            l.trim().to_string()
        } else {
            eprintln!("\n\x1b[1;34m🎙 listening…\x1b[0m");
            let Some(p) = v.record(30.0)? else {
                eprintln!("(no speech)");
                continue;
            };
            let t = std::time::Instant::now();
            let tr = v.transcribe_file(&p, cfg.voice.language.as_deref())?;
            let _ = std::fs::remove_file(&p);
            eprintln!("\x1b[2m[{} {:.1}s] {}\x1b[0m", tr.language, t.elapsed().as_secs_f64(), tr.text);
            tr.text
        };
        let h = heard.trim().trim_end_matches(['.', '!', '?']).to_lowercase();
        if h.is_empty() {
            continue;
        }
        if ["끝", "종료", "그만", "goodbye", "bye", "stop", "exit"].contains(&h.as_str()) {
            let _ = v.speak(if h.is_ascii() { "Goodbye." } else { "다음에 또 불러 주세요." });
            break;
        }
        match agent.run(Message::user(heard)) {
            Ok((answer, _)) => {
                println!();
                if let Err(e) = v.speak(&answer) {
                    eprintln!("(speech failed: {e})");
                }
            }
            Err(e) => eprintln!("\x1b[31merror: {e:#}\x1b[0m"),
        }
    }
    Ok(())
}

fn notify(title: &str, body: &str) {
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let script = format!("display notification \"{}\" with title \"{}\"", esc(&body.chars().take(200).collect::<String>()), esc(title));
    let _ = std::process::Command::new("osascript").arg("-e").arg(script).status();
}

/// Run one scheduled job unattended and file the result in the inbox.
fn run_job(cfg: &Config, job: &buer_agent::cron::Job) -> Result<String> {
    let v = Voice::new(cfg.clone());
    let log: Arc<Mutex<Vec<String>>> = Arc::default();
    let l2 = log.clone();
    let sink: tools::EventSink = Arc::new(move |label: &str, e: Event| {
        if let Event::ToolEnd { name, ok, summary, .. } = e {
            l2.lock().unwrap().push(format!("[{label}] {} {name}: {summary}", if ok { "ok" } else { "error" }));
        }
    });
    let cwd = job.cwd.clone().filter(|d| d.exists()).unwrap_or(cfg.workspace.clone());
    let rt = runtime(cfg.clone(), cwd, Arc::new(tools::AutoApprove(false)), sink, true, Some(v.clone()));
    let mut agent = Agent::main(rt, "This is an unattended scheduled run: nobody can answer questions. Do the job, then report the result in a few sentences.");
    let (text, stats) = agent.run(Message::user(format!("[Scheduled job `{}` ({}) at {}]\n{}", job.name, job.schedule, chrono::Local::now().format("%Y-%m-%d %H:%M"), job.prompt)))?;
    let inbox = cfg.home.join("inbox").join(format!("{}-{}.md", chrono::Local::now().format("%Y%m%d-%H%M%S"), job.id));
    std::fs::write(&inbox, format!("# {}\n\nschedule: {}\nsteps: {}\n\n{}\n\n## Tool log\n{}\n", job.name, job.schedule, stats.steps, text, log.lock().unwrap().join("\n")))?;
    notify(&format!("Buer · {}", job.name), &text);
    if let Err(e) = discord::notify(cfg, &format!("⏰ {}", job.name), &text) {
        eprintln!("discord notify failed: {e:#}");
    }
    if job.speak {
        let _ = v.speak(&text);
    }
    Ok(text)
}

fn cmd_daemon(cfg: Config) -> Result<()> {
    let store = Store::new(&cfg.home);
    let pidfile = cfg.home.join("daemon.pid");
    std::fs::write(&pidfile, std::process::id().to_string())?;
    eprintln!("buer daemon: watching {} (pid {})", cfg.home.join("cron.json").display(), std::process::id());
    // The daemon hosts the model scheduler. If another copy runs (started by hand or by a
    // model call before the daemon came up), it takes over as soon as that one goes away.
    let start_models = |cfg: &Config| match models::start(cfg) {
        Ok(Some(s)) => {
            eprintln!("buer daemon: model scheduler up ({}; budget {} MB)", s.names().join(", "), s.budget() >> 20);
            Some(s)
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("buer daemon: model scheduler failed: {e:#}");
            None
        }
    };
    let mut sched = start_models(&cfg);
    if sched.is_none() {
        eprintln!("buer daemon: model scheduler already running elsewhere; taking over when it stops");
    }
    let journal = Journal::new(cfg.home.join("journal"));
    loop {
        let now = chrono::Local::now();
        match store.take_due(now) {
            Ok(due) => {
                for job in due {
                    let cfg = cfg.clone();
                    let st = Store::new(&cfg.home);
                    eprintln!("{} running {} ({})", now.format("%H:%M:%S"), job.name, job.id);
                    journal.record("cron_start", json!({"job": job.id, "name": job.name}));
                    std::thread::spawn(move || {
                        let status = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_job(&cfg, &job))) {
                            Ok(Ok(t)) => format!("ok: {}", t.lines().next().unwrap_or("")),
                            Ok(Err(e)) => format!("error: {e:#}"),
                            Err(_) => "error: job crashed".into(),
                        };
                        eprintln!("finished {}: {status}", job.name);
                        let _ = st.finish(&job.id, &status);
                        Journal::new(cfg.home.join("journal")).record("cron_end", json!({"job": job.id, "status": status}));
                    });
                }
            }
            Err(e) => eprintln!("scheduler error: {e:#}"),
        }
        if sched.is_none() && !models::running(&cfg) {
            sched = start_models(&cfg);
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
}

/// True when daemon.pid names a live process (a killed daemon leaves a stale file).
fn daemon_running(cfg: &Config) -> bool {
    std::fs::read_to_string(cfg.home.join("daemon.pid"))
        .ok()
        .and_then(|p| p.trim().parse::<u32>().ok())
        .map(|pid| std::process::Command::new("kill").args(["-0", &pid.to_string()]).stderr(std::process::Stdio::null()).status().map(|s| s.success()).unwrap_or(false))
        .unwrap_or(false)
}

const DISCORD_HELP: &str = "buer discord — talk to Buer from Discord

  buer discord                 run the bot (keep it running, like `buer daemon`)
  buer discord setup           set up the bot: with lfm installed, qwen + d1 do the Developer
                               Portal steps in the browser (--manual: you do them)
  buer discord start | stop    run the bot in the background and at every login (or stop that)
  buer discord token           read the bot token from stdin and store it (mode 600)
  buer discord allow USER_ID   let this Discord user give instructions (your own ID)
  buer discord deny USER_ID    remove a user
  buer discord free CHANNEL_ID answer every message in this server channel, not only mentions
                               (or type `@bot /free` in the channel; `/unfree` undoes it)
  buer discord notify CHANNEL_ID|off   post scheduled-job results to this channel
  buer discord status          show the bot account, invite link and settings

Setup: create an application at https://discord.com/developers/applications, add a bot,
turn on Message Content Intent (Bot → Privileged Gateway Intents), copy its token, then:
  pbpaste | buer discord token
  buer discord allow <your user ID>   (Discord: Settings → Advanced → Developer Mode, then
                                       right-click your name → Copy User ID)
  buer discord status                 (open the invite link to add the bot to a server)
DMs to the bot always work; in servers, mention it.";

/// Change one field of the `discord` section in config.json, leaving the rest as written.
fn store_discord_token(cfg: &Config, t: &str) -> Result<serde_json::Value> {
    if t.is_empty() {
        bail!("no token given (try: pbpaste | buer discord token)");
    }
    let me = discord::Rest::new(t).me().context("Discord rejected this token")?;
    let path = discord::token_path(cfg);
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&path)?;
    f.write_all(t.as_bytes())?;
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
    Ok(me)
}

fn open_url(url: &str) {
    let _ = std::process::Command::new(std::env::var("BUER_OPEN").unwrap_or_else(|_| "open".into())).arg(url).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
}

/// Run the bot as a launchd agent: in the background now, at every login, and again if it exits.
fn discord_start(cfg: &Config) -> Result<()> {
    service::install_discord(cfg)?;
    let t = std::time::Instant::now();
    while t.elapsed() < std::time::Duration::from_secs(8) {
        if let Some(Some(pid)) = service::state(service::DISCORD) {
            std::thread::sleep(std::time::Duration::from_secs(2));
            if service::state(service::DISCORD) == Some(Some(pid)) {
                println!("the Discord bot runs in the background (pid {pid}) and starts again at login; log: {}", cfg.home.join("logs/discord.log").display());
                return Ok(());
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(300));
    }
    bail!("the Discord bot did not stay up; see {}", cfg.home.join("logs/discord.log").display())
}

/// `buer discord setup`: with lfm, qwen + d1 do the portal steps (see discord_auto); the person
/// keeps what needs their Discord account itself (terms, login, passwords). The token goes
/// from the user (hidden typing or the clipboard) straight into ~/.buer/discord_token.
fn discord_setup(cfg: &Config, manual: bool) -> Result<()> {
    let line = |prompt: &str| -> Result<String> {
        eprint!("{prompt}");
        let mut s = String::new();
        std::io::stdin().read_line(&mut s)?;
        Ok(s.trim().to_string())
    };
    let token = match discord::token(cfg) {
        Ok(t) if discord::Rest::new(&t).me().is_ok() => {
            println!("✓ a working bot token is already stored");
            t
        }
        _ if !manual && std::io::IsTerminal::is_terminal(&std::io::stdin()) && discord_auto::Lfm::find(cfg).is_some() => {
            let lfm = discord_auto::Lfm::find(cfg).expect("checked");
            println!("1. Buer sets up the bot in the Developer Portal: qwen plans each step and d1 reads the screen.\n   You keep the parts only you may do (agreeing to the terms, logging in, passwords). `--manual` skips this.");
            // Keep qwen loaded while lfm plans with it.
            let _lease = buer_agent::models::hold(&cfg.model.base_url).ok().flatten();
            let check = |t: &str| store_discord_token(cfg, t).map(|_| ());
            match discord_auto::create_bot(&lfm, &discord_auto::Terminal, &open_url, &discord_auto::paste, &check) {
                Ok(t) => {
                    println!("✓ token stored ({})", discord::token_path(cfg).display());
                    t
                }
                Err(e) => {
                    println!("✗ the automatic setup stopped: {e:#}\n  Run `buer discord setup --manual` to do the steps yourself.");
                    return Ok(());
                }
            }
        }
        _ => {
            println!("1. Discord Developer Portal opens in your browser. There:");
            println!("   New Application → name it (e.g. Buer) → Create");
            println!("   Bot tab → turn on \"Message Content Intent\" → Save Changes");
            println!("   Bot tab → Reset Token → Copy");
            open_url("https://discord.com/developers/applications");
            loop {
                let typed = {
                    let _quiet = tui::Quiet::new();
                    line("\n   Paste the token here (it is not shown), or just press Enter to take it from the clipboard: ")?
                };
                eprintln!();
                let t = if typed.is_empty() {
                    String::from_utf8_lossy(&std::process::Command::new("pbpaste").output()?.stdout).trim().to_string()
                } else {
                    typed
                };
                match store_discord_token(cfg, &t) {
                    Ok(me) => {
                        println!("✓ token stored for bot {} ({})", me["username"].as_str().unwrap_or("?"), discord::token_path(cfg).display());
                        break t;
                    }
                    Err(e) => println!("✗ {e:#}. Copy the token again (Bot tab → Reset Token)."),
                }
            }
        }
    };
    let rest = discord::Rest::new(&token);
    let me = rest.me()?;
    let bot_id = me["id"].as_str().unwrap_or("").to_string();
    let mut app = rest.application()?;

    // The owner is the person who made the application: allow them.
    match discord::owner_id(&app) {
        Some(owner) => {
            edit_discord_config(cfg, |d| list_edit(d, "allowed_users", &owner, true))?;
            println!("✓ only you (Discord user {owner}, the application's owner) can give Buer instructions");
        }
        None => println!("! could not read the application's owner: run `buer discord allow <your user ID>`"),
    }

    if !discord::has_message_content(&app) && !manual {
        // The application exists (an older bot, or the step above did not stick): let lfm try.
        if let Some(lfm) = discord_auto::Lfm::find(cfg) {
            open_url(&format!("https://discord.com/developers/applications/{bot_id}/bot"));
            let _lease = buer_agent::models::hold(&cfg.model.base_url).ok().flatten();
            if let Ok(w) = discord_auto::wait_for_portal(&lfm, std::time::Duration::from_secs(30)) {
                let _ = discord_auto::step(&lfm, &discord_auto::Terminal, "turn on Message Content Intent", discord_auto::INTENT, w.id);
                app = rest.application()?;
            }
        }
    }
    if !discord::has_message_content(&app) {
        open_url(&format!("https://discord.com/developers/applications/{bot_id}/bot"));
        loop {
            println!("✗ Message Content Intent is off, so the bot cannot read your messages.");
            line("   The bot page is open: turn it on, Save Changes, then press Enter here: ")?;
            app = rest.application()?;
            if discord::has_message_content(&app) {
                break;
            }
        }
    }
    println!("✓ Message Content Intent is on");

    let invite = discord::invite_url(&bot_id);
    println!("2. Add the bot to a server (optional; DMs work without it). The invite page opens:\n   {invite}");
    open_url(&invite);

    // allowed_users changed above: read the config again before starting
    let cfg = Config::load_from(&cfg.home)?;
    discord_start(&cfg)?;
    println!("\nDone. Send the bot a DM, or mention @{} in your server. `buer discord stop` stops it.", me["username"].as_str().unwrap_or("Buer"));
    Ok(())
}

pub(crate) fn edit_discord_config(cfg: &Config, f: impl FnOnce(&mut serde_json::Value)) -> Result<()> {
    let path = cfg.home.join("config.json");
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    if !v["discord"].is_object() {
        v["discord"] = json!({"allowed_users": [], "free_channels": [], "notify_channel": null});
    }
    f(&mut v["discord"]);
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    Ok(())
}

pub(crate) fn list_edit(v: &mut serde_json::Value, key: &str, id: &str, add: bool) {
    let mut list: Vec<String> = v[key].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
    list.retain(|x| x != id);
    if add {
        list.push(id.to_string());
    }
    v[key] = json!(list);
}

fn discord_id(p: &[String]) -> Result<String> {
    let id = p.get(1).context("give a numeric Discord ID")?.trim().to_string();
    if id.is_empty() || !id.chars().all(|c| c.is_ascii_digit()) {
        bail!("`{id}` is not a Discord ID (a long number; enable Developer Mode and use Copy ID)");
    }
    Ok(id)
}

fn cmd_discord(cfg: Config, args: &[String]) -> Result<()> {
    let p = positionals(args);
    match p.first().map(String::as_str).unwrap_or("run") {
        "run" => discord::run_bot(cfg),
        "help" | "-h" | "--help" => {
            println!("{DISCORD_HELP}");
            Ok(())
        }
        "token" => {
            let mut t = String::new();
            std::io::stdin().read_line(&mut t)?;
            let me = store_discord_token(&cfg, t.trim())?;
            println!("stored token for bot {} ({}) in {}", me["username"].as_str().unwrap_or("?"), me["id"].as_str().unwrap_or("?"), discord::token_path(&cfg).display());
            Ok(())
        }
        "setup" => discord_setup(&cfg, args.iter().any(|a| a == "--manual")),
        "start" => discord_start(&cfg),
        "stop" => {
            let had = service::uninstall_discord()?;
            if let Some(pid) = discord::bot_pid(&cfg) {
                unsafe { libc::kill(pid, libc::SIGTERM) };
            }
            let _ = std::fs::remove_file(cfg.home.join("discord.pid"));
            println!("{}", if had { "stopped the Discord bot; it no longer starts at login (`buer discord start` turns it back on)" } else { "stopped the Discord bot" });
            Ok(())
        }
        "allow" | "deny" => {
            let id = discord_id(&p)?;
            let add = p[0] == "allow";
            edit_discord_config(&cfg, |d| list_edit(d, "allowed_users", &id, add))?;
            println!("{} {id}", if add { "allowed" } else { "removed" });
            Ok(())
        }
        "free" | "unfree" => {
            let id = discord_id(&p)?;
            let add = p[0] == "free";
            edit_discord_config(&cfg, |d| list_edit(d, "free_channels", &id, add))?;
            println!("{} channel {id}", if add { "answering every message in" } else { "mention-only in" });
            Ok(())
        }
        "notify" => {
            let off = p.get(1).map(String::as_str) == Some("off");
            let id = if off { None } else { Some(discord_id(&p)?) };
            edit_discord_config(&cfg, |d| d["notify_channel"] = json!(id))?;
            println!("{}", id.map_or("scheduled-job results: local only".into(), |i| format!("scheduled-job results also go to channel {i}")));
            Ok(())
        }
        "status" => {
            let token = discord::token(&cfg)?;
            let me = discord::Rest::new(&token).me()?;
            let id = me["id"].as_str().unwrap_or("?");
            println!("bot        {} ({id})", me["username"].as_str().unwrap_or("?"));
            println!("invite     {}", discord::invite_url(id));
            println!("running    {}", match (discord::bot_pid(&cfg), service::installed(service::DISCORD)) {
                (Some(p), true) => format!("yes, pid {p}; starts at login (log ~/.buer/logs/discord.log)"),
                (Some(p), false) => format!("yes, pid {p}; not at login (`buer discord start`)"),
                (None, true) => "starting or restarting (launchd); see ~/.buer/logs/discord.log".to_string(),
                (None, false) => "no (`buer discord start`)".to_string(),
            });
            println!("owners     {:?}", cfg.discord.allowed_users);
            println!("free       {:?}", cfg.discord.free_channels);
            println!("notify     {}", cfg.discord.notify_channel.as_deref().unwrap_or("-"));
            Ok(())
        }
        other => bail!("unknown discord command {other}\n\n{DISCORD_HELP}"),
    }
}

fn cmd_cron(cfg: Config, args: &[String]) -> Result<()> {
    let store = Store::new(&cfg.home);
    let p = positionals(args);
    match p.first().map(String::as_str).unwrap_or("list") {
        "list" | "ls" => {
            let jobs = store.load()?;
            if jobs.is_empty() {
                println!("No scheduled jobs.");
            }
            for j in jobs {
                println!("{}  {:<18} [{}] {:<18} next {}  last {}\n    {}", j.id, j.name, if j.enabled { "on " } else { "off" }, j.schedule,
                    j.next_run.map(|t| t.format("%Y-%m-%d %H:%M").to_string()).unwrap_or("-".into()), j.last_status.unwrap_or("-".into()), j.prompt);
            }
        }
        "add" => {
            let (Some(name), Some(sched), Some(prompt)) = (p.get(1), p.get(2), p.get(3)) else { bail!("usage: buer cron add NAME \"SCHEDULE\" \"PROMPT\" [--speak]") };
            let j = store.add(name, sched, prompt, has(args, "--speak"), Some(cwd_from(args)?))?;
            println!("added {} — next run {}", j.id, j.next_run.map(|t| t.format("%Y-%m-%d %H:%M").to_string()).unwrap_or_default());
            if !daemon_running(&cfg) {
                println!("note: start `buer daemon` so scheduled jobs run");
            }
        }
        "rm" | "remove" => println!("{}", if store.remove(p.get(1).context("id")?)? { "removed" } else { "not found" }),
        "pause" => println!("{}", if store.set_enabled(p.get(1).context("id")?, false)? { "paused" } else { "not found" }),
        "resume" => println!("{}", if store.set_enabled(p.get(1).context("id")?, true)? { "resumed" } else { "not found" }),
        "run" => {
            let id = p.get(1).context("id")?;
            let job = store.load()?.into_iter().find(|j| &j.id == id || &j.name == id).context("not found")?;
            println!("{}", run_job(&cfg, &job)?);
        }
        other => bail!("unknown cron command {other}"),
    }
    Ok(())
}

fn cmd_say(cfg: Config, args: &[String]) -> Result<()> {
    let text = positionals(args).join(" ");
    let v = Voice::new(cfg);
    let t0 = std::time::Instant::now();
    let s = v.synthesize(&text, arg_value(args, "--voice").as_deref(), arg_value(args, "--lang").as_deref())?;
    let el = t0.elapsed().as_secs_f64();
    let out = arg_value(args, "--out").map(PathBuf::from);
    let path = out.clone().unwrap_or_else(|| std::env::temp_dir().join(format!("buer-say-{}.wav", std::process::id())));
    buer_voice::wav::write_wav(&path, &s.samples, s.sample_rate)?;
    eprintln!("{:.2}s of audio in {:.2}s (RTF {:.2})", s.seconds, el, el / s.seconds as f64);
    if out.is_none() {
        voice::play(&path)?;
        let _ = std::fs::remove_file(&path);
    } else {
        println!("{}", path.display());
    }
    Ok(())
}

fn cmd_listen(cfg: Config, args: &[String]) -> Result<()> {
    let v = Voice::new(cfg.clone());
    let lang = arg_value(args, "--lang").or(cfg.voice.language.clone());
    let file = positionals(args).first().map(PathBuf::from);
    let path = match file {
        Some(f) => f,
        None => {
            eprintln!("(listening… speak now)");
            v.record(30.0)?.context("no speech detected")?
        }
    };
    let t0 = std::time::Instant::now();
    let t = v.transcribe_file(&path, lang.as_deref())?;
    eprintln!("[{}] {:.2}s", t.language, t0.elapsed().as_secs_f64());
    println!("{}", t.text);
    Ok(())
}

fn cmd_doctor(cfg: Config) -> Result<()> {
    let ok = |b: bool| if b { "\x1b[32mok\x1b[0m" } else { "\x1b[31mmissing\x1b[0m" };
    println!("home        {}", cfg.home.display());
    let client = OpenAiClient::new(cfg.model.clone());
    match client.list_models() {
        Ok(m) => println!("model       {} at {} — server lists {:?} {}", cfg.model.model, cfg.model.base_url, m, ok(m.contains(&cfg.model.model))),
        Err(e) => println!("model       {} — {} ({e})", cfg.model.base_url, ok(false)),
    }
    let helper = tools::gui::helper_path();
    println!("mac helper  {}", helper.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| ok(false).into()));
    if helper.is_some() {
        let p = setup::Perms::read();
        println!("permissions {}", setup::summary(&p, &setup::Settings::read(&cfg)));
    }
    println!("lfm vision  {}", tools::gui::lfm_binary().map(|p| p.display().to_string()).unwrap_or("not installed (optional)".into()));
    println!("tts         {} {}", cfg.voice.tts_dir.display(), ok(cfg.voice.tts_dir.join("onnx/vector_estimator.onnx").exists()));
    println!("stt         {} {}", cfg.voice.whisper_dir.display(), ok(cfg.voice.whisper_dir.join("model.safetensors").exists()));
    println!("excel       {}", if std::path::Path::new("/Applications/Microsoft Excel.app").exists() { "Microsoft Excel (xlsx_recalc available)" } else { "not installed (formulas are not recalculated)" });
    println!("daemon      {}", if daemon_running(&cfg) { "running" } else { "not running (`buer daemon`)" });
    println!("models      {}", if models::running(&cfg) { "scheduler running (`buer models`)".to_string() } else { "scheduler not running (models load unscheduled; `buer daemon` runs it)".to_string() });
    println!("discord     {}", match discord::token(&cfg) {
        Err(_) => "not set up (`buer discord help`)".to_string(),
        Ok(t) => match discord::Rest::new(&t).me() {
            Ok(me) => format!("bot {} · owners {}", me["username"].as_str().unwrap_or("?"), cfg.discord.allowed_users.len()),
            Err(e) => format!("token stored but rejected: {e:#}"),
        },
    });
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = (|| -> Result<()> {
        let cfg = Config::load()?;
        let cmd = args.first().map(String::as_str).unwrap_or("chat");
        let rest = if args.is_empty() { &args[..] } else { &args[1..] };
        match cmd {
            "chat" => cmd_chat(cfg, rest),
            "run" => cmd_run(cfg, rest),
            "voice" => cmd_voice(cfg, rest),
            "say" => cmd_say(cfg, rest),
            "listen" => cmd_listen(cfg, rest),
            "daemon" => cmd_daemon(cfg),
            "cron" => cmd_cron(cfg, rest),
            "discord" => cmd_discord(cfg, rest),
            "doctor" => cmd_doctor(cfg),
            "setup" => {
                if tui::is_tty() {
                    println!("{}", setup::run(&cfg)?);
                } else {
                    setup::print_status(&cfg);
                }
                Ok(())
            }
            "models" => models::cmd(cfg, rest),
            "service" => service::cmd(cfg, rest),
            "tools" => {
                let rt = runtime(cfg.clone(), std::env::current_dir()?, Arc::new(tools::AutoApprove(false)), Arc::new(|_: &str, _: Event| {}), false, Some(Voice::new(cfg)));
                for t in tools::all_tools(&rt) {
                    println!("{:<14} {}", t.name(), t.description().lines().next().unwrap_or(""));
                }
                Ok(())
            }
            "help" | "-h" | "--help" => {
                println!("{HELP}");
                Ok(())
            }
            "-v" | "--version" | "version" => {
                println!("buer {}", env!("CARGO_PKG_VERSION"));
                Ok(())
            }
            _ if cmd.starts_with('-') => bail!("unknown option {cmd}\n\n{HELP}"),
            _ => cmd_run(cfg, &args),
        }
    })();
    if let Err(e) = result {
        eprintln!("buer: {e:#}");
        std::process::exit(1);
    }
}
