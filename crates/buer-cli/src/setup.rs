//! `buer setup` (and `/setup` in chat): one screen for what Buer is allowed to do.
//!
//! macOS permissions belong to Buer.app (the helper disclaims the terminal's), so one grant
//! covers the terminal, the daemon, cron and Discord. The screen asks macOS for a permission
//! and opens the right pane of System Settings; the user decides there, and the status here
//! follows within a second. Approvals and writable folders are written to config.json and
//! apply to running sessions at once.

use crate::tui::{self, decode, emit, poll_read, Key, Raw};
use anyhow::Result;
use buer_agent::config::{Ask, Config};
use buer_agent::tools::gui;
use serde_json::{json, Value};
use std::io::BufRead;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct Perms {
    pub screen: Option<bool>,
    pub accessibility: Option<bool>,
    /// authorized, denied, restricted, not_determined
    pub microphone: String,
    /// The helper uses Buer.app's own permissions (not the terminal's).
    pub own: bool,
    /// Why the status is unknown (helper missing, a dialog holding it, …).
    pub problem: Option<String>,
}

impl Perms {
    pub fn read() -> Perms {
        if gui::helper_path().is_none() {
            return Perms { problem: Some("the macOS helper is not installed (./install.sh)".into()), ..Perms::default() };
        }
        match gui::helper_with(&["permissions"], Duration::from_secs(4)) {
            Ok(v) => Perms {
                screen: v["screen_recording"].as_bool(),
                accessibility: v["accessibility"].as_bool(),
                microphone: v["microphone"].as_str().unwrap_or("").to_string(),
                own: v["own_identity"].as_bool().unwrap_or(false),
                problem: None,
            },
            Err(e) => Perms { problem: Some(format!("{e:#}")), ..Perms::default() },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Row {
    Screen,
    Accessibility,
    Microphone,
    Identity,
    Risky,
    Outside,
    Folders,
}

pub const ROWS: [Row; 7] = [Row::Screen, Row::Accessibility, Row::Microphone, Row::Identity, Row::Risky, Row::Outside, Row::Folders];

/// What the screen shows besides the permissions: read from config.json each time.
#[derive(Clone, Debug)]
pub struct Settings {
    pub risky: Ask,
    pub outside: Ask,
    pub folders: Vec<PathBuf>,
    /// The user chose the terminal's permissions (`<home>/mac_permissions` = terminal).
    pub terminal_perms: bool,
}

impl Settings {
    pub fn read(cfg: &Config) -> Settings {
        let (a, folders) = cfg.live_policy();
        Settings { risky: a.risky_commands, outside: a.outside_writes, folders, terminal_perms: !gui::own_permissions() }
    }
}

fn tilde(p: &std::path::Path) -> String {
    let h = buer_agent::config::home_dir();
    match p.strip_prefix(&h) {
        Ok(r) if r.as_os_str().is_empty() => "~".into(),
        Ok(r) => format!("~/{}", r.display()),
        Err(_) => p.display().to_string(),
    }
}

fn terminal_name() -> String {
    match std::env::var("TERM_PROGRAM").unwrap_or_default().as_str() {
        "Apple_Terminal" => "Terminal".into(),
        "iTerm.app" => "iTerm".into(),
        "" => "the terminal app".into(),
        t => t.to_string(),
    }
}

struct Paint(bool);
impl Paint {
    fn c(&self, s: &str, code: &str) -> String {
        if self.0 {
            format!("\x1b[{code}m{s}\x1b[0m")
        } else {
            s.to_string()
        }
    }
}

/// The screen as lines (pure: tested without a terminal).
pub fn render(p: &Perms, s: &Settings, sel: usize, msg: &str, cols: usize, color: bool) -> Vec<String> {
    let k = Paint(color);
    let yes = |t: &str| k.c(&format!("✓ {t}"), "32");
    let no = |t: &str| k.c(&format!("✗ {t}"), "31");
    let unknown = || k.c("? unknown", "33");
    let flag = |b: Option<bool>| match b {
        Some(true) => yes("allowed"),
        Some(false) => no("not allowed"),
        None => unknown(),
    };
    let mic = match p.microphone.as_str() {
        "authorized" => yes("allowed"),
        "denied" | "restricted" => no("denied"),
        "not_determined" => k.c("· not asked yet", "2"),
        _ => unknown(),
    };
    let owner = if s.terminal_perms {
        terminal_name()
    } else if p.own || p.screen.is_none() {
        "Buer.app".to_string()
    } else {
        // asked for Buer.app, but the helper is a bare build (not installed in Buer.app)
        format!("{} {}", terminal_name(), k.c("(Buer.app not installed: ./install.sh)", "33"))
    };
    let ask = |a: Ask| if a == Ask::Allow { k.c("allow without asking", "33") } else { "ask each time".to_string() };
    let folders = if s.folders.is_empty() { "(none)".to_string() } else { s.folders.iter().map(|f| tilde(f)).collect::<Vec<_>>().join(", ") };
    let rows: Vec<(String, String, String)> = vec![
        ("Screen Recording".into(), flag(p.screen), "see windows, take screenshots".into()),
        ("Accessibility".into(), flag(p.accessibility), "click, type, read buttons".into()),
        ("Microphone".into(), mic, "buer voice, buer listen".into()),
        ("Permissions of".into(), owner, if s.terminal_perms { "Enter: give Buer its own".into() } else { "one grant for terminal, daemon, Discord".into() }),
        ("Risky shell commands".into(), ask(s.risky), "rm -rf, sudo, git push, …".into()),
        ("Writes outside folders".into(), ask(s.outside), "files outside the folders below".into()),
        ("Writable folders".into(), String::new(), folders),
    ];
    let mut out = vec![String::new(), format!("  {}   {}", k.c("Buer setup", "1"), k.c("↑↓ move · Enter change · q done", "2")), String::new()];
    for (i, (name, value, note)) in rows.iter().enumerate() {
        if i == 0 {
            out.push(format!("  {}", k.c("macOS permissions", "36")));
        }
        if i == 4 {
            out.push(String::new());
            out.push(format!("  {}", k.c("Approvals", "36")));
        }
        let pointer = if i == sel { k.c("❯", "36") } else { " ".into() };
        let name = format!("{name:<24}");
        let line = if value.is_empty() { format!("  {pointer} {name}{}", k.c(note, "2")) } else { format!("  {pointer} {name}{value}  {}", k.c(note, "2")) };
        out.push(line);
    }
    out.push(String::new());
    if let Some(e) = &p.problem {
        out.push(format!("  {}", k.c(&tui::clip(&format!("! {e}"), cols.saturating_sub(4)), "33")));
    }
    for l in msg.lines() {
        out.push(format!("  {}", tui::clip(l, cols.saturating_sub(4))));
    }
    out
}

/// System Settings › Privacy & Security, at one list.
fn settings_url(pane: &str) -> String {
    format!("x-apple.systempreferences:com.apple.preference.security?{pane}")
}

fn open(url: &str) {
    let opener = std::env::var("BUER_OPEN").unwrap_or_else(|_| "open".into());
    let _ = std::process::Command::new(opener).arg(url).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
}

/// Ask macOS for one permission in the background (the microphone dialog waits for the user).
fn request(kind: &'static str) {
    std::thread::spawn(move || {
        let _ = gui::helper_with(&["request", "--kind", kind], Duration::from_secs(300));
    });
}

fn set_ask(cfg: &Config, key: &str, to: Ask) -> Result<()> {
    Config::patch_file(&cfg.home, |o| {
        let a = o.entry("approvals").or_insert_with(|| json!({}));
        if !a.is_object() {
            *a = json!({});
        }
        a[key] = serde_json::to_value(to).unwrap_or(Value::Null);
    })
}

fn set_folders(cfg: &Config, folders: &[PathBuf]) -> Result<()> {
    Config::patch_file(&cfg.home, |o| {
        o.insert("writable_roots".into(), json!(folders));
    })
}

fn set_terminal_perms(cfg: &Config, terminal: bool) -> Result<()> {
    let f = cfg.home.join("mac_permissions");
    if terminal {
        std::fs::write(f, "terminal\n")?;
    } else if f.exists() {
        std::fs::remove_file(f)?;
    }
    Ok(())
}

/// Carry out Enter on a row. Returns the message to show.
pub fn activate(cfg: &Config, row: Row, p: &Perms, s: &Settings) -> Result<String> {
    let who = if s.terminal_perms { terminal_name() } else { "Buer".into() };
    Ok(match row {
        Row::Screen | Row::Accessibility => {
            let (kind, pane, what) = if row == Row::Screen { ("screen", "Privacy_ScreenCapture", "Screen Recording") } else { ("accessibility", "Privacy_Accessibility", "Accessibility") };
            let granted = if row == Row::Screen { p.screen } else { p.accessibility };
            if granted == Some(true) {
                open(&settings_url(pane));
                format!("{what} is already allowed. Opened System Settings in case you want to turn it off.")
            } else {
                request(kind);
                open(&settings_url(pane));
                format!("Opened System Settings › Privacy & Security › {what}.\nTurn on \"{who}\" there (macOS asks for your password). This screen updates by itself.")
            }
        }
        Row::Microphone => match p.microphone.as_str() {
            "not_determined" => {
                request("microphone");
                format!("macOS is asking whether {who} may use the microphone: answer the dialog on screen.")
            }
            "authorized" => {
                open(&settings_url("Privacy_Microphone"));
                "The microphone is already allowed. Opened System Settings in case you want to turn it off.".into()
            }
            _ => {
                open(&settings_url("Privacy_Microphone"));
                format!("Opened System Settings › Privacy & Security › Microphone. Turn on \"{who}\" there.")
            }
        },
        Row::Identity => {
            set_terminal_perms(cfg, !s.terminal_perms)?;
            if s.terminal_perms {
                "Buer now uses its own permissions (Buer.app): grant them above once and they work in every terminal, the daemon and Discord.".into()
            } else {
                format!("Buer now uses the permissions of {} (only while it runs there; the daemon and Discord get none).", terminal_name())
            }
        }
        Row::Risky => {
            let to = if s.risky == Ask::Ask { Ask::Allow } else { Ask::Ask };
            set_ask(cfg, "risky_commands", to)?;
            if to == Ask::Allow {
                "Risky shell commands now run without asking in chat and Discord. Scheduled jobs still refuse them.".into()
            } else {
                "Buer asks before each risky shell command again.".into()
            }
        }
        Row::Outside => {
            let to = if s.outside == Ask::Ask { Ask::Allow } else { Ask::Ask };
            set_ask(cfg, "outside_writes", to)?;
            if to == Ask::Allow {
                "Buer now writes anywhere your user can without asking (scheduled jobs still only in the folders).".into()
            } else {
                "Buer asks before writing outside the folders again.".into()
            }
        }
        Row::Folders => String::new(),
    })
}

/// Apply one folder-list command: `+ PATH` adds, `- N` (or `- PATH`) removes.
pub fn edit_folders(folders: &mut Vec<PathBuf>, cmd: &str) -> std::result::Result<String, String> {
    let cmd = cmd.trim();
    let expand = |p: &str| -> PathBuf {
        let p = p.trim();
        if let Some(r) = p.strip_prefix("~/") {
            buer_agent::config::home_dir().join(r)
        } else if p == "~" {
            buer_agent::config::home_dir()
        } else {
            PathBuf::from(p)
        }
    };
    if let Some(rest) = cmd.strip_prefix('+') {
        let p = expand(rest);
        if !p.is_absolute() {
            return Err(format!("{} is not a full path (start with / or ~/)", rest.trim()));
        }
        if !p.is_dir() {
            return Err(format!("{} is not a folder", p.display()));
        }
        if folders.contains(&p) {
            return Err(format!("{} is already in the list", tilde(&p)));
        }
        folders.push(p.clone());
        return Ok(format!("added {}", tilde(&p)));
    }
    if let Some(rest) = cmd.strip_prefix('-') {
        let rest = rest.trim();
        let i = match rest.parse::<usize>() {
            Ok(n) if n >= 1 && n <= folders.len() => n - 1,
            Ok(_) => return Err(format!("there is no folder {rest}")),
            Err(_) => folders.iter().position(|f| *f == expand(rest)).ok_or_else(|| format!("{rest} is not in the list"))?,
        };
        let p = folders.remove(i);
        return Ok(format!("removed {}", tilde(&p)));
    }
    Err("type + PATH to add, - NUMBER to remove, or press Enter to go back".into())
}

/// The folder editor runs in the normal (line) mode of the terminal.
fn folders_prompt(cfg: &Config) -> Result<String> {
    let mut folders = cfg.live_policy().1;
    let stdin = std::io::stdin();
    let mut note = String::new();
    loop {
        let mut s = String::from("\x1b[H\x1b[2J\n  \x1b[1mFolders Buer may write without asking\x1b[0m\n  \x1b[2m(the working folder, ~/.buer and its workspace are always allowed)\x1b[0m\n\n");
        for (i, f) in folders.iter().enumerate() {
            s.push_str(&format!("  {:>2}. {}\n", i + 1, tilde(f)));
        }
        if folders.is_empty() {
            s.push_str("  (none)\n");
        }
        s.push_str(&format!("\n  {note}\n  \x1b[2m+ PATH adds · - NUMBER removes · Enter goes back\x1b[0m\n  ❯ "));
        emit(&s);
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 || line.trim().is_empty() {
            return Ok(String::new());
        }
        note = match edit_folders(&mut folders, &line) {
            Ok(m) => {
                set_folders(cfg, &folders)?;
                format!("\x1b[32m{m}\x1b[0m")
            }
            Err(e) => format!("\x1b[33m{e}\x1b[0m"),
        };
    }
}

/// The interactive screen. Returns a one-line summary for the caller to print.
pub fn run(cfg: &Config) -> Result<String> {
    let perms = Arc::new(Mutex::new(Perms { problem: Some("reading permissions…".into()), ..Perms::default() }));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    {
        let (perms, stop) = (perms.clone(), stop.clone());
        std::thread::spawn(move || {
            while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                let p = Perms::read();
                *perms.lock().unwrap_or_else(|e| e.into_inner()) = p;
                let t = Instant::now();
                while t.elapsed() < Duration::from_millis(800) && !stop.load(std::sync::atomic::Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        });
    }
    emit("\x1b[?1049h\x1b[?25l");
    let result = (|| -> Result<()> {
        let mut sel = 0usize;
        let mut msg = String::new();
        let mut buf: Vec<u8> = vec![];
        let mut last = String::new();
        loop {
            let p = perms.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let s = Settings::read(cfg);
            let (cols, _) = tui::size();
            let screen = render(&p, &s, sel, &msg, cols, true).join("\n");
            if screen != last {
                emit(&format!("\x1b[H\x1b[2J{screen}"));
                last = screen;
            }
            let raw = Raw::enter(0, false);
            let got = poll_read(0, 250, &mut buf);
            drop(raw);
            match got {
                Ok(_) => {}
                Err(_) => return Ok(()),
            }
            while let Some((key, n)) = decode(&buf) {
                buf.drain(..n);
                match key {
                    Key::Up => sel = sel.checked_sub(1).unwrap_or(ROWS.len() - 1),
                    Key::Down | Key::Tab => sel = (sel + 1) % ROWS.len(),
                    Key::Enter | Key::Text(_) if matches!(&key, Key::Enter) || matches!(&key, Key::Text(t) if t == " ") => {
                        let row = ROWS[sel];
                        msg = if row == Row::Folders {
                            emit("\x1b[?25h");
                            let m = folders_prompt(cfg)?;
                            emit("\x1b[?25l");
                            last.clear();
                            m
                        } else {
                            activate(cfg, row, &p, &s).unwrap_or_else(|e| format!("could not change it: {e:#}"))
                        };
                    }
                    Key::Text(t) if t == "j" => sel = (sel + 1) % ROWS.len(),
                    Key::Text(t) if t == "k" => sel = sel.checked_sub(1).unwrap_or(ROWS.len() - 1),
                    Key::Text(t) if t == "q" || t == "ㅂ" => return Ok(()),
                    Key::Esc | Key::CtrlC | Key::CtrlD => return Ok(()),
                    _ => {}
                }
            }
        }
    })();
    stop.store(true, std::sync::atomic::Ordering::SeqCst);
    emit("\x1b[?25h\x1b[?1049l");
    result?;
    let p = perms.lock().unwrap_or_else(|e| e.into_inner()).clone();
    Ok(summary(&p, &Settings::read(cfg)))
}

/// One line: what is still missing.
pub fn summary(p: &Perms, s: &Settings) -> String {
    let mut missing = vec![];
    if p.screen == Some(false) {
        missing.push("Screen Recording");
    }
    if p.accessibility == Some(false) {
        missing.push("Accessibility");
    }
    if p.microphone != "authorized" && !p.microphone.is_empty() {
        missing.push("Microphone");
    }
    let who = if s.terminal_perms { terminal_name() } else { "Buer.app".into() };
    if p.problem.is_some() && p.screen.is_none() {
        format!("macOS permissions unknown: {}", p.problem.clone().unwrap_or_default())
    } else if missing.is_empty() {
        format!("{who} has every macOS permission Buer uses.")
    } else {
        format!("{who} still lacks: {} (buer setup)", missing.join(", "))
    }
}

/// `buer setup` without a terminal: print the state.
pub fn print_status(cfg: &Config) {
    let p = Perms::read();
    let s = Settings::read(cfg);
    for l in render(&p, &s, usize::MAX, "", 200, false) {
        println!("{l}");
    }
    println!("  {}", summary(&p, &s));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings { risky: Ask::Ask, outside: Ask::Allow, folders: vec![PathBuf::from("/tmp")], terminal_perms: false }
    }

    #[test]
    fn renders_every_row() {
        let p = Perms { screen: Some(true), accessibility: Some(false), microphone: "not_determined".into(), own: true, problem: None };
        let l = render(&p, &settings(), 1, "hello", 120, false).join("\n");
        for want in ["Screen Recording", "✓ allowed", "✗ not allowed", "not asked yet", "Buer.app", "ask each time", "allow without asking", "/tmp", "hello"] {
            assert!(l.contains(want), "{want} missing in\n{l}");
        }
        assert!(l.lines().any(|x| x.contains("❯ Accessibility")), "{l}");
        assert_eq!(l.lines().filter(|x| x.contains('❯')).count(), 1);
    }

    #[test]
    fn unknown_when_the_helper_cannot_answer() {
        let p = Perms { problem: Some("the macOS helper did not answer".into()), ..Perms::default() };
        let l = render(&p, &settings(), 0, "", 100, false).join("\n");
        assert!(l.contains("? unknown") && l.contains("did not answer"), "{l}");
        assert!(summary(&p, &settings()).contains("unknown"));
    }

    #[test]
    fn summary_lists_missing() {
        let p = Perms { screen: Some(true), accessibility: Some(false), microphone: "denied".into(), ..Perms::default() };
        assert_eq!(summary(&p, &settings()), "Buer.app still lacks: Accessibility, Microphone (buer setup)");
        let p = Perms { screen: Some(true), accessibility: Some(true), microphone: "authorized".into(), ..Perms::default() };
        assert!(summary(&p, &settings()).contains("every macOS permission"));
    }

    #[test]
    fn folder_commands() {
        let dir = std::env::temp_dir().join(format!("buer-setup-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut f = vec![PathBuf::from("/a")];
        assert!(edit_folders(&mut f, &format!("+ {}", dir.display())).is_ok());
        assert_eq!(f.len(), 2);
        assert!(edit_folders(&mut f, &format!("+{}", dir.display())).unwrap_err().contains("already"));
        assert!(edit_folders(&mut f, "+ relative/x").unwrap_err().contains("full path"));
        assert!(edit_folders(&mut f, "+ /definitely/not/here").unwrap_err().contains("not a folder"));
        assert!(edit_folders(&mut f, "- 3").unwrap_err().contains("no folder 3"));
        assert_eq!(edit_folders(&mut f, "- 1").unwrap(), "removed /a");
        assert!(edit_folders(&mut f, &format!("- {}", dir.display())).is_ok());
        assert!(f.is_empty());
        assert!(edit_folders(&mut f, "hello").is_err());
        let _ = std::fs::remove_dir(dir);
    }

    #[test]
    fn settings_are_written_to_config_and_read_live() {
        let home = std::env::temp_dir().join(format!("buer-setup-cfg-{}", std::process::id()));
        let cfg = Config::load_from(&home).unwrap();
        assert_eq!(Settings::read(&cfg).risky, Ask::Ask);
        let s = Settings::read(&cfg);
        let p = Perms::default();
        assert!(activate(&cfg, Row::Risky, &p, &s).unwrap().contains("without asking"));
        assert_eq!(Settings::read(&cfg).risky, Ask::Allow);
        assert_eq!(cfg.live_policy().0.risky_commands, Ask::Allow, "a running session sees it");
        activate(&cfg, Row::Risky, &p, &Settings::read(&cfg)).unwrap();
        assert_eq!(Settings::read(&cfg).risky, Ask::Ask);
        set_folders(&cfg, &[PathBuf::from("/tmp")]).unwrap();
        assert_eq!(cfg.live_policy().1, vec![PathBuf::from("/tmp")]);
        // other keys survive
        let v: Value = serde_json::from_slice(&std::fs::read(home.join("config.json")).unwrap()).unwrap();
        assert!(v["model"]["base_url"].is_string());
        let _ = std::fs::remove_dir_all(home);
    }
}
