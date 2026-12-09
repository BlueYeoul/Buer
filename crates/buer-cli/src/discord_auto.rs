//! `buer discord setup` on autopilot: lfm drives the Discord Developer Portal in the browser,
//! with qwen (Buer's own model) planning each step and d1 judging the screen (where a button
//! is, whether a switch is on). The person stays in charge of what only they may do: they agree
//! to Discord's developer terms in the terminal first, and log in, solve a captcha or enter a
//! password or 2FA code themselves when the portal asks. Each goal is short; when lfm cannot
//! finish one, the person finishes it by hand and setup goes on.
//!
//! The bot token goes from the portal's Copy button through the clipboard straight into
//! ~/.buer/discord_token (checked against Discord first). lfm's reports can contain what it
//! read on the screen, the token included: they are parsed in memory and never printed or
//! saved, and summaries shown to the person have anything token-like blanked out.

use anyhow::{bail, Context, Result};
use buer_agent::config::Config;
use serde_json::Value;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const PORTAL: &str = "https://discord.com/developers/applications";

pub const CREATE: &str = "This is the Discord Developer Portal's Applications page. Click 'New Application'. In the dialog, type Buer into the name field, tick the checkbox agreeing to the Developer Terms of Service and Developer Policy (the user has agreed to them), and click 'Create'. If a captcha, a login form or a password prompt appears, stop and return control: the user handles those. Done when the new application's page (General Information) is open.";
pub const INTENT: &str = "This is a Discord application's page in the Developer Portal. Open 'Bot' in the left sidebar. Under 'Privileged Gateway Intents', turn on 'Message Content Intent' (leave the other switches as they are), then click 'Save Changes' in the bar that appears. Done when the switch is on and the change is saved.";
pub const TOKEN: &str = "This is the Bot page of a Discord application in the Developer Portal. Click 'Reset Token' and confirm with 'Yes, do it!'. If Discord asks for a password or a two-factor code, stop and return control: the user enters it. When the new token is shown, click 'Copy'. Done when the token has been copied.";

#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    pub id: u64,
    pub app: String,
    pub title: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Outcome {
    pub completed: bool,
    pub summary: String,
}

/// The lfm CLI, with qwen as its planner.
pub struct Lfm {
    pub bin: PathBuf,
    pub api_base: String,
    pub model: String,
}

impl Lfm {
    /// lfm if it is installed and can plan with a Chat Completions model (`--api-base`).
    /// `BUER_LFM` names another binary.
    pub fn find(cfg: &Config) -> Option<Lfm> {
        let bin = std::env::var_os("BUER_LFM")
            .map(PathBuf::from)
            .or_else(|| buer_models::backends::which("lfm"))
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/bin/lfm")).filter(|p| p.exists()))?;
        let help = Command::new(&bin).arg("help").stderr(Stdio::null()).output().ok()?;
        String::from_utf8_lossy(&help.stdout).contains("--api-base").then(|| Lfm { bin, api_base: cfg.model.base_url.clone(), model: cfg.model.model.clone() })
    }

    pub fn windows(&self) -> Result<Vec<Window>> {
        let out = Command::new(&self.bin).args(["windows", "--json"]).stderr(Stdio::null()).output().context("run lfm windows")?;
        parse_windows(&String::from_utf8_lossy(&out.stdout))
    }

    /// One goal on one window. Its report stays in memory (it may hold screen text).
    pub fn act(&self, goal: &str, window: u64, max_steps: u32) -> Result<Outcome> {
        let out = Command::new(&self.bin)
            .args(["act", goal, "--window", &window.to_string(), "--json", "--max-steps", &max_steps.to_string()])
            .env("LFM_API_BASE", &self.api_base)
            .env("LFM_API_MODEL", &self.model)
            .stdin(Stdio::null())
            .output()
            .context("run lfm act")?;
        parse_act(&String::from_utf8_lossy(&out.stdout)).with_context(|| {
            let err = String::from_utf8_lossy(&out.stderr);
            let last = redact(err.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").trim());
            format!("lfm act gave no report ({}{last})", if last.is_empty() { format!("exit {}", out.status) } else { String::new() })
        })
    }
}

pub fn parse_windows(text: &str) -> Result<Vec<Window>> {
    let v: Value = serde_json::from_str(text.trim()).context("lfm windows --json: not JSON")?;
    Ok(v.as_array()
        .context("lfm windows --json: not a list")?
        .iter()
        .filter_map(|w| Some(Window { id: w["id"].as_u64()?, app: w["app"].as_str().unwrap_or("").into(), title: w["title"].as_str().unwrap_or("").into() }))
        .collect())
}

/// The act report: the last line of stdout that parses as a JSON object with `completed`.
pub fn parse_act(text: &str) -> Option<Outcome> {
    let whole = std::iter::once(text.trim());
    let v = whole.chain(text.lines().rev()).find_map(|l| serde_json::from_str::<Value>(l.trim()).ok().filter(|v| v.get("completed").is_some()))?;
    Some(Outcome { completed: v["completed"].as_bool().unwrap_or(false), summary: redact(v["summary"].as_str().unwrap_or("")) })
}

/// The browser window showing the portal.
pub fn portal(ws: &[Window]) -> Option<&Window> {
    ws.iter().find(|w| w.title.contains("Discord Developer Portal")).or_else(|| ws.iter().find(|w| w.title.contains("discord.com/developers")))
}

/// The portal is showing Discord's login page.
pub fn needs_login(w: &Window) -> bool {
    let t = w.title.to_lowercase();
    ["log in", "login", "로그인", "sign in"].iter().any(|k| t.contains(k))
}

/// Blank anything that looks like a bot token (three base64url parts joined by dots).
pub fn redact(s: &str) -> String {
    s.split(' ')
        .map(|w| {
            let parts: Vec<&str> = w.trim_matches(|c: char| !c.is_ascii_alphanumeric()).split('.').collect();
            let tokenish = parts.len() == 3 && w.len() >= 50 && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'));
            if tokenish { "[token]" } else { w }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// What setup needs from the person and the computer, so the flow can be tested.
pub trait Person {
    /// A yes/no question (default no).
    fn agree(&self, question: &str) -> bool;
    /// Wait until they press Enter.
    fn wait(&self, prompt: &str);
    fn say(&self, line: &str);
}

/// Wait for the portal's window (the browser was just asked to open it).
pub fn wait_for_portal(lfm: &Lfm, within: Duration) -> Result<Window> {
    let t = Instant::now();
    loop {
        if let Some(w) = portal(&lfm.windows()?) {
            return Ok(w.clone());
        }
        if t.elapsed() > within {
            bail!("no browser window with the Developer Portal appeared");
        }
        std::thread::sleep(Duration::from_millis(700));
    }
}

/// Run one goal; if lfm cannot finish it, the person does and presses Enter.
pub fn step(lfm: &Lfm, p: &dyn Person, what: &str, goal: &str, window: u64) -> Result<()> {
    p.say(&format!("   … {what} (qwen + d1)"));
    let o = lfm.act(goal, window, 20)?;
    if o.completed {
        p.say(&format!("   ✓ {what}"));
    } else {
        let why = if o.summary.is_empty() { String::new() } else { format!(": {}", o.summary) };
        p.wait(&format!("   ! could not finish \"{what}\" by itself{why}\n     Please finish it in the browser, then press Enter: "));
    }
    Ok(())
}

/// Create the application, turn on Message Content, and copy a fresh token; returns the token
/// once `check` (Discord's own answer) accepts it.
pub fn create_bot(lfm: &Lfm, p: &dyn Person, open: &dyn Fn(&str), paste: &dyn Fn() -> String, check: &dyn Fn(&str) -> Result<()>) -> Result<String> {
    if !p.agree("   Creating the bot means agreeing to Discord's Developer Terms of Service and Developer Policy\n   (https://discord.com/developers/docs/policies-and-agreements/developer-terms-of-service). Agree, and let Buer create an application named \"Buer\"? [y/N] ") {
        bail!("not agreed to the developer terms");
    }
    open(PORTAL);
    let mut w = wait_for_portal(lfm, Duration::from_secs(60))?;
    while needs_login(&w) {
        p.wait("   Log in to Discord in the browser (Buer never types your password), then press Enter: ");
        w = wait_for_portal(lfm, Duration::from_secs(10))?;
    }
    step(lfm, p, "create the application \"Buer\"", CREATE, w.id)?;
    step(lfm, p, "turn on Message Content Intent", INTENT, w.id)?;
    let before = paste();
    for attempt in 0..2 {
        if attempt == 0 {
            step(lfm, p, "reset and copy the bot token", TOKEN, w.id)?;
        } else {
            p.wait("   Copy the token yourself (Bot → Reset Token → Copy), then press Enter: ");
        }
        let t = paste().trim().to_string();
        if t.is_empty() || t == before.trim() {
            p.say("   ✗ the clipboard does not hold a new token");
            continue;
        }
        match check(&t) {
            Ok(()) => return Ok(t),
            Err(e) => p.say(&format!("   ✗ {e:#}")),
        }
    }
    bail!("no working token was copied")
}

/// The terminal as the person.
pub struct Terminal;

impl Person for Terminal {
    fn agree(&self, question: &str) -> bool {
        eprint!("{question}");
        let mut s = String::new();
        std::io::stdin().read_line(&mut s).is_ok() && matches!(s.trim().to_lowercase().as_str(), "y" | "yes" | "네" | "응" | "ㅇ")
    }
    fn wait(&self, prompt: &str) {
        eprint!("{prompt}");
        let mut s = String::new();
        let _ = std::io::stdin().read_line(&mut s);
    }
    fn say(&self, line: &str) {
        println!("{line}");
    }
}

/// The clipboard (`BUER_PASTE` names another command, for tests).
pub fn paste() -> String {
    let cmd = std::env::var("BUER_PASTE").unwrap_or_else(|_| "pbpaste".into());
    Command::new("sh").args(["-c", &cmd]).output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_portal_window_and_the_login_page() {
        let ws = parse_windows(r#"[{"app":"Finder","id":3,"title":"Downloads"},{"app":"Google Chrome","id":91,"pid":5,"bounds":[[0,0],[10,10]],"title":"Discord Developer Portal — My Applications — Discord"}]"#).unwrap();
        let w = portal(&ws).unwrap();
        assert_eq!(w.id, 91);
        assert!(!needs_login(w));
        assert!(needs_login(&Window { id: 1, app: "Safari".into(), title: "Discord Developer Portal | Log In".into() }));
        assert!(portal(&ws[..1]).is_none());
    }

    #[test]
    fn reads_the_act_report_and_hides_tokens() {
        let fake = format!("{}.{}.{}", "M".repeat(26), "Gx1a2b", "z".repeat(38));
        let out = format!("progress line\n{{\"goal\":\"g\",\"intent\":\"gui\",\"dryRun\":false,\"completed\":false,\"summary\":\"token {fake} shown\",\"steps\":[]}}\n");
        let o = parse_act(&out).unwrap();
        assert!(!o.completed);
        assert_eq!(o.summary, "token [token] shown");
        let pretty = "{\n  \"completed\": true,\n  \"summary\": \"saved\"\n}";
        assert_eq!(parse_act(pretty), Some(Outcome { completed: true, summary: "saved".into() }));
        assert!(parse_act("no report").is_none());
        assert_eq!(redact("v1.2.3 and a.b"), "v1.2.3 and a.b");
    }

    struct Scripted {
        agree: bool,
        log: std::sync::Mutex<Vec<String>>,
    }
    impl Person for Scripted {
        fn agree(&self, q: &str) -> bool {
            self.log.lock().unwrap().push(format!("agree? {}", q.contains("Developer Terms")));
            self.agree
        }
        fn wait(&self, prompt: &str) {
            self.log.lock().unwrap().push(format!("wait: {}", prompt.trim()));
        }
        fn say(&self, line: &str) {
            self.log.lock().unwrap().push(line.trim().to_string());
        }
    }

    /// A stand-in for lfm: a portal window, act goals logged with the planner it was given; the
    /// intent goal fails (the person finishes it), the token goal "copies" a token.
    fn fake_lfm(dir: &std::path::Path) -> Lfm {
        std::fs::create_dir_all(dir).unwrap();
        let script = dir.join("lfm");
        std::fs::write(
            &script,
            format!(
                r#"#!/bin/sh
d={d}
case "$1" in
  help) echo "lfm --api-base URL [--model ID]" ;;
  windows) echo '[{{"app":"Safari","id":42,"title":"Discord Developer Portal — My Applications"}}]' ;;
  act)
    echo "$2|$4|$LFM_API_BASE|$LFM_API_MODEL" >> "$d/acts"
    case "$2" in
      *"Message Content"*) echo '{{"completed":false,"summary":"the Save Changes bar did not appear"}}' ;;
      *"Reset Token"*) printf 'good-token' > "$d/clip"; echo '{{"completed":true,"summary":"copied"}}' ;;
      *) echo '{{"completed":true,"summary":"created"}}' ;;
    esac ;;
esac
"#,
                d = dir.display()
            ),
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        Lfm { bin: script, api_base: "http://127.0.0.1:23546/v1".into(), model: "qwen-fixture".into() }
    }

    #[test]
    fn creates_the_bot_with_lfm_and_hands_over_what_it_cannot_finish() {
        let dir = std::env::temp_dir().join(format!("buer-discord-auto-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lfm = fake_lfm(&dir);
        let p = Scripted { agree: true, log: Default::default() };
        let opened = std::sync::Mutex::new(vec![]);
        let clip = dir.join("clip");
        let paste = || std::fs::read_to_string(&clip).unwrap_or_default();
        let check = |t: &str| if t == "good-token" { Ok(()) } else { bail!("Discord rejected this token") };
        let t = create_bot(&lfm, &p, &|u| opened.lock().unwrap().push(u.to_string()), &paste, &check).unwrap();
        assert_eq!(t, "good-token");
        assert_eq!(*opened.lock().unwrap(), vec![PORTAL.to_string()]);
        let acts = std::fs::read_to_string(dir.join("acts")).unwrap();
        let goals: Vec<&str> = acts.lines().collect();
        assert_eq!(goals.len(), 3);
        for (line, goal) in goals.iter().zip([CREATE, INTENT, TOKEN]) {
            assert_eq!(*line, format!("{goal}|42|http://127.0.0.1:23546/v1|qwen-fixture"), "goal, window and qwen as the planner");
        }
        let log = p.log.lock().unwrap().join("\n");
        assert!(log.starts_with("agree? true"), "the terms come first: {log}");
        assert!(log.contains("could not finish \"turn on Message Content Intent\" by itself: the Save Changes bar did not appear"), "{log}");
        assert!(log.contains("✓ reset and copy the bot token"));

        // No agreement: nothing is opened and lfm is not run.
        let _ = std::fs::remove_file(dir.join("acts"));
        let no = Scripted { agree: false, log: Default::default() };
        let opened2 = std::sync::Mutex::new(vec![]);
        assert!(create_bot(&lfm, &no, &|u| opened2.lock().unwrap().push(u.to_string()), &paste, &check).is_err());
        assert!(opened2.lock().unwrap().is_empty() && !dir.join("acts").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
