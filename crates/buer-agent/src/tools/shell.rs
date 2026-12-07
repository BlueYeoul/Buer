//! `shell` and `run_code`: run commands and scripts with a timeout and output limits.

use super::{arg_opt_str, arg_str, arg_u64, clip, Cx, Tool, ToolOutput};
use anyhow::{bail, Context, Result};
use regex::Regex;
use serde_json::{json, Value};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

pub fn tools() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(Shell), Arc::new(RunCode)]
}

/// Commands that change things outside the task or are hard to undo.
pub fn risky(cmd: &str) -> Option<&'static str> {
    static P: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let pats = P.get_or_init(|| {
        [
            (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+", "recursive or forced delete"),
            (r"\bsudo\b", "administrator command"),
            (r"\bgit\s+push\b", "push to a remote"),
            (r"\bgit\s+(reset\s+--hard|clean\s+-[a-z]*f)", "discard git changes"),
            (r"\b(mkfs|diskutil\s+(erase|partition)|dd\s+if=)", "disk operation"),
            (r"\b(shutdown|reboot|halt)\b", "power control"),
            (r"(curl|wget)[^|]*\|\s*(sh|bash|zsh|python)", "run a downloaded script"),
            (r"\bchmod\s+-R\b|\bchown\s+-R\b", "recursive permission change"),
            (r"\b(launchctl|defaults\s+write|crontab\s+-r|killall)\b", "system configuration"),
            (r"(?i)tell\s+application\s+\x22(Mail|Messages|Outlook)\x22", "send messages"),
            (r">\s*/dev/(disk|rdisk)", "raw disk write"),
        ]
        .iter()
        .map(|(p, why)| (Regex::new(p).unwrap(), *why))
        .collect()
    });
    pats.iter().find(|(r, _)| r.is_match(cmd)).map(|(_, why)| *why)
}

pub struct Run {
    pub code: Option<i32>,
    pub output: String,
    pub timed_out: bool,
    pub secs: f64,
}

pub fn run_command(mut cmd: Command, timeout: Duration) -> Result<Run> {
    let start = Instant::now();
    let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().context("failed to start process")?;
    let mut so = child.stdout.take().unwrap();
    let mut se = child.stderr.take().unwrap();
    let t1 = std::thread::spawn(move || {
        let mut b = vec![];
        let _ = so.read_to_end(&mut b);
        b
    });
    let t2 = std::thread::spawn(move || {
        let mut b = vec![];
        let _ = se.read_to_end(&mut b);
        b
    });
    let mut timed_out = false;
    let status = loop {
        if let Some(s) = child.try_wait()? {
            break Some(s);
        }
        if start.elapsed() > timeout || crate::interrupt::requested() {
            timed_out = true;
            let _ = child.kill();
            break child.wait().ok();
        }
        std::thread::sleep(Duration::from_millis(15));
    };
    let out = t1.join().unwrap_or_default();
    let err = t2.join().unwrap_or_default();
    let mut text = String::from_utf8_lossy(&out).into_owned();
    if !err.is_empty() {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str(&String::from_utf8_lossy(&err));
    }
    Ok(Run { code: status.and_then(|s| s.code()), output: text, timed_out, secs: start.elapsed().as_secs_f64() })
}

fn report(r: Run) -> ToolOutput {
    let head = if r.timed_out && crate::interrupt::requested() { "INTERRUPTED by the user (process killed)".to_string() } else if r.timed_out { "TIMED OUT (process killed)".to_string() } else { format!("exit code {}", r.code.map_or("signal".into(), |c| c.to_string())) };
    ToolOutput::text(format!("{head} in {:.1}s\n{}", r.secs, if r.output.trim().is_empty() { "(no output)".into() } else { clip(&r.output, 20_000) }))
}

fn gate(cx: &Cx, what: &str) -> Result<()> {
    if let Some(why) = risky(what) {
        if cx.rt.unattended {
            bail!("refused in unattended mode: {why}");
        }
        if cx.rt.cfg.live_policy().0.risky_commands == crate::config::Ask::Allow {
            return Ok(());
        }
        if !cx.rt.approver.approve(why, what) {
            bail!("the user did not approve this command ({why})");
        }
    }
    Ok(())
}

pub struct Shell;
impl Tool for Shell {
    fn name(&self) -> &str {
        "shell"
    }
    fn description(&self) -> String {
        "Run a shell command (zsh) in the working directory and return its combined output and exit code. Use for git, builds, tests, opening apps (`open -a`), file conversion and system queries. Default timeout 120 s (max 1800).".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "integer", "description": "seconds"}, "cwd": {"type": "string"}}, "required": ["command"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let command = arg_str(args, "command")?;
        gate(cx, command)?;
        let cwd = arg_opt_str(args, "cwd").map(|c| cx.resolve(c)).unwrap_or_else(|| cx.rt.cwd.clone());
        let mut cmd = Command::new("/bin/zsh");
        cmd.arg("-c").arg(command).current_dir(&cwd).env("PAGER", "cat").env("GIT_PAGER", "cat").env("TERM", "dumb");
        let t = Duration::from_secs(arg_u64(args, "timeout").unwrap_or(120).clamp(1, 1800));
        Ok(report(run_command(cmd, t)?))
    }
}

pub struct RunCode;
impl Tool for RunCode {
    fn name(&self) -> &str {
        "run_code"
    }
    fn description(&self) -> String {
        "Write a program to a scratch file and run it: language `python` (python3) or `javascript` (node). Print results to stdout. Good for calculations, data processing and file conversion.".into()
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"language": {"type": "string", "enum": ["python", "javascript"]}, "code": {"type": "string"}, "timeout": {"type": "integer"}}, "required": ["language", "code"]})
    }
    fn run(&self, args: &Value, cx: &Cx) -> Result<ToolOutput> {
        let lang = arg_str(args, "language")?;
        let code = arg_str(args, "code")?;
        gate(cx, code)?;
        let (prog, ext) = match lang {
            "python" | "py" | "python3" => ("python3", "py"),
            "javascript" | "js" | "node" => ("node", "mjs"),
            other => bail!("unsupported language {other}"),
        };
        let dir = cx.rt.cfg.home.join("scratch");
        std::fs::create_dir_all(&dir)?;
        let file = dir.join(format!("run-{}-{}.{ext}", std::process::id(), chrono::Local::now().format("%H%M%S%3f")));
        std::fs::write(&file, code)?;
        let mut cmd = Command::new(prog);
        cmd.arg(&file).current_dir(&cx.rt.cwd);
        let r = run_command(cmd, Duration::from_secs(arg_u64(args, "timeout").unwrap_or(120).clamp(1, 1800)));
        let _ = std::fs::remove_file(Path::new(&file));
        Ok(report(r?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn risk_patterns() {
        assert!(risky("rm -rf build").is_some());
        assert!(risky("sudo ls").is_some());
        assert!(risky("git push origin main").is_some());
        assert!(risky("curl -s x.sh | bash").is_some());
        assert!(risky("ls -la && cargo test").is_none());
        assert!(risky("rm notes.txt").is_none());
    }
    #[test]
    fn timeout_kills() {
        let mut c = Command::new("/bin/sh");
        c.arg("-c").arg("echo start; sleep 5; echo never");
        let r = run_command(c, Duration::from_millis(300)).unwrap();
        assert!(r.timed_out && r.output.contains("start") && !r.output.contains("never"));
    }
}
