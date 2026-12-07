//! `buer service`: keep Buer running across logins and reboots with launchd user agents.
//!
//! - `dev.buer.daemon`: `buer daemon` (scheduled jobs and the model scheduler, which loads Qwen)
//! - `dev.buer.discord`: `buer discord run`, when a bot token and an owner are set up
//!
//! Both start at login and launchd restarts them if they exit. They run as the user (no
//! administrator rights), log to `~/.buer/logs/` and are removed by `buer service uninstall`.

use anyhow::{bail, Context, Result};
use buer_agent::config::Config;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const DAEMON: &str = "dev.buer.daemon";
pub const DISCORD: &str = "dev.buer.discord";

fn agents_dir() -> PathBuf {
    std::env::var_os("BUER_LAUNCH_AGENTS").map(PathBuf::from).unwrap_or_else(|| buer_agent::config::home_dir().join("Library/LaunchAgents"))
}

pub fn plist_path(label: &str) -> PathBuf {
    agents_dir().join(format!("{label}.plist"))
}

fn uid() -> u32 {
    unsafe { libc::getuid() }
}

fn launchctl(args: &[&str]) -> std::io::Result<std::process::Output> {
    let prog = std::env::var("BUER_LAUNCHCTL").unwrap_or_else(|_| "launchctl".into());
    Command::new(prog).args(args).output()
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// The launchd property list for one agent.
pub fn plist(label: &str, program: &Path, args: &[&str], home: &Path, log: &Path) -> String {
    let h = buer_agent::config::home_dir();
    let path = format!("{}:{}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", h.join(".local/bin").display(), h.join(".cargo/bin").display());
    let mut argv = format!("    <string>{}</string>\n", xml_escape(&program.display().to_string()));
    for a in args {
        argv.push_str(&format!("    <string>{}</string>\n", xml_escape(a)));
    }
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{label}</string>
  <key>ProgramArguments</key>
  <array>
{argv}  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>BUER_HOME</key><string>{home}</string>
    <key>PATH</key><string>{path}</string>
    <key>LANG</key><string>en_US.UTF-8</string>
  </dict>
  <key>WorkingDirectory</key><string>{wd}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>15</integer>
  <key>ProcessType</key><string>Interactive</string>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict>
</plist>
"#,
        home = xml_escape(&home.display().to_string()),
        path = xml_escape(&path),
        wd = xml_escape(&home.join("workspace").display().to_string()),
        log = xml_escape(&log.display().to_string()),
    )
}

/// Loaded in launchd, and its pid if it runs.
pub fn state(label: &str) -> Option<Option<u32>> {
    let out = launchctl(&["print", &format!("gui/{}/{label}", uid())]).ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.lines().find_map(|l| l.trim().strip_prefix("pid = ").and_then(|p| p.trim().parse().ok())))
}

pub fn installed(label: &str) -> bool {
    plist_path(label).exists()
}

/// Write the agent and (re)load it.
fn install_one(label: &str, args: &[&str], cfg: &Config, log_name: &str) -> Result<()> {
    let exe = std::fs::canonicalize(std::env::current_exe()?)?;
    let logs = cfg.home.join("logs");
    std::fs::create_dir_all(&logs)?;
    std::fs::create_dir_all(agents_dir())?;
    let path = plist_path(label);
    std::fs::write(&path, plist(label, &exe, args, &cfg.home, &logs.join(log_name)))?;
    let domain = format!("gui/{}", uid());
    let _ = launchctl(&["bootout", &format!("{domain}/{label}")]);
    // bootout returns before the job is gone; bootstrapping too early fails with EIO.
    let t = std::time::Instant::now();
    while state(label).is_some() && t.elapsed() < std::time::Duration::from_secs(10) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    let mut last = String::new();
    for _ in 0..5 {
        let out = launchctl(&["bootstrap", &domain, &path.display().to_string()]).context("run launchctl")?;
        if out.status.success() {
            return Ok(());
        }
        last = String::from_utf8_lossy(&out.stderr).trim().to_string();
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
    bail!("launchctl bootstrap {label}: {last}")
}

fn uninstall_one(label: &str) -> Result<bool> {
    let path = plist_path(label);
    let _ = launchctl(&["bootout", &format!("gui/{}/{label}", uid())]);
    if path.exists() {
        std::fs::remove_file(&path)?;
        return Ok(true);
    }
    Ok(false)
}

/// Stop a copy started by hand (`buer discord start`, a foreground daemon) so launchd's is the only one.
fn stop_pidfile(cfg: &Config, file: &str) {
    let Ok(s) = std::fs::read_to_string(cfg.home.join(file)) else { return };
    let Ok(pid) = s.trim().parse::<i32>() else { return };
    if pid > 0 && unsafe { libc::kill(pid, 0) } == 0 && state_pid_of(file) != Some(pid as u32) {
        unsafe { libc::kill(pid, libc::SIGTERM) };
        for _ in 0..50 {
            if unsafe { libc::kill(pid, 0) } != 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
    }
}

fn state_pid_of(file: &str) -> Option<u32> {
    let label = if file == "discord.pid" { DISCORD } else { DAEMON };
    state(label).flatten()
}

pub fn discord_ready(cfg: &Config) -> bool {
    crate::discord::token(cfg).is_ok() && !cfg.discord.allowed_users.is_empty()
}

/// Install the Discord agent only (used by `buer discord setup` and `start`).
pub fn install_discord(cfg: &Config) -> Result<()> {
    stop_pidfile(cfg, "discord.pid");
    install_one(DISCORD, &["discord", "run"], cfg, "discord.log")
}

pub fn uninstall_discord() -> Result<bool> {
    uninstall_one(DISCORD)
}

pub fn install(cfg: &Config, with_discord: bool) -> Result<()> {
    stop_pidfile(cfg, "daemon.pid");
    install_one(DAEMON, &["daemon"], cfg, "daemon.log")?;
    println!("✓ {DAEMON}: buer daemon (scheduled jobs, model scheduler) starts at login and after a crash");
    if with_discord && discord_ready(cfg) {
        install_discord(cfg)?;
        println!("✓ {DISCORD}: the Discord bot starts at login and after a crash");
    } else if with_discord {
        println!("· Discord is not set up yet: `buer discord setup` adds the bot to the service");
    }
    for w in external_paths(cfg) {
        println!("! {w}");
    }
    println!("  logs: {}", cfg.home.join("logs").display());
    Ok(())
}

/// Model commands that live on an external volume: at login launchd may start before the
/// volume is mounted, and macOS holds a background process at the first read of a removable
/// volume until someone answers its dialog. Copy those programs to the internal disk.
pub fn external_paths(cfg: &Config) -> Vec<String> {
    let Ok(b) = std::fs::read(cfg.home.join("models.json")) else { return vec![] };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&b) else { return vec![] };
    let mut out = vec![];
    for m in v["models"].as_array().into_iter().flatten().filter(|m| m["enabled"].as_bool().unwrap_or(true)) {
        let b = &m["backend"];
        let paths = b["cmd"].as_array().into_iter().flatten().filter_map(|x| x.as_str()).chain(b["cwd"].as_str());
        for p in paths.filter(|p| p.starts_with("/Volumes/")) {
            out.push(format!("{}: {p} is on an external volume; the background service may wait on a macOS dialog for it, or start before it is mounted. Copy it to the internal disk and update ~/.buer/models.json.", m["name"].as_str().unwrap_or("?")));
        }
        // Image engines read their weights from the Hugging Face cache, which may be a link to
        // an external volume: the first background read waits on the same macOS dialog.
        let name = m["name"].as_str().unwrap_or("?");
        if let Some(root) = buer_models::config::image_engine_weights(name) {
            let weight = Some(root).and_then(|p| std::fs::read_dir(p.join("transformer")).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.extension().is_some_and(|x| x == "safetensors")));
            if let Some(real) = weight.and_then(|p| std::fs::canonicalize(p).ok()).and_then(|p| p.parent().map(|d| d.to_path_buf())) {
                if real.starts_with("/Volumes/") {
                    out.push(format!("{name}: its weights are on an external volume ({}); started in the background, buer-image waits until macOS's prompt to read that volume is answered, and loads at that disk's speed. Moving the weights to the internal disk avoids both.", real.display()));
                }
            }
        }
    }
    out
}

pub fn print_status(cfg: &Config) {
    for (label, what) in [(DAEMON, "daemon "), (DISCORD, "discord")] {
        let s = match (installed(label), state(label)) {
            (false, _) => "not installed".to_string(),
            (true, None) => "installed, not loaded (run `buer service install`)".to_string(),
            (true, Some(Some(pid))) => format!("running (pid {pid})"),
            (true, Some(None)) => "loaded, not running (launchd restarts it; see the log)".to_string(),
        };
        println!("{what}  {s}");
    }
    println!("logs     {}", cfg.home.join("logs").display());
    for w in external_paths(cfg) {
        println!("! {w}");
    }
}

pub fn cmd(cfg: Config, args: &[String]) -> Result<()> {
    match args.first().map(String::as_str).unwrap_or("status") {
        "install" => install(&cfg, !args.iter().any(|a| a == "--no-discord")),
        "uninstall" | "remove" => {
            let a = uninstall_one(DAEMON)?;
            let b = uninstall_one(DISCORD)?;
            println!("{}", if a || b { "removed Buer's login agents (Buer no longer starts by itself)" } else { "nothing was installed" });
            Ok(())
        }
        "restart" => {
            for label in [DAEMON, DISCORD] {
                if installed(label) {
                    let _ = launchctl(&["kickstart", "-k", &format!("gui/{}/{label}", uid())]);
                    println!("restarted {label}");
                }
            }
            Ok(())
        }
        "status" => {
            print_status(&cfg);
            Ok(())
        }
        other => bail!("unknown service command {other}\n\nbuer service install [--no-discord] | uninstall | restart | status"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plist_is_well_formed() {
        let p = plist(DAEMON, Path::new("/x/buer"), &["daemon"], Path::new("/h/.buer"), Path::new("/h/.buer/logs/daemon.log"));
        for want in ["<string>dev.buer.daemon</string>", "<string>/x/buer</string>\n    <string>daemon</string>", "<key>KeepAlive</key><true/>", "<key>RunAtLoad</key><true/>", "/h/.buer/logs/daemon.log", "<key>BUER_HOME</key><string>/h/.buer</string>"] {
            assert!(p.contains(want), "{want}\n{p}");
        }
        let out = Command::new("plutil").args(["-lint", "-"]).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).spawn().and_then(|mut c| {
            use std::io::Write;
            c.stdin.take().unwrap().write_all(p.as_bytes())?;
            c.wait_with_output()
        });
        if let Ok(o) = out {
            assert!(o.status.success(), "plutil: {}", String::from_utf8_lossy(&o.stdout));
        }
        assert!(plist("a", Path::new("/a&b"), &[], Path::new("/h"), Path::new("/l")).contains("/a&amp;b"));
    }
}
