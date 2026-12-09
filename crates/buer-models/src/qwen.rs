//! Select the local FastQwen expert format before scheduler admission or installer preparation.
use crate::mem::MB;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const FP8_MB: u64 = 40_000;
const Q6_MB: u64 = 34_000;
const STREAM_OVERHEAD_MB: u64 = 9 * 1024; // dense weights, scales, KV and scratch in the compact profile
pub const MIN_STREAM_MB: u64 = STREAM_OVERHEAD_MB + 1024;

pub fn is_serve(cmd: &[String]) -> bool {
    cmd.first()
        .and_then(|p| Path::new(p).file_name())
        .is_some_and(|n| n == "fastqwen")
        && cmd.get(1).is_some_and(|s| s == "serve")
}

fn value<'a>(cmd: &'a [String], flags: &[&str]) -> Option<&'a str> {
    cmd.windows(2)
        .rev()
        .find(|w| flags.contains(&w[0].as_str()))
        .map(|w| w[1].as_str())
}

#[derive(Clone)]
pub struct Prepare {
    program: String,
    model: PathBuf,
    bits: String,
}

impl Prepare {
    pub fn run(&self, cwd: Option<&Path>) -> Result<()> {
        let mut cmd = Command::new(&self.program);
        cmd.arg("quantize")
            .arg("-m")
            .arg(&self.model)
            .args(["--bits", &self.bits]);
        if let Some(dir) = cwd {
            cmd.current_dir(dir);
        }
        eprintln!("Buer: preparing Q{} experts for {}", self.bits, self.model.display());
        let status = cmd
            .status()
            .with_context(|| format!("start {} quantize", self.program))?;
        if !status.success() {
            bail!(
                "{} quantize --bits {} failed ({status}); check the engine version and model disk space",
                self.program,
                self.bits
            );
        }
        Ok(())
    }
}

/// Apply the same plan to a fresh install and to an existing saved serve command.
/// Explicit options and cost estimates remain authoritative.
pub fn configure(
    cmd: &mut Vec<String>,
    cost_mb: &mut u64,
    budget: u64,
    model_env: Option<&str>,
) -> Option<Prepare> {
    if !is_serve(cmd) {
        return None;
    }
    let model = value(cmd, &["-m", "--model"])
        .or(model_env)
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("FASTQWEN_MODEL").map(PathBuf::from))?;
    let budget_mb = budget / MB;
    let bits = match value(cmd, &["--bits"]) {
        Some("4") => "4",
        Some("6") => "6",
        Some(_) => return None, // the engine diagnoses the invalid option
        None if budget_mb < FP8_MB => {
            cmd.extend(["--bits".into(), "6".into()]);
            "6"
        }
        None => return None,
    };
    let mut estimate = Q6_MB;
    if budget_mb < Q6_MB {
        // One layer must fit in the expert pool. Limit the default working set of very small
        // machines; user-provided context, batch and cache sizes take precedence.
        if value(cmd, &["--expert-cache"]).is_none() {
            let pool_mb = budget_mb.saturating_sub(STREAM_OVERHEAD_MB).max(1024);
            let gb = pool_mb as f64 * MB as f64 / 1e9; // FastQwen takes decimal GB
            cmd.extend(["--expert-cache".into(), format!("{gb:.6}")]);
        }
        if let Some(gb) = value(cmd, &["--expert-cache"])
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
        {
            estimate = STREAM_OVERHEAD_MB.saturating_add((gb * 1e9 / MB as f64).round() as u64);
            cmd.retain(|a| a != "--pin-weights"); // the disk expert pool manages its own residency
            for (flags, default) in [
                (&["--expert-cache-dir"][..], "none"),
                (&["-b", "--batch-size"], "128"),
                (&["-c", "--ctx-size"], "8192"),
                (&["--cache-lanes"], "1"),
                (&["--cache-slots"], "1"),
            ] {
                if value(cmd, flags).is_none() {
                    cmd.extend([flags[0].into(), default.into()]);
                }
            }
        }
    }
    if *cost_mb == FP8_MB {
        *cost_mb = estimate;
    }
    Some(Prepare {
        program: cmd[0].clone(),
        model,
        bits: bits.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn command() -> Vec<String> {
        [
            "/tmp/fastqwen",
            "serve",
            "-m",
            "weights",
            "--draft",
            "mtp",
            "--pin-weights",
        ]
        .map(String::from)
        .to_vec()
    }

    #[test]
    fn selects_the_format_at_the_fp8_admission_boundary() {
        for (budget, quantized) in [(FP8_MB, false), (FP8_MB - 1, true), (36 * 1024, true)] {
            let mut cmd = command();
            let mut cost = FP8_MB;
            assert_eq!(configure(&mut cmd, &mut cost, budget * MB, None).is_some(), quantized);
            assert_eq!(value(&cmd, &["--bits"]), quantized.then_some("6"));
            assert_eq!(cost, if quantized { Q6_MB } else { FP8_MB });
            assert!(cmd.contains(&"--pin-weights".into()));
        }
    }

    #[test]
    fn small_budget_admits_the_streaming_profile_and_keeps_explicit_options() {
        let mut cmd = command();
        cmd.extend(["--ctx-size".into(), "2048".into()]);
        let mut cost = FP8_MB;
        let p = configure(&mut cmd, &mut cost, 20480 * MB, None).unwrap();
        assert_eq!((p.bits.as_str(), p.model.as_path()), ("6", Path::new("weights")));
        assert_eq!(cost, 20480);
        assert!(!cmd.contains(&"--pin-weights".into()));
        assert!(!cmd.contains(&"-c".into()));
        assert_eq!(value(&cmd, &["--ctx-size"]), Some("2048"));
        assert!(value(&cmd, &["--expert-cache"]).is_some());
        assert_eq!(value(&cmd, &["--draft"]), Some("mtp"));
    }

    #[test]
    fn honors_the_explicit_format_model_and_scheduler_cost() {
        let mut cmd = ["fastqwen", "serve", "--bits", "4"].map(String::from).to_vec();
        let mut cost = 12345;
        let p = configure(&mut cmd, &mut cost, 36 * 1024 * MB, Some("custom model")).unwrap();
        assert_eq!(p.bits, "4");
        assert_eq!(p.model, Path::new("custom model"));
        assert_eq!(cmd.iter().filter(|a| *a == "--bits").count(), 1);
        assert_eq!(cost, 12345);
    }
}
