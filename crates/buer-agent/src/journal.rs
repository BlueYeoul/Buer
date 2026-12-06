//! Append-only, secret-redacted run journal (`~/.buer/journal/YYYY-MM-DD.jsonl`).

use regex::Regex;
use serde_json::{json, Value};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

pub struct Journal {
    dir: PathBuf,
    lock: Mutex<()>,
}

fn secret_patterns() -> &'static [Regex] {
    static P: OnceLock<Vec<Regex>> = OnceLock::new();
    P.get_or_init(|| {
        [
            r"(?i)\b(sk|pk|rk)-[A-Za-z0-9_\-]{16,}",
            r"\bgh[pousr]_[A-Za-z0-9]{20,}",
            r"\bxox[abpr]-[A-Za-z0-9\-]{10,}",
            r"\bAKIA[0-9A-Z]{16}\b",
            r"\bAIza[0-9A-Za-z_\-]{30,}",
            r"(?i)\b(password|passwd|secret|token|api[_-]?key|authorization)\b(\s*[:=]\s*|\s+)(bearer\s+)?[^\s,;'\x22]{4,}",
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
        ]
        .iter()
        .map(|p| Regex::new(p).unwrap())
        .collect()
    })
}

/// Replace anything that looks like a credential with a marker.
pub fn redact(s: &str) -> String {
    let mut out = s.to_string();
    for re in secret_patterns() {
        out = re
            .replace_all(&out, |c: &regex::Captures| match (c.get(1), c.get(2)) {
                (Some(k), Some(sep)) if c.len() > 3 => format!("{}{}[REDACTED]", k.as_str(), sep.as_str()),
                _ => "[REDACTED]".to_string(),
            })
            .into_owned();
    }
    out
}

fn redact_value(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(redact(s)),
        Value::Array(a) => Value::Array(a.iter().map(redact_value).collect()),
        Value::Object(o) => Value::Object(o.iter().map(|(k, v)| (k.clone(), redact_value(v))).collect()),
        x => x.clone(),
    }
}

impl Journal {
    pub fn new(dir: PathBuf) -> Journal {
        let _ = std::fs::create_dir_all(&dir);
        Journal { dir, lock: Mutex::new(()) }
    }

    pub fn record(&self, kind: &str, data: Value) {
        let now = chrono::Local::now();
        let line = json!({"ts": now.to_rfc3339(), "kind": kind, "data": redact_value(&data)});
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let path = self.dir.join(format!("{}.jsonl", now.format("%Y-%m-%d")));
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::redact;
    #[test]
    fn redacts_common_secrets() {
        let s = redact("key sk-abcdefghijklmnopqrstuv and password=hunter22 token: abcd1234 ghp_abcdefghijklmnopqrstuvwxyz12");
        assert!(!s.contains("hunter22") && !s.contains("sk-abc") && !s.contains("abcd1234") && !s.contains("ghp_"), "{s}");
        assert!(s.contains("password=[REDACTED]"), "{s}");
        assert_eq!(redact("nothing to hide"), "nothing to hide");
    }
}
