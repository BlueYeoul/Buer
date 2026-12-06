//! Schedules: cron expressions, intervals ("every 30m") and one-shots ("at 2026-12-07 09:00"),
//! persisted in `~/.buer/cron.json`.

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Datelike, Duration, Local, NaiveDate, NaiveDateTime, NaiveTime, TimeZone, Timelike};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq)]
pub enum Schedule {
    Cron { min: Vec<u32>, hour: Vec<u32>, dom: Vec<u32>, mon: Vec<u32>, dow: Vec<u32>, dom_any: bool, dow_any: bool },
    Every(Duration),
    At(NaiveDateTime),
}

fn field(spec: &str, lo: u32, hi: u32, names: &[&str]) -> Result<(Vec<u32>, bool)> {
    let any = spec == "*" || spec == "?";
    let mut out = vec![];
    for part in spec.split(',') {
        let (range, step) = match part.split_once('/') {
            Some((r, s)) => (r, s.parse::<u32>().context("bad step")?),
            None => (part, 1),
        };
        if step == 0 {
            bail!("step 0");
        }
        let parse = |x: &str| -> Result<u32> {
            if let Some(i) = names.iter().position(|n| n.eq_ignore_ascii_case(x)) {
                return Ok(i as u32 + lo);
            }
            x.parse::<u32>().with_context(|| format!("bad value `{x}`"))
        };
        let (a, b) = if range == "*" || range == "?" {
            (lo, hi)
        } else if let Some((a, b)) = range.split_once('-') {
            (parse(a)?, parse(b)?)
        } else {
            let a = parse(range)?;
            (a, if part.contains('/') { hi } else { a })
        };
        let b = if hi == 6 && b == 7 { 6 } else { b };
        let a = if hi == 6 && a == 7 { 0 } else { a };
        if a < lo || b > hi || a > b {
            bail!("value out of range {lo}-{hi} in `{spec}`");
        }
        out.extend((a..=b).step_by(step as usize));
    }
    out.sort();
    out.dedup();
    Ok((out, any))
}

impl Schedule {
    pub fn parse(s: &str, now: DateTime<Local>) -> Result<Schedule> {
        let t = s.trim();
        let lower = t.to_lowercase();
        if let Some(rest) = lower.strip_prefix("every ") {
            let rest = rest.trim();
            let split = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
            let n: i64 = rest[..split].trim().parse().unwrap_or(1);
            let unit = rest[split..].trim();
            let d = match unit {
                "s" | "sec" | "secs" | "second" | "seconds" => Duration::seconds(n),
                "m" | "min" | "mins" | "minute" | "minutes" => Duration::minutes(n),
                "h" | "hr" | "hrs" | "hour" | "hours" => Duration::hours(n),
                "d" | "day" | "days" => Duration::days(n),
                _ => bail!("unknown interval unit `{unit}` (use m, h or d)"),
            };
            if d < Duration::seconds(30) {
                bail!("interval must be at least 30 seconds");
            }
            return Ok(Schedule::Every(d));
        }
        if let Some(rest) = lower.strip_prefix("at ").or_else(|| lower.strip_prefix("once ")) {
            let rest = rest.trim();
            for f in ["%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M:%S"] {
                if let Ok(dt) = NaiveDateTime::parse_from_str(rest, f) {
                    return Ok(Schedule::At(dt));
                }
            }
            if let Ok(tm) = NaiveTime::parse_from_str(rest, "%H:%M") {
                let today = now.date_naive().and_time(tm);
                return Ok(Schedule::At(if today > now.naive_local() { today } else { today + Duration::days(1) }));
            }
            bail!("cannot parse time `{rest}` (use YYYY-MM-DD HH:MM or HH:MM)");
        }
        let f: Vec<&str> = t.split_whitespace().collect();
        if f.len() != 5 {
            bail!("schedule must be a 5-field cron expression, `every <n><m|h|d>`, or `at <time>`");
        }
        let days = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"];
        let months = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
        let (min, _) = field(f[0], 0, 59, &[])?;
        let (hour, _) = field(f[1], 0, 23, &[])?;
        let (dom, dom_any) = field(f[2], 1, 31, &[])?;
        let (mon, _) = field(f[3], 1, 12, &months)?;
        let (dow, dow_any) = field(f[4], 0, 6, &days)?;
        Ok(Schedule::Cron { min, hour, dom, mon, dow, dom_any, dow_any })
    }

    /// Next fire time strictly after `after`.
    pub fn next(&self, after: DateTime<Local>, anchor: DateTime<Local>) -> Option<DateTime<Local>> {
        match self {
            Schedule::Every(d) => {
                let mut t = anchor;
                if t <= after {
                    let n = ((after - t).num_seconds() / d.num_seconds().max(1)) + 1;
                    t += *d * n as i32;
                }
                Some(t)
            }
            Schedule::At(dt) => {
                let t = Local.from_local_datetime(dt).earliest()?;
                (t > after).then_some(t)
            }
            Schedule::Cron { min, hour, dom, mon, dow, dom_any, dow_any } => {
                let mut t = (after + Duration::minutes(1)).with_second(0)?.with_nanosecond(0)?;
                let limit = after + Duration::days(366 * 5);
                while t < limit {
                    if !mon.contains(&t.month()) {
                        let (y, m) = if t.month() == 12 { (t.year() + 1, 1) } else { (t.year(), t.month() + 1) };
                        t = Local.from_local_datetime(&NaiveDate::from_ymd_opt(y, m, 1)?.and_hms_opt(0, 0, 0)?).earliest()?;
                        continue;
                    }
                    let d_ok = dom.contains(&t.day());
                    let w_ok = dow.contains(&t.weekday().num_days_from_sunday());
                    let day_ok = match (dom_any, dow_any) {
                        (true, true) => true,
                        (true, false) => w_ok,
                        (false, true) => d_ok,
                        (false, false) => d_ok || w_ok,
                    };
                    if !day_ok {
                        t = Local.from_local_datetime(&(t.date_naive() + Duration::days(1)).and_hms_opt(0, 0, 0)?).earliest()?;
                        continue;
                    }
                    if !hour.contains(&t.hour()) {
                        t = (t + Duration::hours(1)).with_minute(0)?;
                        continue;
                    }
                    if !min.contains(&t.minute()) {
                        t += Duration::minutes(1);
                        continue;
                    }
                    return Some(t);
                }
                None
            }
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    pub name: String,
    pub schedule: String,
    pub prompt: String,
    pub enabled: bool,
    pub created: DateTime<Local>,
    #[serde(default)]
    pub last_run: Option<DateTime<Local>>,
    #[serde(default)]
    pub next_run: Option<DateTime<Local>>,
    #[serde(default)]
    pub last_status: Option<String>,
    /// Speak the result aloud when it finishes.
    #[serde(default)]
    pub speak: bool,
    /// Working directory for the run (default: Buer workspace).
    #[serde(default)]
    pub cwd: Option<PathBuf>,
}

pub struct Store {
    path: PathBuf,
}

struct Lock(PathBuf);
impl Drop for Lock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

impl Store {
    pub fn new(home: &Path) -> Store {
        Store { path: home.join("cron.json") }
    }

    fn lock(&self) -> Result<Lock> {
        let lp = self.path.with_extension("lock");
        for _ in 0..200 {
            match std::fs::OpenOptions::new().write(true).create_new(true).open(&lp) {
                Ok(_) => return Ok(Lock(lp)),
                Err(_) => {
                    // stale lock (older than 30 s) is broken
                    if let Ok(m) = std::fs::metadata(&lp).and_then(|m| m.modified()) {
                        if m.elapsed().map_or(false, |e| e.as_secs() > 30) {
                            let _ = std::fs::remove_file(&lp);
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
            }
        }
        bail!("cron store is locked")
    }

    pub fn load(&self) -> Result<Vec<Job>> {
        if !self.path.exists() {
            return Ok(vec![]);
        }
        Ok(serde_json::from_slice(&std::fs::read(&self.path)?).context("parse cron.json")?)
    }

    fn save(&self, jobs: &[Job]) -> Result<()> {
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(jobs)?)?;
        std::fs::rename(tmp, &self.path)?;
        Ok(())
    }

    /// Read-modify-write under a lock.
    pub fn update<T>(&self, f: impl FnOnce(&mut Vec<Job>) -> Result<T>) -> Result<T> {
        let _l = self.lock()?;
        let mut jobs = self.load()?;
        let r = f(&mut jobs)?;
        self.save(&jobs)?;
        Ok(r)
    }

    pub fn add(&self, name: &str, schedule: &str, prompt: &str, speak: bool, cwd: Option<PathBuf>) -> Result<Job> {
        let now = Local::now();
        let s = Schedule::parse(schedule, now)?;
        let next = s.next(now, now).context("schedule never fires")?;
        let job = Job { id: format!("j{}", now.format("%y%m%d%H%M%S%3f")), name: name.into(), schedule: schedule.into(), prompt: prompt.into(), enabled: true, created: now, last_run: None, next_run: Some(next), last_status: None, speak, cwd };
        let j = job.clone();
        self.update(|jobs| {
            jobs.push(j);
            Ok(())
        })?;
        Ok(job)
    }

    pub fn remove(&self, id: &str) -> Result<bool> {
        self.update(|jobs| {
            let n = jobs.len();
            jobs.retain(|j| j.id != id && j.name != id);
            Ok(jobs.len() != n)
        })
    }

    pub fn set_enabled(&self, id: &str, on: bool) -> Result<bool> {
        self.update(|jobs| {
            let mut hit = false;
            for j in jobs.iter_mut().filter(|j| j.id == id || j.name == id) {
                j.enabled = on;
                hit = true;
                if on {
                    let now = Local::now();
                    j.next_run = Schedule::parse(&j.schedule, now).ok().and_then(|s| s.next(now, now));
                }
            }
            Ok(hit)
        })
    }

    /// Claim jobs that are due now: advance their next_run atomically and return them.
    pub fn take_due(&self, now: DateTime<Local>) -> Result<Vec<Job>> {
        self.update(|jobs| {
            let mut due = vec![];
            for j in jobs.iter_mut() {
                if !j.enabled || j.next_run.is_none_or(|n| n > now) {
                    continue;
                }
                due.push(j.clone());
                j.last_run = Some(now);
                let s = Schedule::parse(&j.schedule, j.created).ok();
                j.next_run = s.as_ref().and_then(|s| s.next(now, j.next_run.unwrap_or(now)));
                if j.next_run.is_none() {
                    j.enabled = false; // one-shot finished
                }
            }
            Ok(due)
        })
    }

    pub fn finish(&self, id: &str, status: &str) -> Result<()> {
        self.update(|jobs| {
            for j in jobs.iter_mut().filter(|j| j.id == id) {
                j.last_status = Some(status.chars().take(300).collect());
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn at(s: &str) -> DateTime<Local> {
        Local.from_local_datetime(&NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap()).unwrap()
    }
    #[test]
    fn cron_next() {
        let now = at("2026-12-06 21:30");
        let s = Schedule::parse("0 9 * * mon-fri", now).unwrap();
        assert_eq!(s.next(now, now).unwrap(), at("2026-12-07 09:00")); // Monday
        let s = Schedule::parse("*/15 * * * *", now).unwrap();
        assert_eq!(s.next(now, now).unwrap(), at("2026-12-06 21:45"));
        let s = Schedule::parse("30 8 1 * *", now).unwrap();
        assert_eq!(s.next(now, now).unwrap(), at("2027-01-01 08:30"));
        let s = Schedule::parse("0 0 * * sun", now).unwrap();
        assert_eq!(s.next(now, now).unwrap(), at("2026-12-13 00:00"));
        assert!(Schedule::parse("61 * * * *", now).is_err());
    }
    #[test]
    fn intervals_and_oneshots() {
        let now = at("2026-12-06 21:30");
        let s = Schedule::parse("every 30m", now).unwrap();
        assert_eq!(s.next(now, now).unwrap(), at("2026-12-06 22:00"));
        assert_eq!(s.next(at("2026-12-06 22:10"), now).unwrap(), at("2026-12-06 22:30"));
        let s = Schedule::parse("at 09:00", now).unwrap();
        assert_eq!(s.next(now, now).unwrap(), at("2026-12-07 09:00"));
        let s = Schedule::parse("at 2026-12-06 21:00", now).unwrap();
        assert!(s.next(now, now).is_none());
        assert!(Schedule::parse("every 5s", now).is_err());
    }
    #[test]
    fn store_claims_due_jobs_once() {
        let dir = std::env::temp_dir().join(format!("buer-cron-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let st = Store::new(&dir);
        let j = st.add("ping", "every 1m", "say hi", false, None).unwrap();
        let later = j.next_run.unwrap() + Duration::seconds(1);
        assert_eq!(st.take_due(later).unwrap().len(), 1);
        assert_eq!(st.take_due(later).unwrap().len(), 0);
        assert!(st.load().unwrap()[0].next_run.unwrap() > later);
        assert!(st.remove("ping").unwrap());
        std::fs::remove_dir_all(dir).ok();
    }
}
