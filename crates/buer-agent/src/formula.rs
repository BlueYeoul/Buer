//! A small Excel formula evaluator so Buer can check workbook formulas without Excel.
//! Supports arithmetic, comparison, concatenation, cell/range/cross-sheet references and
//! common functions (SUM, AVERAGE, MIN, MAX, COUNT, COUNTA, IF, IFERROR, AND, OR, NOT,
//! ROUND*, ABS, SUMIF(S), COUNTIF(S), AVERAGEIF, SUMPRODUCT, VLOOKUP, MATCH, INDEX,
//! CONCAT, LEN, LEFT, RIGHT, MID, UPPER, LOWER, TRIM, PRODUCT, MEDIAN, POWER, SQRT, MOD, INT).

use crate::tools::xlsx::{col_to_num, parse_cell};
use std::collections::HashMap;
use umya_spreadsheet as us;

#[derive(Clone, Debug, PartialEq)]
pub enum V {
    Num(f64),
    Text(String),
    Bool(bool),
    Empty,
    Err(String),
    Range(Vec<Vec<V>>),
}

impl V {
    fn num(&self) -> Result<f64, String> {
        match self {
            V::Num(n) => Ok(*n),
            V::Bool(b) => Ok(*b as u8 as f64),
            V::Empty => Ok(0.0),
            V::Text(t) => t.trim().parse().map_err(|_| "#VALUE!".to_string()),
            V::Err(e) => Err(e.clone()),
            V::Range(r) => r.first().and_then(|x| x.first()).map_or(Ok(0.0), |v| v.num()),
        }
    }
    fn text(&self) -> String {
        match self {
            V::Num(n) => fmt_num(*n),
            V::Text(t) => t.clone(),
            V::Bool(b) => if *b { "TRUE".into() } else { "FALSE".into() },
            V::Empty => String::new(),
            V::Err(e) => e.clone(),
            V::Range(r) => r.first().and_then(|x| x.first()).map(|v| v.text()).unwrap_or_default(),
        }
    }
    fn truthy(&self) -> Result<bool, String> {
        match self {
            V::Bool(b) => Ok(*b),
            V::Text(t) if t.eq_ignore_ascii_case("true") => Ok(true),
            V::Text(t) if t.eq_ignore_ascii_case("false") => Ok(false),
            other => other.num().map(|n| n != 0.0),
        }
    }
    fn flat(&self) -> Vec<V> {
        match self {
            V::Range(r) => r.iter().flatten().cloned().collect(),
            v => vec![v.clone()],
        }
    }
}

pub fn fmt_num(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 { format!("{}", n as i64) } else { let s = format!("{:.10}", n); s.trim_end_matches('0').trim_end_matches('.').to_string() }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Str(String),
    Ref(Option<String>, String),
    Name(String),
    Op(String),
    LParen,
    RParen,
    Comma,
}

fn tokenize(s: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = s.chars().collect();
    let mut i = 0;
    let mut out = vec![];
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '"' {
            let mut t = String::new();
            i += 1;
            while i < c.len() {
                if c[i] == '"' {
                    if c.get(i + 1) == Some(&'"') {
                        t.push('"');
                        i += 2;
                        continue;
                    }
                    break;
                }
                t.push(c[i]);
                i += 1;
            }
            i += 1;
            out.push(Tok::Str(t));
        } else if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
            let st = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.' || ((c[i] == 'e' || c[i] == 'E') && c.get(i + 1).is_some_and(|d| d.is_ascii_digit() || *d == '-' || *d == '+'))) {
                if (c[i] == 'e' || c[i] == 'E') && (c[i + 1] == '-' || c[i + 1] == '+') {
                    i += 1;
                }
                i += 1;
            }
            let n: f64 = c[st..i].iter().collect::<String>().parse().map_err(|_| "#VALUE!")?;
            if c.get(i) == Some(&'%') {
                i += 1;
                out.push(Tok::Num(n / 100.0));
            } else {
                out.push(Tok::Num(n));
            }
        } else if ch == '\'' {
            // quoted sheet name
            let mut name = String::new();
            i += 1;
            while i < c.len() && !(c[i] == '\'' && c.get(i + 1) != Some(&'\'')) {
                if c[i] == '\'' {
                    i += 1;
                }
                name.push(c[i]);
                i += 1;
            }
            i += 1;
            if c.get(i) != Some(&'!') {
                return Err("#REF!".into());
            }
            i += 1;
            let st = i;
            while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '$' || c[i] == ':') {
                i += 1;
            }
            out.push(Tok::Ref(Some(name), c[st..i].iter().collect()));
        } else if ch.is_alphabetic() || ch == '_' || ch == '$' {
            let st = i;
            while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_' || c[i] == '.' || c[i] == '$') {
                i += 1;
            }
            let word: String = c[st..i].iter().collect();
            if c.get(i) == Some(&'!') {
                i += 1;
                let st2 = i;
                while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '$' || c[i] == ':') {
                    i += 1;
                }
                out.push(Tok::Ref(Some(word), c[st2..i].iter().collect()));
            } else if c.get(i) == Some(&'(') {
                out.push(Tok::Name(word.to_uppercase()));
            } else if is_ref(&word) {
                let mut r = word;
                if c.get(i) == Some(&':') {
                    let st2 = i;
                    i += 1;
                    while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '$') {
                        i += 1;
                    }
                    r.push_str(&c[st2..i].iter().collect::<String>());
                }
                out.push(Tok::Ref(None, r));
            } else {
                out.push(Tok::Name(word.to_uppercase()));
            }
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            if ["<>", "<=", ">="].contains(&two.as_str()) {
                out.push(Tok::Op(two));
                i += 2;
            } else {
                match ch {
                    '+' | '-' | '*' | '/' | '^' | '&' | '=' | '<' | '>' => out.push(Tok::Op(ch.to_string())),
                    '(' => out.push(Tok::LParen),
                    ')' => out.push(Tok::RParen),
                    ',' | ';' => out.push(Tok::Comma),
                    _ => return Err(format!("unsupported character `{ch}`")),
                }
                i += 1;
            }
        }
    }
    Ok(out)
}

fn is_ref(w: &str) -> bool {
    let w = w.replace('$', "");
    let split = w.find(|c: char| c.is_ascii_digit());
    matches!(split, Some(s) if s > 0 && s <= 3 && w[..s].chars().all(|c| c.is_ascii_alphabetic()) && w[s..].chars().all(|c| c.is_ascii_digit()))
}

#[derive(Debug, Clone)]
enum Expr {
    Lit(V),
    Ref(Option<String>, String),
    Unary(String, Box<Expr>),
    Bin(String, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

struct Parser {
    t: Vec<Tok>,
    p: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.t.get(self.p)
    }
    fn next(&mut self) -> Option<Tok> {
        let t = self.t.get(self.p).cloned();
        self.p += 1;
        t
    }
    fn op_is(&self, ops: &[&str]) -> Option<String> {
        match self.peek() {
            Some(Tok::Op(o)) if ops.contains(&o.as_str()) => Some(o.clone()),
            _ => None,
        }
    }
    fn expr(&mut self) -> Result<Expr, String> {
        self.cmp()
    }
    fn cmp(&mut self) -> Result<Expr, String> {
        let mut l = self.concat()?;
        while let Some(o) = self.op_is(&["=", "<>", "<", ">", "<=", ">="]) {
            self.p += 1;
            l = Expr::Bin(o, Box::new(l), Box::new(self.concat()?));
        }
        Ok(l)
    }
    fn concat(&mut self) -> Result<Expr, String> {
        let mut l = self.add()?;
        while self.op_is(&["&"]).is_some() {
            self.p += 1;
            l = Expr::Bin("&".into(), Box::new(l), Box::new(self.add()?));
        }
        Ok(l)
    }
    fn add(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        while let Some(o) = self.op_is(&["+", "-"]) {
            self.p += 1;
            l = Expr::Bin(o, Box::new(l), Box::new(self.mul()?));
        }
        Ok(l)
    }
    fn mul(&mut self) -> Result<Expr, String> {
        let mut l = self.pow()?;
        while let Some(o) = self.op_is(&["*", "/"]) {
            self.p += 1;
            l = Expr::Bin(o, Box::new(l), Box::new(self.pow()?));
        }
        Ok(l)
    }
    fn pow(&mut self) -> Result<Expr, String> {
        let mut l = self.unary()?;
        while self.op_is(&["^"]).is_some() {
            self.p += 1;
            l = Expr::Bin("^".into(), Box::new(l), Box::new(self.unary()?));
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if let Some(o) = self.op_is(&["-", "+"]) {
            self.p += 1;
            return Ok(Expr::Unary(o, Box::new(self.unary()?)));
        }
        self.primary()
    }
    fn primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Some(Tok::Num(n)) => Ok(Expr::Lit(V::Num(n))),
            Some(Tok::Str(s)) => Ok(Expr::Lit(V::Text(s))),
            Some(Tok::Ref(s, r)) => Ok(Expr::Ref(s, r)),
            Some(Tok::LParen) => {
                let e = self.expr()?;
                if self.next() != Some(Tok::RParen) {
                    return Err("missing )".into());
                }
                Ok(e)
            }
            Some(Tok::Name(n)) if self.peek() == Some(&Tok::LParen) => {
                self.p += 1;
                let mut args = vec![];
                if self.peek() == Some(&Tok::RParen) {
                    self.p += 1;
                    return Ok(Expr::Call(n, args));
                }
                loop {
                    if matches!(self.peek(), Some(Tok::Comma) | Some(Tok::RParen)) {
                        args.push(Expr::Lit(V::Empty));
                    } else {
                        args.push(self.expr()?);
                    }
                    match self.next() {
                        Some(Tok::Comma) => continue,
                        Some(Tok::RParen) => break,
                        _ => return Err("bad argument list".into()),
                    }
                }
                Ok(Expr::Call(n, args))
            }
            Some(Tok::Name(n)) if n == "TRUE" || n == "FALSE" => Ok(Expr::Lit(V::Bool(n == "TRUE"))),
            t => Err(format!("unexpected {t:?}")),
        }
    }
}

pub struct Evaluator<'a> {
    book: &'a us::Spreadsheet,
    memo: HashMap<(String, u32, u32), V>,
    stack: Vec<(String, u32, u32)>,
}

fn criteria_match(v: &V, crit: &V) -> bool {
    let c = crit.text();
    let (op, rest) = ["<>", ">=", "<=", "=", ">", "<"].iter().find(|o| c.starts_with(**o)).map(|o| (*o, &c[o.len()..])).unwrap_or(("=", c.as_str()));
    let rest_num = rest.trim().parse::<f64>().ok();
    match (v.num().ok().filter(|_| !matches!(v, V::Text(t) if t.trim().parse::<f64>().is_err())), rest_num) {
        (Some(a), Some(b)) if !matches!(v, V::Empty) || op != "=" => match op {
            "=" => a == b,
            "<>" => a != b,
            ">" => a > b,
            "<" => a < b,
            ">=" => a >= b,
            "<=" => a <= b,
            _ => false,
        },
        _ => {
            let a = v.text().to_lowercase();
            let b = rest.to_lowercase();
            let eq = if b.contains('*') || b.contains('?') { wildcard(&a, &b) } else { a == b };
            match op {
                "=" => eq,
                "<>" => !eq,
                _ => false,
            }
        }
    }
}

fn wildcard(s: &str, p: &str) -> bool {
    let (s, p): (Vec<char>, Vec<char>) = (s.chars().collect(), p.chars().collect());
    fn go(s: &[char], p: &[char]) -> bool {
        match p.first() {
            None => s.is_empty(),
            Some('*') => (0..=s.len()).any(|i| go(&s[i..], &p[1..])),
            Some('?') => !s.is_empty() && go(&s[1..], &p[1..]),
            Some(c) => s.first() == Some(c) && go(&s[1..], &p[1..]),
        }
    }
    go(&s, &p)
}

impl<'a> Evaluator<'a> {
    pub fn new(book: &'a us::Spreadsheet) -> Self {
        Evaluator { book, memo: HashMap::new(), stack: vec![] }
    }

    fn sheet(&self, name: &str) -> Option<&'a us::Worksheet> {
        self.book.get_sheet_collection().iter().find(|s| s.get_name().eq_ignore_ascii_case(name))
    }

    /// Value of one cell (evaluating its formula if it has one).
    pub fn cell(&mut self, sheet: &str, col: u32, row: u32) -> V {
        let key = (sheet.to_string(), col, row);
        if let Some(v) = self.memo.get(&key) {
            return v.clone();
        }
        if self.stack.contains(&key) || self.stack.len() > 200 {
            return V::Err("#CIRCULAR!".into());
        }
        let Some(ws) = self.sheet(sheet) else { return V::Err("#REF!".into()) };
        let v = match ws.get_cell((col, row)) {
            None => V::Empty,
            Some(c) if !c.get_formula().is_empty() => {
                self.stack.push(key.clone());
                let f = c.get_formula().to_string();
                let r = self.eval_formula(sheet, &f);
                self.stack.pop();
                match r {
                    V::Range(_) => V::Num(r.num().unwrap_or(0.0)),
                    V::Empty => V::Num(0.0),
                    x => x,
                }
            }
            Some(c) => {
                let raw = c.get_value().to_string();
                if raw.is_empty() {
                    V::Empty
                } else if let Some(n) = c.get_value_number().filter(|_| raw.trim().parse::<f64>().is_ok()) {
                    V::Num(n)
                } else if raw == "TRUE" || raw == "FALSE" {
                    V::Bool(raw == "TRUE")
                } else {
                    V::Text(raw)
                }
            }
        };
        self.memo.insert(key, v.clone());
        v
    }

    pub fn eval_formula(&mut self, sheet: &str, f: &str) -> V {
        let f = f.trim_start_matches('=');
        let toks = match tokenize(f) {
            Ok(t) => t,
            Err(e) => return V::Err(e),
        };
        let mut p = Parser { t: toks, p: 0 };
        match p.expr() {
            Ok(e) if p.p >= p.t.len() => self.eval(sheet, &e),
            Ok(_) => V::Err("#PARSE!".into()),
            Err(e) => V::Err(format!("#PARSE! {e}")),
        }
    }

    fn range(&mut self, sheet: &str, r: &str) -> V {
        let (a, b) = r.split_once(':').unwrap_or((r, r));
        let full_col = |s: &str| s.chars().all(|c| c.is_ascii_alphabetic() || c == '$');
        let ((c1, r1), (c2, r2)) = if full_col(a) && full_col(b) {
            let ws = self.sheet(sheet);
            let max_r = ws.map_or(1, |w| w.get_highest_row());
            match (col_to_num(&a.replace('$', "")), col_to_num(&b.replace('$', ""))) {
                (Ok(x), Ok(y)) => ((x, 1), (y, max_r.max(1))),
                _ => return V::Err("#REF!".into()),
            }
        } else {
            match (parse_cell(a), parse_cell(b)) {
                (Ok(x), Ok(y)) => (x, y),
                _ => return V::Err("#REF!".into()),
            }
        };
        let (c1, c2, r1, r2) = (c1.min(c2), c1.max(c2), r1.min(r2), r1.max(r2));
        if (c2 - c1 + 1) as u64 * (r2 - r1 + 1) as u64 > 200_000 {
            return V::Err("#RANGE_TOO_BIG!".into());
        }
        V::Range((r1..=r2).map(|r| (c1..=c2).map(|c| self.cell(sheet, c, r)).collect()).collect())
    }

    fn eval(&mut self, sheet: &str, e: &Expr) -> V {
        match e {
            Expr::Lit(v) => v.clone(),
            Expr::Ref(s, r) => {
                let sh = s.clone().unwrap_or_else(|| sheet.to_string());
                if r.contains(':') {
                    self.range(&sh, r)
                } else {
                    match parse_cell(r) {
                        Ok((c, row)) => self.cell(&sh, c, row),
                        Err(_) => V::Err("#REF!".into()),
                    }
                }
            }
            Expr::Unary(o, x) => match self.eval(sheet, x).num() {
                Ok(n) => V::Num(if o == "-" { -n } else { n }),
                Err(e) => V::Err(e),
            },
            Expr::Bin(o, a, b) => {
                let (a, b) = (self.eval(sheet, a), self.eval(sheet, b));
                if let V::Err(e) = &a {
                    return V::Err(e.clone());
                }
                if let V::Err(e) = &b {
                    return V::Err(e.clone());
                }
                match o.as_str() {
                    "&" => V::Text(a.text() + &b.text()),
                    "=" | "<>" | "<" | ">" | "<=" | ">=" => {
                        let ord = match (a.num(), b.num(), &a, &b) {
                            (Ok(x), Ok(y), l, r) if !matches!(l, V::Text(_)) && !matches!(r, V::Text(_)) => x.partial_cmp(&y),
                            _ => Some(a.text().to_lowercase().cmp(&b.text().to_lowercase())),
                        };
                        let Some(ord) = ord else { return V::Err("#VALUE!".into()) };
                        use std::cmp::Ordering::*;
                        V::Bool(match o.as_str() { "=" => ord == Equal, "<>" => ord != Equal, "<" => ord == Less, ">" => ord == Greater, "<=" => ord != Greater, _ => ord != Less })
                    }
                    _ => match (a.num(), b.num()) {
                        (Ok(x), Ok(y)) => match o.as_str() {
                            "+" => V::Num(x + y),
                            "-" => V::Num(x - y),
                            "*" => V::Num(x * y),
                            "/" => if y == 0.0 { V::Err("#DIV/0!".into()) } else { V::Num(x / y) },
                            "^" => V::Num(x.powf(y)),
                            _ => V::Err("#OP!".into()),
                        },
                        (Err(e), _) | (_, Err(e)) => V::Err(e),
                    },
                }
            }
            Expr::Call(name, args) => self.call(sheet, name, args),
        }
    }

    fn call(&mut self, sheet: &str, name: &str, args: &[Expr]) -> V {
        if name == "IF" {
            let c = match args.first().map(|a| self.eval(sheet, a)) {
                Some(v) => v.truthy(),
                None => return V::Err("#N/A".into()),
            };
            return match c {
                Ok(true) => args.get(1).map_or(V::Bool(true), |a| self.eval(sheet, a)),
                Ok(false) => args.get(2).map_or(V::Bool(false), |a| self.eval(sheet, a)),
                Err(e) => V::Err(e),
            };
        }
        if name == "IFERROR" {
            let v = args.first().map_or(V::Empty, |a| self.eval(sheet, a));
            return if matches!(v, V::Err(_)) { args.get(1).map_or(V::Empty, |a| self.eval(sheet, a)) } else { v };
        }
        let vals: Vec<V> = args.iter().map(|a| self.eval(sheet, a)).collect();
        let nums = |vals: &[V]| -> Result<Vec<f64>, String> {
            let mut out = vec![];
            for v in vals {
                match v {
                    V::Range(_) => {
                        for x in v.flat() {
                            match x {
                                V::Num(n) => out.push(n),
                                V::Err(e) => return Err(e),
                                _ => {}
                            }
                        }
                    }
                    V::Err(e) => return Err(e.clone()),
                    other => out.push(other.num()?),
                }
            }
            Ok(out)
        };
        let n = |i: usize| vals.get(i).map_or(Ok(0.0), |v| v.num());
        let r = (|| -> Result<V, String> {
            Ok(match name {
                "SUM" => V::Num(nums(&vals)?.iter().sum()),
                "PRODUCT" => V::Num(nums(&vals)?.iter().product()),
                "AVERAGE" => {
                    let v = nums(&vals)?;
                    if v.is_empty() { V::Err("#DIV/0!".into()) } else { V::Num(v.iter().sum::<f64>() / v.len() as f64) }
                }
                "MIN" => V::Num(nums(&vals)?.into_iter().fold(f64::INFINITY, f64::min)).clamp_inf(),
                "MAX" => V::Num(nums(&vals)?.into_iter().fold(f64::NEG_INFINITY, f64::max)).clamp_inf(),
                "MEDIAN" => {
                    let mut v = nums(&vals)?;
                    if v.is_empty() {
                        return Err("#NUM!".into());
                    }
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let m = v.len() / 2;
                    V::Num(if v.len() % 2 == 1 { v[m] } else { (v[m - 1] + v[m]) / 2.0 })
                }
                "COUNT" => V::Num(vals.iter().flat_map(|v| v.flat()).filter(|v| matches!(v, V::Num(_))).count() as f64),
                "COUNTA" => V::Num(vals.iter().flat_map(|v| v.flat()).filter(|v| !matches!(v, V::Empty)).count() as f64),
                "COUNTBLANK" => V::Num(vals.iter().flat_map(|v| v.flat()).filter(|v| matches!(v, V::Empty) || matches!(v, V::Text(t) if t.is_empty())).count() as f64),
                "AND" => V::Bool(vals.iter().flat_map(|v| v.flat()).filter(|v| !matches!(v, V::Empty)).map(|v| v.truthy()).collect::<Result<Vec<_>, _>>()?.iter().all(|b| *b)),
                "OR" => V::Bool(vals.iter().flat_map(|v| v.flat()).filter(|v| !matches!(v, V::Empty)).map(|v| v.truthy()).collect::<Result<Vec<_>, _>>()?.iter().any(|b| *b)),
                "NOT" => V::Bool(!vals.first().ok_or("#N/A")?.truthy()?),
                "ROUND" | "ROUNDUP" | "ROUNDDOWN" => {
                    let (x, d) = (n(0)?, n(1)? as i32);
                    let f = 10f64.powi(d);
                    let y = x * f;
                    let r = match name { "ROUND" => (y.abs() + 0.5 - 1e-9).floor() * y.signum(), "ROUNDUP" => y.abs().ceil() * y.signum(), _ => y.abs().floor() * y.signum() };
                    V::Num(r / f)
                }
                "INT" => V::Num(n(0)?.floor()),
                "ABS" => V::Num(n(0)?.abs()),
                "SQRT" => V::Num(n(0)?.sqrt()),
                "POWER" => V::Num(n(0)?.powf(n(1)?)),
                "MOD" => {
                    let (a, b) = (n(0)?, n(1)?);
                    if b == 0.0 { V::Err("#DIV/0!".into()) } else { V::Num(a - b * (a / b).floor()) }
                }
                "SUMIF" | "COUNTIF" | "AVERAGEIF" => {
                    let range = vals.first().ok_or("#N/A")?.flat();
                    let crit = vals.get(1).ok_or("#N/A")?.clone();
                    let sum_range = vals.get(2).map(|v| v.flat()).unwrap_or_else(|| range.clone());
                    let hits: Vec<usize> = range.iter().enumerate().filter(|(_, v)| criteria_match(v, &crit)).map(|(i, _)| i).collect();
                    match name {
                        "COUNTIF" => V::Num(hits.len() as f64),
                        _ => {
                            let xs: Vec<f64> = hits.iter().filter_map(|&i| match sum_range.get(i) { Some(V::Num(x)) => Some(*x), _ => None }).collect();
                            if name == "SUMIF" { V::Num(xs.iter().sum()) } else if xs.is_empty() { V::Err("#DIV/0!".into()) } else { V::Num(xs.iter().sum::<f64>() / xs.len() as f64) }
                        }
                    }
                }
                "SUMIFS" | "COUNTIFS" => {
                    let (target, pairs) = if name == "SUMIFS" { (Some(vals.first().ok_or("#N/A")?.flat()), &vals[1..]) } else { (None, &vals[..]) };
                    let ranges: Vec<(Vec<V>, V)> = pairs.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].flat(), c[1].clone())).collect();
                    let len = ranges.first().map_or(0, |r| r.0.len());
                    let hits: Vec<usize> = (0..len).filter(|&i| ranges.iter().all(|(r, c)| r.get(i).is_some_and(|v| criteria_match(v, c)))).collect();
                    match target {
                        Some(t) => V::Num(hits.iter().filter_map(|&i| match t.get(i) { Some(V::Num(x)) => Some(*x), _ => None }).sum()),
                        None => V::Num(hits.len() as f64),
                    }
                }
                "SUMPRODUCT" => {
                    let arrays: Vec<Vec<V>> = vals.iter().map(|v| v.flat()).collect();
                    let len = arrays.first().map_or(0, |a| a.len());
                    if arrays.iter().any(|a| a.len() != len) {
                        return Err("#VALUE!".into());
                    }
                    V::Num((0..len).map(|i| arrays.iter().map(|a| match &a[i] { V::Num(x) => *x, V::Bool(b) => *b as u8 as f64, _ => 0.0 }).product::<f64>()).sum())
                }
                "VLOOKUP" => {
                    let key = vals.first().ok_or("#N/A")?;
                    let V::Range(table) = vals.get(1).ok_or("#N/A")? else { return Err("#REF!".into()) };
                    let col = n(2)? as usize;
                    let approx = vals.get(3).map_or(Ok(true), |v| if matches!(v, V::Empty) { Ok(true) } else { v.truthy() })?;
                    if col == 0 || table.first().is_none_or(|r| col > r.len()) {
                        return Err("#REF!".into());
                    }
                    let found = if approx {
                        table.iter().rposition(|r| r.first().is_some_and(|v| matches!((v.num(), key.num()), (Ok(a), Ok(b)) if a <= b)))
                    } else {
                        table.iter().position(|r| r.first().is_some_and(|v| criteria_match(v, &V::Text(format!("={}", key.text())))))
                    };
                    found.map(|i| table[i][col - 1].clone()).unwrap_or(V::Err("#N/A".into()))
                }
                "MATCH" => {
                    let key = vals.first().ok_or("#N/A")?;
                    let list = vals.get(1).ok_or("#N/A")?.flat();
                    list.iter().position(|v| criteria_match(v, &V::Text(format!("={}", key.text())))).map(|i| V::Num(i as f64 + 1.0)).unwrap_or(V::Err("#N/A".into()))
                }
                "INDEX" => {
                    let V::Range(t) = vals.first().ok_or("#N/A")? else { return Err("#REF!".into()) };
                    let (r, c) = (n(1)? as usize, if vals.len() > 2 { n(2)? as usize } else { 1 });
                    let (r, c) = if t.len() == 1 && vals.len() == 2 { (1, r) } else { (r, c) };
                    t.get(r.wrapping_sub(1)).and_then(|row| row.get(c.wrapping_sub(1))).cloned().unwrap_or(V::Err("#REF!".into()))
                }
                "CONCAT" | "CONCATENATE" => V::Text(vals.iter().flat_map(|v| v.flat()).map(|v| v.text()).collect()),
                "LEN" => V::Num(vals.first().map_or(0, |v| v.text().chars().count()) as f64),
                "UPPER" => V::Text(vals.first().map(|v| v.text().to_uppercase()).unwrap_or_default()),
                "LOWER" => V::Text(vals.first().map(|v| v.text().to_lowercase()).unwrap_or_default()),
                "TRIM" => V::Text(vals.first().map(|v| v.text().split_whitespace().collect::<Vec<_>>().join(" ")).unwrap_or_default()),
                "LEFT" | "RIGHT" => {
                    let s: Vec<char> = vals.first().map(|v| v.text()).unwrap_or_default().chars().collect();
                    let k = if vals.len() > 1 { n(1)? as usize } else { 1 }.min(s.len());
                    V::Text(if name == "LEFT" { s[..k].iter().collect() } else { s[s.len() - k..].iter().collect() })
                }
                "MID" => {
                    let s: Vec<char> = vals.first().map(|v| v.text()).unwrap_or_default().chars().collect();
                    let st = (n(1)? as usize).saturating_sub(1).min(s.len());
                    let k = (n(2)? as usize).min(s.len() - st);
                    V::Text(s[st..st + k].iter().collect())
                }
                _ => V::Err(format!("#NAME? ({name})")),
            })
        })();
        r.unwrap_or_else(V::Err)
    }
}

trait ClampInf {
    fn clamp_inf(self) -> V;
}
impl ClampInf for V {
    fn clamp_inf(self) -> V {
        match self {
            V::Num(n) if n.is_infinite() => V::Num(0.0),
            v => v,
        }
    }
}

pub fn display(v: &V) -> String {
    match v {
        V::Range(_) => "#VALUE!".into(),
        v => v.text(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::xlsx::write_ops;
    use serde_json::json;

    #[test]
    fn evaluates_common_formulas() {
        let dir = std::env::temp_dir().join(format!("buer-formula-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("f.xlsx");
        write_ops(&p, &[
            json!({"op":"rename_sheet","name":"Data"}),
            json!({"op":"set_rows","start":"A1","rows":[["Item","Qty","Price","Total"],["Apple",3,1.5,"=B2*C2"],["Pear",4,2,"=B3*C3"],["Apple",2,1.5,"=B4*C4"]]}),
            json!({"op":"set","cell":"D5","value":"=SUM(D2:D4)"}),
            json!({"op":"add_sheet","name":"My Sum"}),
            json!({"op":"set_rows","sheet":"My Sum","start":"A1","rows":[
                ["=SUMIF(Data!A2:A4,\"Apple\",Data!D2:D4)", "=COUNTIF(Data!B2:B4,\">2\")", "=AVERAGE(Data!B2:B4)", "=IF(Data!D5>10,\"big\",\"small\")"],
                ["=VLOOKUP(\"Pear\",Data!A2:D4,4,FALSE)", "=ROUND(10/3,2)", "=\"Total: \"&Data!D5", "=IFERROR(1/0,\"div0\")"],
                ["=SUMPRODUCT(Data!B2:B4,Data!C2:C4)", "=INDEX(Data!A2:A4,MATCH(\"Pear\",Data!A2:A4,0))", "=MAX(Data!B:B)-MIN(Data!B2:B4)", "=SUMIFS(Data!D2:D4,Data!A2:A4,\"Apple\",Data!B2:B4,\">2\")"],
                ["='My Sum'!B2*2", "=A5", "=-2^2", "=AND(TRUE,1>0)"]
            ]}),
        ]).unwrap();
        let book = umya_spreadsheet::reader::xlsx::read(&p).unwrap();
        let mut ev = Evaluator::new(&book);
        let want = [
            ((1, 1), "7.5"), ((2, 1), "2"), ((3, 1), "3"), ((4, 1), "big"),
            ((1, 2), "8"), ((2, 2), "3.33"), ((3, 2), "Total: 15.5"), ((4, 2), "div0"),
            ((1, 3), "15.5"), ((2, 3), "Pear"), ((3, 3), "2"), ((4, 3), "4.5"),
            ((1, 4), "6.66"), ((2, 4), "#CIRCULAR!"), ((3, 4), "4"), ((4, 4), "TRUE"),
        ];
        assert_eq!(display(&ev.cell("Data", 4, 5)), "15.5");
        for ((c, r), w) in want {
            if r == 4 && c == 2 {
                continue; // A5 is empty in this sheet: =A5 → 0
            }
            assert_eq!(display(&ev.cell("My Sum", c, r)), w, "cell {c},{r}");
        }
        assert_eq!(display(&ev.cell("My Sum", 2, 4)), "0");
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn cycles_are_detected() {
        let dir = std::env::temp_dir().join(format!("buer-cycle-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.xlsx");
        write_ops(&p, &[json!({"op":"set","cell":"A1","value":"=B1+1"}), json!({"op":"set","cell":"B1","value":"=A1+1"})]).unwrap();
        let book = umya_spreadsheet::reader::xlsx::read(&p).unwrap();
        let mut ev = Evaluator::new(&book);
        assert!(matches!(ev.cell("Sheet1", 1, 1), V::Err(_)));
        std::fs::remove_dir_all(dir).ok();
    }
}
