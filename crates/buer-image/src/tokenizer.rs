//! Byte-level BPE (Qwen2 / GPT-2 style) from a Hugging Face tokenizer.json: NFC, the split regex,
//! byte-to-unicode mapping, ranked merges, and added (special) tokens matched verbatim.

use anyhow::{Context, Result};
use fancy_regex::Regex;
use std::collections::HashMap;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    ranks: HashMap<(String, String), usize>,
    special: Vec<(String, u32)>,
    split: Regex,
    byte_map: [char; 256],
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32).chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut m = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        m[*b as usize] = char::from_u32(c).unwrap();
    }
    m
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Tokenizer> {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(path).with_context(|| format!("read {}", path.display()))?)?;
        let model = &v["model"];
        let vocab: HashMap<String, u32> = model["vocab"].as_object().context("vocab")?.iter().map(|(k, id)| (k.clone(), id.as_u64().unwrap_or(0) as u32)).collect();
        let mut ranks = HashMap::new();
        for (r, m) in model["merges"].as_array().context("merges")?.iter().enumerate() {
            let (a, b) = match m {
                serde_json::Value::Array(p) => (p[0].as_str().unwrap_or("").to_string(), p[1].as_str().unwrap_or("").to_string()),
                serde_json::Value::String(s) => {
                    let mut it = s.splitn(2, ' ');
                    (it.next().unwrap_or("").to_string(), it.next().unwrap_or("").to_string())
                }
                _ => continue,
            };
            ranks.insert((a, b), r);
        }
        let mut special: Vec<(String, u32)> = v["added_tokens"].as_array().into_iter().flatten().map(|t| (t["content"].as_str().unwrap_or("").to_string(), t["id"].as_u64().unwrap_or(0) as u32)).collect();
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let pat = v["pre_tokenizer"]["pretokenizers"].as_array().and_then(|p| p.iter().find_map(|x| x["pattern"]["Regex"].as_str())).unwrap_or(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+").to_string();
        Ok(Tokenizer { vocab, ranks, special, split: Regex::new(&pat)?, byte_map: bytes_to_unicode() })
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.special.iter().find(|t| t.0 == s).map(|t| t.1).or_else(|| self.vocab.get(s).copied())
    }

    fn bpe(&self, word: &str, out: &mut Vec<u32>) {
        let mut parts: Vec<String> = word.chars().map(|c| c.to_string()).collect();
        while parts.len() > 1 {
            let best = (0..parts.len() - 1).filter_map(|i| self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())).map(|r| (*r, i))).min();
            let Some((_, i)) = best else { break };
            let merged = format!("{}{}", parts[i], parts[i + 1]);
            parts[i] = merged;
            parts.remove(i + 1);
        }
        for p in parts {
            if let Some(id) = self.vocab.get(&p) {
                out.push(*id);
            }
        }
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let text: String = text.nfc().collect();
        for m in self.split.find_iter(&text).flatten() {
            let mapped: String = m.as_str().bytes().map(|b| self.byte_map[b as usize]).collect();
            self.bpe(&mapped, out);
        }
    }

    /// Token ids; added tokens (`<|im_start|>` …) are recognized anywhere in the text.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = vec![];
        let mut rest = text;
        while !rest.is_empty() {
            let hit = self.special.iter().filter_map(|(s, id)| rest.find(s.as_str()).map(|p| (p, s.len(), *id))).min_by_key(|h| (h.0, usize::MAX - h.1));
            match hit {
                Some((p, n, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + n..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }
}
