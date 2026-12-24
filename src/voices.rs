//! Built-in IP voice catalog of Ming-3.0-tts-0.5b.
//!
//! The checkpoint has no voice-name table in `config.json` or `model.safetensors`:
//! built-in voices are fixed text-to-timbre associations learned during training.
//! This module holds the documented `ip` values from the upstream voice catalog,
//! embedded at compile time so the CLI can list them without loading the 2.9 GB
//! checkpoint or touching a GPU.
//!
//! Use [`find`] to validate `--ip` / `--voice`, [`search`] for interactive
//! filtering, and [`all`] for the full catalog.

use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Upstream catalog source, for provenance in `--json` output.
pub const CATALOG_SOURCE: &str =
    "https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md";

const DATA: &str = include_str!("voices.json");

/// One callable built-in IP voice. `ip` is passed verbatim as the `IP` field of
/// the structured task instruction (see `crate::tasks`); never translate or
/// normalize it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Voice {
    pub ip: String,
    /// `"zh"` or `"en"`.
    pub language: String,
    /// `"male"` / `"female"`, or `None` for undifferentiated character voices.
    pub gender: Option<String>,
    pub age: Option<String>,
    /// Emotion suffix for the 197 emotion-variant voices, e.g. `"高兴"`.
    /// Note: `"生气"` here is not the `--emotion` value `"愤怒"`.
    pub emotion: Option<String>,
    pub roles: Option<String>,
    pub description: Option<String>,
    pub scenes: Option<String>,
}

#[derive(Deserialize)]
struct Catalog {
    voices: Vec<Voice>,
}

fn catalog() -> &'static [Voice] {
    static VOICES: OnceLock<Vec<Voice>> = OnceLock::new();
    VOICES.get_or_init(|| {
        let catalog: Catalog = serde_json::from_str(DATA).expect("embedded voices.json");
        catalog.voices
    })
}

/// All documented built-in voices, in upstream catalog order.
pub fn all() -> &'static [Voice] {
    catalog()
}

/// Exact lookup by `ip` (case-sensitive; the exact string is part of the
/// model's training protocol).
pub fn find(ip: &str) -> Option<&'static Voice> {
    catalog().iter().find(|v| v.ip == ip)
}

/// Case-insensitive substring match over `ip`, roles, description, scenes and
/// emotion. An empty query returns all voices.
pub fn search(query: &str) -> Vec<&'static Voice> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return catalog().iter().collect();
    }
    catalog()
        .iter()
        .filter(|v| {
            [Some(v.ip.as_str()), v.roles.as_deref(), v.description.as_deref(),
             v.scenes.as_deref(), v.emotion.as_deref()]
                .into_iter()
                .flatten()
                .any(|field| field.to_lowercase().contains(&q))
        })
        .collect()
}

/// Compact suggestion list for an unknown `--ip` / `--voice` value.
/// Scores exact-prefix, substring, then character-overlap matches so typos
/// like `灵小柔柔` still get useful candidates.
pub fn suggest(name: &str, limit: usize) -> Vec<&'static str> {
    let q = name.trim().to_lowercase();
    if q.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(u8, usize, &str)> = catalog()
        .iter()
        .map(|v| v.ip.as_str())
        .map(|ip| {
            let lower = ip.to_lowercase();
            let rank = if lower == q {
                0
            } else if lower.starts_with(&q) || q.starts_with(&lower) {
                1
            } else if lower.contains(&q) || q.contains(&lower) {
                2
            } else {
                let overlap = q.chars().filter(|c| lower.contains(*c)).count();
                if overlap * 2 >= q.chars().count() {
                    3
                } else {
                    return (4, 0, ip);
                }
            };
            let overlap = q.chars().filter(|c| lower.contains(*c)).count();
            (rank, overlap, ip)
        })
        .filter(|(rank, _, _)| *rank < 4)
        .collect();
    scored.sort_by(|a, b| (a.0, std::cmp::Reverse(a.1), a.2.len(), a.2).cmp(
        &(b.0, std::cmp::Reverse(b.1), b.2.len(), b.2)));
    scored.into_iter().take(limit).map(|(_, _, ip)| ip).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_matches_upstream() {
        let voices = all();
        assert_eq!(voices.len(), 241);
        let mut seen = std::collections::HashSet::new();
        for v in voices {
            assert!(seen.insert(v.ip.as_str()), "duplicate ip: {}", v.ip);
            assert!(v.language == "zh" || v.language == "en");
        }
        assert_eq!(voices.iter().filter(|v| v.language == "zh").count(), 238);
        assert_eq!(voices.iter().filter(|v| v.language == "en").count(), 3);
        assert_eq!(voices.iter().filter(|v| v.emotion.is_some()).count(), 197);
    }

    #[test]
    fn lookups_and_suggestions() {
        let wukong = find("悟空").expect("悟空 must be in catalog");
        assert_eq!(wukong.language, "zh");
        assert_eq!(wukong.emotion, None);
        assert_eq!(find("灵小柔").unwrap().gender.as_deref(), Some("female"));
        assert_eq!(find("灵晓声_高兴").unwrap().emotion.as_deref(), Some("高兴"));
        assert_eq!(find("UK_George").unwrap().language, "en");
        assert!(find("悟空中").is_none());
        assert_eq!(search("").len(), 241);
        assert!(search("说书人").iter().any(|v| v.ip == "悟空"));
        assert_eq!(suggest("悟空", 1), vec!["悟空"]);
        assert!(suggest("灵小", 10).contains(&"灵小柔"));
        assert!(suggest("灵小柔柔", 5).contains(&"灵小柔"));
    }
}
