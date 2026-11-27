//! Port of the reference text normaliser (`frontend/talker_tn`):
//! `TalkerPreProcessor` -> clause splitter with protected entity spans ->
//! `EntityNormalizer` + shipped OpenFST (`zh_tn` / `en_tn`) automata ->
//! `normalize_text_kit`.

use std::cell::RefCell;

use anyhow::{Context, Result};
use fancy_regex::Regex;
use rustfst::algorithms::compose::compose;
use rustfst::algorithms::tr_compares::ILabelCompare;
use rustfst::algorithms::tr_sort;
use rustfst::prelude::*;

pub mod entities;
pub mod number_en;

/// Byte-string FST: one state per byte, ilabel == olabel == the byte.
fn string_fst(text: &str) -> VectorFst<TropicalWeight> {
    let mut fst: VectorFst<TropicalWeight> = VectorFst::new();
    let mut prev = fst.add_state();
    fst.set_start(prev).unwrap();
    for b in text.as_bytes() {
        let next = fst.add_state();
        fst.add_tr(
            prev,
            Tr::new(*b as u32, *b as u32, TropicalWeight::one(), next),
        )
        .unwrap();
        prev = next;
    }
    fst.set_final(prev, TropicalWeight::one()).unwrap();
    fst
}

/// Output-label string of the cheapest (unique) path.
fn best_path_output(fst: &VectorFst<TropicalWeight>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut state = match fst.start() {
        Some(s) => s,
        None => return out,
    };
    loop {
        let trs = fst.get_trs(state).unwrap();
        let trs = trs.trs();
        if trs.is_empty() {
            break;
        }
        let (olabel, nextstate) = (trs[0].olabel, trs[0].nextstate);
        if olabel != 0 {
            out.push(olabel as u8);
        }
        state = nextstate;
    }
    out
}

pub struct TnFst {
    tagger: VectorFst<TropicalWeight>,
    verbalizer: VectorFst<TropicalWeight>,
    ordertype: &'static str,
}

impl TnFst {
    fn load(prefix: &str, ordertype: &'static str) -> Result<Self> {
        let mut tagger = VectorFst::<TropicalWeight>::read(format!("{prefix}_tagger.fst"))
            .with_context(|| format!("read {prefix}_tagger.fst"))?;
        let mut verbalizer = VectorFst::<TropicalWeight>::read(format!("{prefix}_verbalizer.fst"))
            .with_context(|| format!("read {prefix}_verbalizer.fst"))?;
        tr_sort(&mut tagger, ILabelCompare {});
        tr_sort(&mut verbalizer, ILabelCompare {});
        Ok(Self {
            tagger,
            verbalizer,
            ordertype,
        })
    }

    fn apply(fst: &VectorFst<TropicalWeight>, input: &str) -> Result<String> {
        let s = string_fst(input);
        let lattice: VectorFst<TropicalWeight> = compose::<
            TropicalWeight,
            VectorFst<TropicalWeight>,
            VectorFst<TropicalWeight>,
            VectorFst<TropicalWeight>,
            _,
            _,
        >(&s, fst)?;
        let best: VectorFst<TropicalWeight> = shortest_path_with_config(
            &lattice,
            ShortestPathConfig {
                nshortest: 1,
                unique: true,
                ..Default::default()
            },
        )?;
        let bytes = best_path_output(&best);
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn tag(&self, input: &str) -> Result<String> {
        if input.is_empty() {
            return Ok(String::new());
        }
        Self::apply(&self.tagger, input)
    }

    pub fn verbalize(&self, reordered: &str) -> Result<String> {
        if reordered.is_empty() {
            return Ok(String::new());
        }
        Self::apply(&self.verbalizer, reordered)
    }

    pub fn normalize(&self, input: &str) -> Result<String> {
        if input.is_empty() {
            return Ok(String::new());
        }
        let tagged = self.tag(input)?;
        if tagged.is_empty() {
            return Ok(String::new());
        }
        let reordered = reorder(&tagged, self.ordertype);
        self.verbalize(&reordered)
    }
}

// ---------------------------------------------------------------------------
// TokenParser (1:1 with frontend/talker_tn/token_parser.py)
// ---------------------------------------------------------------------------

const TN_ORDERS: &[(&str, &[&str])] = &[
    ("date", &["year", "month", "day"]),
    ("fraction", &["denominator", "numerator"]),
    ("measure", &["denominator", "numerator", "value"]),
    ("money", &["value", "currency"]),
    ("time", &["noon", "hour", "minute", "second"]),
];
const EN_TN_ORDERS: &[(&str, &[&str])] = &[
    ("date", &["preserve_order", "text", "day", "month", "year"]),
    (
        "money",
        &[
            "integer_part",
            "fractional_part",
            "quantity",
            "currency_maj",
        ],
    ),
];

fn order_for(ordertype: &str, name: &str) -> Option<&'static [&'static str]> {
    let table = match ordertype {
        "en_tn" => EN_TN_ORDERS,
        _ => TN_ORDERS,
    };
    table
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, order)| *order)
}

#[derive(Default)]
struct TagToken {
    name: String,
    order: Vec<String>,
    members: Vec<(String, String)>,
}

impl TagToken {
    fn string(&self, ordertype: &str) -> String {
        let mut order = self.order.clone();
        if let Some(want) = order_for(ordertype, &self.name) {
            let preserve = self
                .members
                .iter()
                .any(|(k, v)| k == "preserve_order" && v == "true");
            if !preserve {
                order = want.iter().map(|s| s.to_string()).collect();
            }
        }
        let mut out = format!("{} {{", self.name);
        for key in &order {
            if let Some((_, value)) = self.members.iter().find(|(k, _)| k == key) {
                out.push_str(&format!(" {}: \"{}\"", key, value));
            }
        }
        out.push_str(" }");
        out
    }
}

/// Parse the tagger output. Grammar (token_parser.py): `name { key: "value" }`.
fn parse_tags(input: &str) -> Vec<TagToken> {
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    loop {
        while i < chars.len() && chars[i] == ' ' {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        let mut name = String::new();
        while i < chars.len() && (chars[i].is_ascii_alphabetic() || chars[i] == '_') {
            name.push(chars[i]);
            i += 1;
        }
        if name.is_empty() {
            break;
        }
        while i < chars.len() && matches!(chars[i], ' ' | '{') {
            i += 1;
        }
        let mut token = TagToken {
            name,
            ..Default::default()
        };
        loop {
            while i < chars.len() && chars[i] == ' ' {
                i += 1;
            }
            if i >= chars.len() {
                break;
            }
            if chars[i] == '}' {
                i += 1;
                break;
            }
            let mut key = String::new();
            while i < chars.len() && (chars[i].is_ascii_alphabetic() || chars[i] == '_') {
                key.push(chars[i]);
                i += 1;
            }
            for sep in [':', ' ', '"'] {
                if i < chars.len() && chars[i] == sep {
                    i += 1;
                }
            }
            let mut value = String::new();
            while i < chars.len() && chars[i] != '"' {
                let ch = chars[i];
                value.push(ch);
                i += 1;
                if ch == '\\' && i < chars.len() {
                    value.push(chars[i]);
                    i += 1;
                }
            }
            if i < chars.len() {
                i += 1;
            }
            token.order.push(key.clone());
            token.members.push((key, value));
        }
        tokens.push(token);
    }
    tokens
}

pub fn reorder(tagged: &str, ordertype: &str) -> String {
    parse_tags(tagged)
        .iter()
        .map(|t| t.string(ordertype))
        .collect::<Vec<_>>()
        .join(" ")
}

/// `frontend/talker_tn/talker_pre_processor.py` (`TalkerPreProcessor.__call__`).
pub fn preprocess(text: &str) -> String {
    let norm = crate::text::nfc(text);
    let mut mapped = String::with_capacity(norm.len());
    for ch in norm.chars() {
        let u = ch as u32;
        if (0xFF01..=0xFF5E).contains(&u) {
            mapped.push(char::from_u32(u - 0xFEE0).unwrap());
        } else if ch == '\u{3000}' {
            mapped.push(' ');
        } else if ch == '\u{2212}' {
            mapped.push('-');
        } else {
            mapped.push(ch);
        }
    }
    let cleaned = crate::text::preprosess_text(&mapped);
    let chinese_space = Regex::new(
        r"(?<=[^A-Za-z0-9.\u00c0-\u024f]) +(?=[^A-Za-z0-9.\u00c0-\u024f])",
    )
    .expect("chinese_space regex");

    // Match Python `str.splitlines()` (splits on \n, \r\n, \r, \v, \f, \x1c-\x1e, \x85, \u2028, \u2029).
    let lines = py_splitlines(&cleaned);
    let mut out_lines = Vec::with_capacity(lines.len());
    for line in lines {
        let kit = crate::text::normalize_text_kit(line);
        let stripped = chinese_space.replace_all(&kit, "").into_owned();
        out_lines.push(stripped);
    }
    out_lines.join("\n")
}

fn py_splitlines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = text[i..].chars().next().unwrap();
        let len = ch.len_utf8();
        if ch == '\r' {
            lines.push(&text[start..i]);
            i += 1;
            if i < bytes.len() && bytes[i] == b'\n' {
                i += 1;
            }
            start = i;
        } else if matches!(
            ch,
            '\n' | '\u{000B}' | '\u{000C}' | '\u{001C}'..='\u{001E}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
        ) {
            lines.push(&text[start..i]);
            i += len;
            start = i;
        } else {
            i += len;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// `re_contains_chinese = r'[\u3400-\u9fff\U00020000-\U0003134f]'`.
fn contains_chinese(text: &str) -> bool {
    text.chars().any(|c| {
        ('\u{3400}'..='\u{9FFF}').contains(&c) || ('\u{20000}'..='\u{3134F}').contains(&c)
    })
}

fn contains_latin_word_char(text: &str) -> bool {
    text.chars()
        .any(|c| c.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(&c))
}

/// Where the shipped FSTs live: `tn_data/` next to the crate, overridable with
/// `MING_TN_DIR`.
pub fn default_dir() -> std::path::PathBuf {
    std::env::var("MING_TN_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| {
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tn_data")
        })
}

pub struct TalkerTn {
    zh: TnFst,
    en: TnFst,
    entities: entities::EntityNormalizer,
    protected_text: Regex,
    re_phone_label: Regex,
}

impl TalkerTn {
    pub fn load(dir: &std::path::Path) -> Result<Self> {
        let zh = TnFst::load(&dir.join("zh_tn").to_string_lossy(), "tn")?;
        let en = TnFst::load(&dir.join("en_tn").to_string_lossy(), "en_tn")?;
        let entities = entities::EntityNormalizer::load(&dir.join("talker_re.json"))?;
        let protected_text = Regex::new(
            r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|(?<![A-Za-z0-9_.])[+-]?\.\d+|(?<!\d)\d{1,3}(?:,\d{3})+(?:\.\d+)?(?!\d)|(?:[A-Za-z]\.){2,}|(?i:(?<![A-Za-z])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.)|(?i:(?:[a-z0-9-]+\.)+[a-z]{2,})",
        )
        .context("compile protected_text regex")?;
        let re_phone_label =
            Regex::new(r"(?i)phone|mobile|postal|ZIP|postcode|call|contact|tel|fax")
                .context("compile phone_label regex")?;
        Ok(Self {
            zh,
            en,
            entities,
            protected_text,
            re_phone_label,
        })
    }

    fn clauses<'a>(&self, text: &'a str) -> Result<Vec<&'a str>> {
        let mut protected = vec![false; text.len()];
        for pattern in [&self.entities.scanner, &self.protected_text] {
            for m in pattern.find_iter(text) {
                let m = m?;
                for slot in &mut protected[m.start()..m.end()] {
                    *slot = true;
                }
            }
        }
        let mut out = Vec::new();
        let mut start = 0usize;
        let bytes = text.as_bytes();
        for (idx, ch) in text.char_indices() {
            if protected[idx] {
                continue;
            }
            if !matches!(
                ch,
                '。' | '！' | '？' | '.' | '!' | '?' | ';' | '；' | ',' | '，' | ':' | '：' | '“' | '”' | '"' | '\n'
            ) {
                continue;
            }
            let end = idx + ch.len_utf8();
            if matches!(ch, '.' | ':')
                && idx > 0
                && end < bytes.len()
                && text[..idx].chars().last().is_some_and(|c| c.is_ascii_digit())
                && text[end..].chars().next().is_some_and(|c| c.is_ascii_digit())
            {
                continue;
            }
            out.push(&text[start..end]);
            start = end;
        }
        if start < text.len() {
            out.push(&text[start..]);
        }
        Ok(out)
    }

    /// Backwards-compatible wrapper with auto language detection.
    #[cfg(test)]
    pub fn normalize_fragment(&self, text: &str) -> Result<String> {
        self.normalize(text, None)
    }

    /// `frontend/talker_tn/talker_tn.py:TalkerTN.__call__(text, language=None)`.
    pub fn normalize(&self, text: &str, language: Option<&str>) -> Result<String> {
        let text = preprocess(text);
        if text.is_empty() {
            return Ok(text);
        }
        let mut fallback = match language {
            Some(lang) => lang == "zh",
            None => contains_chinese(&text),
        };
        let mut pieces: Vec<String> = Vec::new();
        for clause in self.clauses(&text)? {
            let lexical = crate::text::strip_paralinguistic_tags(clause);
            let chinese = if contains_chinese(&lexical) {
                true
            } else {
                // Replace entity spans with either English phone-type label or empty string.
                let mut ordinary = String::with_capacity(lexical.len());
                let mut offset = 0usize;
                for cap_res in self.entities.scanner.captures_iter(&lexical) {
                    let caps = cap_res?;
                    let m = caps.get(0).unwrap();
                    ordinary.push_str(&lexical[offset..m.start()]);
                    if caps.name("serial").is_some() {
                        if let Ok(Some(sc)) = self.entities.serial.captures(m.as_str()) {
                            let label = sc.get(1).unwrap().as_str();
                            if self.re_phone_label.is_match(label).unwrap_or(false) {
                                ordinary.push_str(label);
                            }
                        }
                    }
                    offset = m.end();
                }
                ordinary.push_str(&lexical[offset..]);
                if contains_latin_word_char(&ordinary) {
                    false
                } else {
                    fallback
                }
            };
            if lexical.chars().any(crate::text::py_isalnum) {
                fallback = chinese;
            }
            let err_slot: RefCell<Option<anyhow::Error>> = RefCell::new(None);
            let piece = crate::text::protect_paralinguistic_tags(clause, |part| {
                match self.entities.normalize(part, chinese, &self.zh, &self.en) {
                    Ok(v) => v,
                    Err(e) => {
                        err_slot.borrow_mut().get_or_insert(e);
                        part.to_string()
                    }
                }
            });
            if let Some(err) = err_slot.into_inner() {
                return Err(err);
            }
            pieces.push(piece);
        }
        Ok(crate::text::normalize_text_kit(&pieces.concat()))
    }
}
