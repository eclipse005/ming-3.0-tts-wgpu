//! English number wording, ordinal suffixes, and unit/currency pluralisation
//! matching `inflect 7.x` as called by `frontend/talker_tn/text_rules.py`.

const ONES: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
const SCALES: [&str; 13] = [
    "",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
    "octillion",
    "nonillion",
    "decillion",
    "undecillion",
];

fn three_digits(mut n: u128, andword: bool) -> String {
    if n == 0 {
        return String::new();
    }
    if n < 20 {
        return ONES[n as usize].to_string();
    }
    if n < 100 {
        let t = TENS[(n / 10) as usize];
        let r = n % 10;
        return if r == 0 {
            t.to_string()
        } else {
            format!("{t}-{}", ONES[r as usize])
        };
    }
    let h = ONES[(n / 100) as usize];
    n %= 100;
    let mut out = format!("{h} hundred");
    if n > 0 {
        out.push_str(if andword { " and " } else { " " });
        out.push_str(&three_digits(n, andword));
    }
    out
}

/// `inflect.engine().number_to_words(n, andword="")` for a non-negative integer.
pub fn number_to_words(n: u128, andword: bool) -> Option<String> {
    if n == 0 {
        return Some("zero".to_string());
    }
    let mut rest = n;
    let mut groups: Vec<u128> = Vec::new();
    while rest > 0 {
        groups.push(rest % 1000);
        rest /= 1000;
    }
    if groups.len() > SCALES.len() {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    for i in (0..groups.len()).rev() {
        let g = groups[i];
        if g == 0 {
            continue;
        }
        let mut word = three_digits(g, andword);
        if i > 0 {
            word.push(' ');
            word.push_str(SCALES[i]);
        }
        parts.push(word);
    }
    if parts.len() <= 1 {
        return Some(parts.pop().unwrap_or_default());
    }
    let tail = groups[0];
    let mut out = parts[..parts.len() - 1].join(", ");
    if tail > 0 && tail < 100 {
        out.push_str(if andword { " and " } else { " " });
    } else {
        out.push_str(", ");
    }
    out.push_str(parts.last().unwrap());
    Some(out)
}

/// `inflect.engine().number_to_words(text, andword="").replace("-", " ")` with
/// the upstream `NumOutOfRangeError` digit-by-digit fallback.
pub fn number_to_words_str(text: &str) -> String {
    let digit_fallback = |s: &str| -> String {
        s.chars()
            .filter_map(|c| {
                if c == '.' {
                    Some("point")
                } else if let Some(d) = c.to_digit(10) {
                    Some(ONES[d as usize])
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(" ")
    };

    let (int_part, frac_part) = match text.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (text, None),
    };

    let mut out = if int_part.is_empty() {
        String::new()
    } else {
        let Ok(n) = int_part.parse::<u128>() else {
            return digit_fallback(text);
        };
        let Some(words) = number_to_words(n, false) else {
            return digit_fallback(text);
        };
        words.replace('-', " ")
    };

    if let Some(frac) = frac_part {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str("point");
        for ch in frac.chars() {
            if let Some(d) = ch.to_digit(10) {
                out.push(' ');
                out.push_str(ONES[d as usize]);
            }
        }
    }
    out
}

/// `inflect.engine().ordinal(day)` for an integer (`1 -> "1st"`, `27 -> "27th"`).
pub fn ordinal_digits(n: u32) -> String {
    let mod100 = n % 100;
    let suffix = if (11..=13).contains(&mod100) {
        "th"
    } else {
        match n % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        }
    };
    format!("{n}{suffix}")
}

/// `inflect.engine().plural_noun(word)` for the fixed unit & currency tables in
/// `EntityNormalizer`.
pub fn plural_noun(word: &str) -> String {
    match word {
        "foot" => "feet".to_string(),
        "square foot" => "square feet".to_string(),
        "cubic foot" => "cubic feet".to_string(),
        "inch" => "inches".to_string(),
        "square inch" => "square inches".to_string(),
        "cubic inch" => "cubic inches".to_string(),
        "Argentine peso" => "Argentine pesoes".to_string(),
        other => format!("{other}s"),
    }
}
