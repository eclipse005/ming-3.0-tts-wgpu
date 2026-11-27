//! Port of `frontend/talker_tn/text_rules.py`: context-aware entity normaliser
//! around the shipped Chinese/English FSTs.
//!
//! Each entity is normalised once, as a whole. Ordinary spans go through the
//! FST; rendered entities never pass through another numeric rewrite.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use fancy_regex::Regex;

use super::number_en::{number_to_words_str, ordinal_digits, plural_noun};
use super::TnFst;

const DECIMAL: &str = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+";
const OPERATOR: &str = r"(?:>=|<=|[+*×÷=<>≠≤≥≈-])";
const LEFT: &str = r"(?<![A-Za-z0-9_.])";
const RIGHT: &str = r"(?![A-Za-z0-9_]|\.\d)";
const DATE: &str = r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}/\d{1,2}/\d{4})";
const TIME: &str = r"\d{1,2}:\d{2}(?::\d{2})?";

const KIND_NAMES: [&str; 25] = [
    "url",
    "formula",
    "datetime",
    "date",
    "year",
    "serial",
    "proper_noun",
    "time",
    "money_range",
    "money_before",
    "money_after",
    "measure",
    "ratio",
    "scientific",
    "power",
    "version",
    "math",
    "range",
    "programming",
    "ordinal",
    "unicode_number",
    "technical",
    "identifier",
    "name",
    "long_number",
];

fn alternatives<'a>(values: impl IntoIterator<Item = &'a str>) -> String {
    let mut items: Vec<&str> = values.into_iter().collect();
    items.sort_by(|a, b| b.chars().count().cmp(&a.chars().count()).then_with(|| a.cmp(b)));
    items
        .into_iter()
        .map(regex::escape)
        .collect::<Vec<_>>()
        .join("|")
}

fn build_units() -> HashMap<String, (String, String)> {
    let base: [(&str, (&str, &str)); 17] = [
        ("m", ("米", "meter")),
        ("g", ("克", "gram")),
        ("s", ("秒", "second")),
        ("W", ("瓦", "watt")),
        ("V", ("伏特", "volt")),
        ("A", ("安培", "ampere")),
        ("Hz", ("赫兹", "hertz")),
        ("Pa", ("帕斯卡", "pascal")),
        ("J", ("焦耳", "joule")),
        ("L", ("升", "liter")),
        ("l", ("升", "liter")),
        ("mol", ("摩尔", "mole")),
        ("Ω", ("欧姆", "ohm")),
        ("N", ("牛顿", "newton")),
        ("F", ("法拉", "farad")),
        ("B", ("字节", "byte")),
        ("b", ("比特", "bit")),
    ];
    let prefixes: [(&str, (&str, &str)); 14] = [
        ("", ("", "")),
        ("k", ("千", "kilo")),
        ("M", ("兆", "mega")),
        ("G", ("吉", "giga")),
        ("T", ("太", "tera")),
        ("d", ("分", "deci")),
        ("c", ("厘", "centi")),
        ("m", ("毫", "milli")),
        ("μ", ("微", "micro")),
        ("µ", ("微", "micro")),
        ("u", ("微", "micro")),
        ("n", ("纳", "nano")),
        ("p", ("皮", "pico")),
        ("f", ("飞", "femto")),
    ];
    let mut result: HashMap<String, (String, String)> = HashMap::new();
    for (suffix, (zh, en)) in base {
        for (prefix, (zh_prefix, en_prefix)) in prefixes {
            result.insert(
                format!("{prefix}{suffix}"),
                (format!("{zh_prefix}{zh}"), format!("{en_prefix}{en}")),
            );
        }
    }
    let extras: [(&str, (&str, &str)); 30] = [
        ("h", ("小时", "hour")),
        ("hr", ("小时", "hour")),
        ("min", ("分钟", "minute")),
        ("sec", ("秒", "second")),
        ("day", ("天", "day")),
        ("days", ("天", "day")),
        ("ft", ("英尺", "foot")),
        ("in", ("英寸", "inch")),
        ("lb", ("磅", "pound")),
        ("lbs", ("磅", "pound")),
        ("mi", ("英里", "mile")),
        ("oz", ("盎司", "ounce")),
        ("°C", ("摄氏度", "degree Celsius")),
        ("℃", ("摄氏度", "degree Celsius")),
        ("°F", ("华氏度", "degree Fahrenheit")),
        ("℉", ("华氏度", "degree Fahrenheit")),
        ("bit", ("比特", "bit")),
        ("byte", ("字节", "byte")),
        ("KB", ("千字节", "kilobyte")),
        ("KHz", ("千赫兹", "kilohertz")),
        ("kWh", ("千瓦时", "kilowatt hour")),
        ("Wh", ("瓦时", "watt hour")),
        ("mAh", ("毫安时", "milliampere hour")),
        ("Ah", ("安时", "ampere hour")),
        ("cal", ("卡路里", "calorie")),
        ("kcal", ("千卡", "kilocalorie")),
        ("mmHg", ("毫米汞柱", "millimeter of mercury")),
        ("bpm", ("次每分", "beat per minute")),
        ("rpm", ("转每分", "revolution per minute")),
        ("ha", ("公顷", "hectare")),
    ];
    for (k, (zh, en)) in extras {
        result.insert(k.to_string(), (zh.to_string(), en.to_string()));
    }
    for (k, (zh, en)) in [
        ("t", ("吨", "ton")),
        ("dB", ("分贝", "decibel")),
        ("rad", ("弧度", "radian")),
        ("㎡", ("平方米", "square meter")),
        ("㎥", ("立方米", "cubic meter")),
    ] {
        result.insert(k.to_string(), (zh.to_string(), en.to_string()));
    }
    for key in ["m", "dm", "cm", "mm", "km", "ft", "in", "mi"] {
        let (zh, en) = result[key].clone();
        for (power, zh_power, en_power, sup) in [
            ("2", "平方", "square", "²"),
            ("3", "立方", "cubic", "³"),
        ] {
            for notation in [power.to_string(), format!("^{power}"), sup.to_string()] {
                result.insert(
                    format!("{key}{notation}"),
                    (format!("{zh_power}{zh}"), format!("{en_power} {en}")),
                );
            }
        }
    }
    result
}

fn build_currency_en() -> HashMap<String, String> {
    [
        ("$", "dollar"),
        ("US$", "dollar"),
        ("USD", "dollar"),
        ("€", "euro"),
        ("EUR", "euro"),
        ("£", "pound"),
        ("￡", "pound"),
        ("GBP", "pound"),
        ("¥", "yuan"),
        ("￥", "yuan"),
        ("CNY", "yuan"),
        ("RMB", "yuan"),
        ("HK$", "Hong Kong dollar"),
        ("HKD", "Hong Kong dollar"),
        ("HK＄", "Hong Kong dollar"),
        ("A$", "Australian dollar"),
        ("AUD", "Australian dollar"),
        ("CAD$", "Canadian dollar"),
        ("CAD", "Canadian dollar"),
        ("JPY", "yen"),
        ("J￥", "yen"),
        ("JP￥", "yen"),
        ("JPY￥", "yen"),
        ("JP¥", "yen"),
        ("INR", "rupee"),
        ("₹", "rupee"),
        ("RUB", "ruble"),
        ("₽", "ruble"),
        ("CHF", "Swiss franc"),
        ("SGD", "Singapore dollar"),
        ("KRW", "won"),
        ("R$", "Brazilian real"),
        ("THB", "baht"),
        ("฿", "baht"),
        ("AED", "UAE dirham"),
        ("SAR", "Saudi riyal"),
        ("SEK", "Swedish krona"),
        ("ARS", "Argentine peso"),
        ("TRY", "Turkish lira"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect()
}

fn build_scales() -> HashMap<String, (String, String)> {
    [
        ("百", ("百", "hundred")),
        ("千", ("千", "thousand")),
        ("万", ("万", "ten thousand")),
        ("亿", ("亿", "hundred million")),
        ("兆", ("兆", "trillion")),
        ("thousand", ("千", "thousand")),
        ("million", ("百万", "million")),
        ("billion", ("十亿", "billion")),
        ("trillion", ("万亿", "trillion")),
    ]
    .into_iter()
    .map(|(k, (zh, en))| (k.to_string(), (zh.to_string(), en.to_string())))
    .collect()
}

fn has_cjk_3400_9fff(s: &str) -> bool {
    s.chars().any(|c| ('\u{3400}'..='\u{9FFF}').contains(&c))
}

fn unicode_number_value(c: char) -> Option<u64> {
    match c {
        'Ⅰ'..='Ⅻ' => Some((c as u32 - 'Ⅰ' as u32 + 1) as u64),
        'ⅰ'..='ⅻ' => Some((c as u32 - 'ⅰ' as u32 + 1) as u64),
        '①'..='⑳' => Some((c as u32 - '①' as u32 + 1) as u64),
        '㉑'..='㉟' => Some((c as u32 - '㉑' as u32 + 21) as u64),
        '㊱'..='㊿' => Some((c as u32 - '㊱' as u32 + 36) as u64),
        '⓪' => Some(0),
        '❶'..='❿' => Some((c as u32 - '❶' as u32 + 1) as u64),
        '⓫'..='⓴' => Some((c as u32 - '⓫' as u32 + 11) as u64),
        '⓵'..='⓾' => Some((c as u32 - '⓵' as u32 + 1) as u64),
        _ => None,
    }
}

fn valid_gregorian_date(year: i32, month: u32, day: u32) -> bool {
    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || day == 0 {
        return false;
    }
    let leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    day <= max_day
}

fn zh_digit(c: char) -> char {
    match c {
        '0' => '零',
        '1' => '一',
        '2' => '二',
        '3' => '三',
        '4' => '四',
        '5' => '五',
        '6' => '六',
        '7' => '七',
        '8' => '八',
        '9' => '九',
        other => other,
    }
}

fn zh_digit_yao(c: char) -> char {
    if c == '1' {
        '幺'
    } else {
        zh_digit(c)
    }
}

fn en_digit_word(c: char) -> &'static str {
    match c {
        '0' => "zero",
        '1' => "one",
        '2' => "two",
        '3' => "three",
        '4' => "four",
        '5' => "five",
        '6' => "six",
        '7' => "seven",
        '8' => "eight",
        '9' => "nine",
        _ => "",
    }
}

fn zh_integer_str(digits: &str) -> String {
    let trimmed = digits.trim_start_matches('0');
    if trimmed.is_empty() {
        return "零".to_string();
    }
    let scales = ["", "万", "亿", "兆", "京", "垓"];
    if trimmed.len() > scales.len() * 4 {
        return trimmed.chars().map(zh_digit).collect();
    }
    let bytes = trimmed.as_bytes();
    let mut groups: Vec<u32> = Vec::new();
    let mut end = bytes.len();
    while end > 0 {
        let start = end.saturating_sub(4);
        let mut g = 0u32;
        for &b in &bytes[start..end] {
            g = g * 10 + (b - b'0') as u32;
        }
        groups.push(g);
        end = start;
    }

    fn block(mut n: u32, leading: bool) -> String {
        let digs = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
        let mut res = String::new();
        let mut zero = false;
        for (power, unit) in [(1000u32, "千"), (100, "百"), (10, "十"), (1, "")] {
            let d = n / power;
            n %= power;
            if d != 0 {
                if zero {
                    res.push('零');
                }
                if !(power == 10 && d == 1 && res.is_empty() && leading) {
                    if d == 2 && power >= 100 {
                        res.push('两');
                    } else {
                        res.push(digs[d as usize]);
                    }
                }
                res.push_str(unit);
                zero = false;
            } else if !res.is_empty() && n != 0 {
                zero = true;
            }
        }
        res
    }

    let mut result = String::new();
    let mut zero = false;
    for i in (0..groups.len()).rev() {
        let g = groups[i];
        if g == 0 {
            zero = !result.is_empty();
            continue;
        }
        if !result.is_empty() && (zero || g < 1000) {
            result.push('零');
        }
        let is_leading = result.is_empty();
        result.push_str(&block(g, is_leading));
        result.push_str(scales[i]);
        zero = false;
    }
    result
}

fn is_magnitude_one(quantity: &str) -> bool {
    let clean = quantity.replace(',', "");
    let s = clean.trim();
    let s = s.strip_prefix(['+', '-']).unwrap_or(s);
    if s.is_empty() {
        return false;
    }
    let (int_p, frac_p) = match s.split_once('.') {
        Some((a, b)) => (a, Some(b)),
        None => (s, None),
    };
    if !int_p.chars().all(|c| c.is_ascii_digit()) {
        return false;
    }
    if let Some(f) = frac_p {
        if !f.chars().all(|c| c == '0') {
            return false;
        }
    }
    int_p.trim_start_matches('0') == "1"
}

pub struct EntityNormalizer {
    units: HashMap<String, (String, String)>,
    proper_nouns: HashMap<String, String>,
    currency_zh: HashMap<String, String>,
    currency_en: HashMap<String, String>,
    scales: HashMap<String, (String, String)>,
    pub scanner: Regex,
    pub serial: Regex,
    money_before: Regex,
    money_after: Regex,
    money_range: Regex,
    measure: Regex,
    datetime: Regex,
    re_number: Regex,
    re_quantity_pair: Regex,
    re_fraction: Regex,
    re_operand_start: Regex,
    re_op_operand: Regex,
    re_power_full: Regex,
    re_time_split: Regex,
    re_year_month: Regex,
    re_year_era: Regex,
    re_year_event: Regex,
    re_year_duration: Regex,
    re_year_anchor_before: Regex,
    re_year_anchor_after: Regex,
    re_year_dur_after1: Regex,
    re_year_dur_after2: Regex,
    re_version_ctx: Regex,
    re_long_num_ctx: Regex,
    re_long_num_intl: Regex,
    re_cn_mobile: Regex,
}

impl EntityNormalizer {
    pub fn load(talker_re_json: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(talker_re_json)
            .with_context(|| format!("read {}", talker_re_json.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", talker_re_json.display()))?;

        let read_map = |key: &str| -> Result<HashMap<String, String>> {
            let obj = val
                .get(key)
                .and_then(|v| v.as_object())
                .with_context(|| format!("missing map {key} in talker_re.json"))?;
            Ok(obj
                .iter()
                .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                .collect())
        };

        let units = build_units();
        let proper_nouns: HashMap<String, String> = read_map("proper_noun")?
            .into_iter()
            .filter(|(k, _)| has_cjk_3400_9fff(k))
            .collect();
        let mut currency_zh = read_map("money")?;
        currency_zh.insert("EUR".to_string(), "欧元".to_string());
        currency_zh.insert("HK$".to_string(), "港元".to_string());
        currency_zh.insert("US$".to_string(), "美元".to_string());
        let currency_en = build_currency_en();
        let scales = build_scales();

        let number = format!(r"[+-]?(?:\d+\s+\d+/\d+|\d+/\d+|(?:{DECIMAL})(?:[eE][+-]?\d+)?)");
        let base = format!(r"(?:{number}|[A-Za-z])");
        let operand = format!(r"(?:√\s*)?{base}(?:\^[+-]?\d+|[²³])?");
        let expression = format!(r"{operand}(?:\s*{OPERATOR}\s*{operand})*");
        let quantity = format!(r"{number}(?:\s*[-–—~～至到]\s*{number})?");

        let unit_pat = format!(r"(?:{})", alternatives(units.keys().map(String::as_str)));
        let currency_pat = format!(
            r"(?:{})",
            alternatives(currency_zh.keys().map(String::as_str))
        );
        let scale_pat = format!(r"(?:{})", alternatives(scales.keys().map(String::as_str)));

        let money_before_pat = format!(
            r"([+-]?{currency_pat})\s*({quantity})(?:\s*({scale_pat}))?(?![A-Za-z0-9_]|\.\d)"
        );
        let money_after_pat =
            format!(r"({quantity})\s*({scale_pat})?\s*({currency_pat})(?![A-Za-z])");
        let money_range_pat =
            format!(r"{money_before_pat}\s*[-–—~～至到]\s*{money_before_pat}");
        let measure_pat = format!(
            r"({quantity})\s*({unit_pat})(?:\s*/\s*({unit_pat})|(ps))?(?![A-Za-z0-9_²³^])"
        );

        let serial_before = read_map("serial_before")?;
        let mut labels: Vec<String> = serial_before
            .keys()
            .filter(|k| k.as_str() != "AM" && k.as_str() != "FM")
            .cloned()
            .collect();
        for extra in [
            "身份证号",
            "身份证号码",
            "手机号码",
            "电话号码",
            "号码",
            "邮编",
            "账号",
            "编号",
            "订单号",
            "序列号",
            "尾号",
        ] {
            labels.push(extra.to_string());
        }
        let label_pat = format!(
            r"(?:{}|(?i:phone(?: number)?|telephone(?: number)?|mobile(?: number)?|ZIP(?: code)?|postal(?: code)?|postcode|call|contact|tel|fax))",
            alternatives(labels.iter().map(String::as_str))
        );
        let serial_pat = format!(
            r"({label_pat}\s*(?:(?i:is)|是|为)?\s*[:：#]?\s*)(\+?[\d(][\d ()-]*\d){RIGHT}"
        );
        let datetime_pat = format!(r"({DATE})[T ]({TIME})(Z|[+-]\d{{2}}:\d{{2}})?");

        let proper_pat = format!(
            r"(?:{})(?!\d)",
            alternatives(proper_nouns.keys().map(String::as_str))
        );
        let patterns: Vec<(&str, String)> = vec![
            (
                "url",
                r"(?i:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+%=,;]*[A-Za-z0-9\-_~/#\[\]@$&'()*+%=]".to_string(),
            ),
            (
                "formula",
                format!(r"\$\$\s*{expression}\s*\$\$|\$\s*{expression}\s*\$"),
            ),
            ("datetime", format!(r"{LEFT}{datetime_pat}{RIGHT}")),
            ("date", format!(r"{LEFT}{DATE}{RIGHT}")),
            ("year", format!(r"{LEFT}(?:{DECIMAL})\s*年")),
            ("serial", format!(r"(?<![A-Za-z0-9_]){serial_pat}")),
            ("proper_noun", proper_pat),
            (
                "time",
                format!(r"{LEFT}{TIME}(?:\s*[-–—~～至到]\s*{TIME})?(?![\d:])"),
            ),
            ("money_range", format!(r"{LEFT}{money_range_pat}")),
            ("money_before", format!(r"{LEFT}{money_before_pat}")),
            ("money_after", format!(r"{LEFT}{money_after_pat}")),
            ("measure", format!(r"{LEFT}{measure_pat}")),
            ("ratio", format!(r"{LEFT}{quantity}\s*[%‰‱]")),
            (
                "scientific",
                format!(r"{LEFT}[+-]?(?:{DECIMAL})[eE][+-]?\d+{RIGHT}"),
            ),
            (
                "power",
                format!(r"{LEFT}(?:{number}|[A-Za-z])(?:\^[+-]?\d+|[²³]){RIGHT}"),
            ),
            (
                "version",
                format!(r"{LEFT}(?:[vV]\d+(?:\.\d+)+|\d+(?:\.\d+){{2,}}){RIGHT}"),
            ),
            (
                "math",
                format!(r"{LEFT}{operand}(?:\s*{OPERATOR}\s*{operand})+{RIGHT}"),
            ),
            (
                "range",
                format!(r"{LEFT}{number}\s*[-–—~～至到]\s*{number}{RIGHT}"),
            ),
            (
                "programming",
                r"(?<![A-Za-z0-9_])(?:[Cc]\+\+|[Cc]#)(?![A-Za-z0-9_])".to_string(),
            ),
            ("ordinal", format!(r"{LEFT}\d+(?:st|nd|rd|th){RIGHT}")),
            (
                "unicode_number",
                r"[Ⅰ-Ⅻⅰ-ⅻ①-⑳㉑-㉟㊱-㊿⓪❶-❿⓫-⓴⓵-⓾]".to_string(),
            ),
            (
                "technical",
                r"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+(?![A-Za-z0-9_])"
                    .to_string(),
            ),
            (
                "identifier",
                r"(?<![A-Za-z0-9_])[A-Za-z]+\d+[A-Za-z0-9]*(?![A-Za-z0-9_])".to_string(),
            ),
            ("name", r"[\u3400-\u9fff]+(?:[·-][\u3400-\u9fff]+)+".to_string()),
            (
                "long_number",
                format!(r"{LEFT}(?:\+\d{{1,3}}[ -]+)?[+-]?\d{{5,}}{RIGHT}"),
            ),
        ];

        let scanner_src = patterns
            .iter()
            .map(|(name, pat)| format!(r"(?P<{name}>{pat})"))
            .collect::<Vec<_>>()
            .join("|");

        let compile = |pat: &str, name: &str| -> Result<Regex> {
            Regex::new(pat).with_context(|| format!("compile {name} regex"))
        };

        let modifiers =
            r"(?:了|有|达|约|近|将近|超过|不足|整整|至少|不满|不到|长达|大约|大概|差不多|已经|的|这|那|最近)";
        let duration = r"经历|历经|持续|历时|耗时|花费|花了|用时|用了|等待|等了|工作了|生活了|居住了|活了|存活了|经过|度过|过了|走过|跨越|穿越|时隔|相隔|间隔|已有|已经有|有|拥有|距今|至今已有|长达|为期|过去|未来|近|最近|约|大约|超过|不足|不到|至少|整整";

        Ok(Self {
            units,
            proper_nouns,
            currency_zh,
            currency_en,
            scales,
            scanner: compile(&scanner_src, "scanner")?,
            serial: compile(&format!(r"^{serial_pat}$"), "serial")?,
            money_before: compile(&format!(r"^{money_before_pat}$"), "money_before")?,
            money_after: compile(&format!(r"^{money_after_pat}$"), "money_after")?,
            money_range: compile(&format!(r"^{money_range_pat}$"), "money_range")?,
            measure: compile(&format!(r"^{measure_pat}$"), "measure")?,
            datetime: compile(&format!(r"^{datetime_pat}$"), "datetime")?,
            re_number: compile(&format!(r"^{number}$"), "number")?,
            re_quantity_pair: compile(
                &format!(r"^({number})\s*[-–—~～至到]\s*({number})$"),
                "quantity_pair",
            )?,
            re_fraction: compile(r"^(?:\d+\s+)?\d+/\d+$", "fraction")?,
            re_operand_start: compile(&format!(r"^{operand}"), "operand_start")?,
            re_op_operand: compile(&format!(r"^\s*({OPERATOR})\s*({operand})"), "op_operand")?,
            re_power_full: compile(&format!(r"^({base})(?:\^([+-]?\d+)|([²³]))$"), "power_full")?,
            re_time_split: compile(r"\s*[-–—~～至到]\s*", "time_split")?,
            re_year_month: compile(r"^\d{1,2}\s*月", "year_month")?,
            re_year_era: compile(r"(?:公元前?|西元前?|西历|年份(?:是|为|为：|是：)?)\s*$", "year_era")?,
            re_year_event: compile(
                r"^(?:的)?(?:那[场次]|这[场次]|发生的|举行的|出版的|发行的|上映的)",
                "year_event",
            )?,
            re_year_duration: compile(
                &format!(r"(?:{duration})(?:{modifiers})*\s*$"),
                "year_duration",
            )?,
            re_year_anchor_before: compile(
                r"(?:在|于|从|自|到|至|截至|直到|回到|到了|生于|建于)\s*$",
                "year_anchor_before",
            )?,
            re_year_anchor_after: compile(
                r"^(?:以来|起|开始|之[前后]|初|底|末|度|发生|举行|出版|发行|上映|毕业|出生|成立)",
                "year_anchor_after",
            )?,
            re_year_dur_after1: compile(
                r"^(?:前|后|来|间|内|以上|以下|左右|之久|有余|整|半|多)",
                "year_dur_after1",
            )?,
            re_year_dur_after2: compile(
                r"^(?:的)?(?:历史(?!事件|背景|记录|记载|资料|文献|人物)|岁月|时光|光阴|时间|工龄|经验|寿命|树龄|时长)",
                "year_dur_after2",
            )?,
            re_version_ctx: compile(r"(?i)(?:version|版本)\s*(?:is|为|是)?\s*$", "version_ctx")?,
            re_long_num_ctx: compile(
                r"(?i)(?:phone(?: number)?|telephone(?: number)?|mobile(?: number)?|ZIP(?: code)?|postal(?: code)?|postcode|电话|手机(?:号)?|号码|邮编|账号|编号|订单号|序列号)\s*(?:is|为|是)?\s*[:：#]?\s*$",
                "long_num_ctx",
            )?,
            re_long_num_intl: compile(r"^\+\d{1,3}[ -]+\d{5,}$", "long_num_intl")?,
            re_cn_mobile: compile(r"^1[3-9]\d{9}$", "cn_mobile")?,
        })
    }

    pub fn number(&self, text: &str, chinese: bool, en_fst: &TnFst) -> Result<String> {
        let clean = text.replace(',', "");
        let mut s = clean.trim();
        let mut sign = "";
        if let Some(rest) = s.strip_prefix('-') {
            sign = if chinese { "负" } else { "negative " };
            s = rest;
        } else if let Some(rest) = s.strip_prefix('+') {
            s = rest;
        }
        if self.re_fraction.is_match(s).unwrap_or(false) {
            if !chinese {
                return Ok(format!("{sign}{}", en_fst.normalize(s)?));
            }
            let (whole, fraction) = match s.rsplit_once(' ') {
                Some((w, f)) => (w.trim(), f),
                None => ("", s),
            };
            let (num, den) = fraction.split_once('/').unwrap();
            let whole_part = if whole.is_empty() {
                String::new()
            } else {
                format!("{}又", zh_integer_str(whole))
            };
            return Ok(format!(
                "{sign}{whole_part}{}分之{}",
                zh_integer_str(den),
                zh_integer_str(num)
            ));
        }
        if let Some(pos) = s.find(['e', 'E']) {
            let mantissa = &s[..pos];
            let exponent = &s[pos + 1..];
            let m_str = self.number(mantissa, chinese, en_fst)?;
            let e_str = self.number(exponent, chinese, en_fst)?;
            return if chinese {
                Ok(format!("{sign}{m_str}乘以十的{e_str}次方"))
            } else {
                Ok(format!("{sign}{m_str} times ten to the power of {e_str}"))
            };
        }
        if !chinese {
            return Ok(format!("{sign}{}", number_to_words_str(s)));
        }
        let (int_p, frac_p) = match s.split_once('.') {
            Some((a, b)) => (a, Some(b)),
            None => (s, None),
        };
        let int_word = zh_integer_str(if int_p.is_empty() { "0" } else { int_p });
        if let Some(frac) = frac_p {
            let frac_word: String = frac.chars().map(zh_digit).collect();
            Ok(format!("{sign}{int_word}点{frac_word}"))
        } else {
            Ok(format!("{sign}{int_word}"))
        }
    }

    fn quantity(&self, text: &str, chinese: bool, en_fst: &TnFst) -> Result<String> {
        if let Ok(Some(caps)) = self.re_quantity_pair.captures(text) {
            let a = caps.get(1).unwrap().as_str();
            let b = caps.get(2).unwrap().as_str();
            let sep = if chinese { "至" } else { " to " };
            return Ok(format!(
                "{}{sep}{}",
                self.number(a, chinese, en_fst)?,
                self.number(b, chinese, en_fst)?
            ));
        }
        self.number(text, chinese, en_fst)
    }

    fn plural(word: &str, quantity: &str) -> String {
        if word.ends_with("hertz") || matches!(word, "yen" | "won" | "baht") {
            return word.to_string();
        }
        if is_magnitude_one(quantity) {
            return word.to_string();
        }
        if let Some(rest) = word.strip_prefix("degree ") {
            return format!("degrees {rest}");
        }
        if let Some(head) = word.strip_suffix(" per minute") {
            return format!("{} per minute", Self::plural(head, quantity));
        }
        if word == "millimeter of mercury" {
            return "millimeters of mercury".to_string();
        }
        plural_noun(word)
    }

    fn money_value(
        &self,
        symbol: &str,
        value: &str,
        scale: Option<&str>,
        chinese: bool,
        original: &str,
        en_fst: &TnFst,
    ) -> Result<String> {
        let (sym, val_owned): (&str, String) =
            if symbol.starts_with('-') || symbol.starts_with('+') {
                if value.starts_with('-') || value.starts_with('+') {
                    return Ok(original.to_string());
                }
                let sign_ch = symbol.chars().next().unwrap();
                (&symbol[sign_ch.len_utf8()..], format!("{sign_ch}{value}"))
            } else {
                (symbol, value.to_string())
            };
        let unit = if chinese {
            self.currency_zh
                .get(sym)
                .cloned()
                .unwrap_or_else(|| sym.to_string())
        } else {
            let base = self.currency_en.get(sym).map(String::as_str).unwrap_or(sym);
            Self::plural(base, if scale.is_some() { "2" } else { &val_owned })
        };
        let mag = scale.and_then(|s| self.scales.get(s)).map(|(z, e)| {
            if chinese {
                z.as_str()
            } else {
                e.as_str()
            }
        });
        let q = self.quantity(&val_owned, chinese, en_fst)?;
        let mut out = q;
        if let Some(m) = mag {
            if !chinese {
                out.push(' ');
            }
            out.push_str(m);
        }
        if !chinese {
            out.push(' ');
        }
        out.push_str(&unit);
        Ok(out)
    }

    fn money(&self, kind: &str, matched: &str, chinese: bool, en_fst: &TnFst) -> Result<String> {
        let parser = if kind == "money_before" {
            &self.money_before
        } else {
            &self.money_after
        };
        let caps = parser.captures(matched)?.context("money fullmatch")?;
        let (symbol, value, scale) = if kind == "money_before" {
            (
                caps.get(1).unwrap().as_str(),
                caps.get(2).unwrap().as_str(),
                caps.get(3).map(|m| m.as_str()),
            )
        } else {
            (
                caps.get(3).unwrap().as_str(),
                caps.get(1).unwrap().as_str(),
                caps.get(2).map(|m| m.as_str()),
            )
        };
        self.money_value(symbol, value, scale, chinese, matched, en_fst)
    }

    fn measure(&self, matched: &str, chinese: bool, en_fst: &TnFst) -> Result<String> {
        let caps = self.measure.captures(matched)?.context("measure fullmatch")?;
        let value = caps.get(1).unwrap().as_str();
        let unit = caps.get(2).unwrap().as_str();
        let mut denom = caps.get(3).map(|m| m.as_str());
        if caps.get(4).is_some() {
            denom = Some("s");
        }
        let (zh, en) = &self.units[unit];
        if chinese {
            let prefix = match denom {
                Some(d) => format!("每{}", self.units[d].0),
                None => String::new(),
            };
            Ok(format!(
                "{prefix}{}{zh}",
                self.quantity(value, true, en_fst)?
            ))
        } else {
            let suffix = match denom {
                Some(d) => format!(" per {}", self.units[d].1),
                None => String::new(),
            };
            Ok(format!(
                "{} {}{suffix}",
                self.quantity(value, false, en_fst)?,
                Self::plural(en, value)
            ))
        }
    }

    fn year(
        &self,
        matched: &str,
        start: usize,
        end: usize,
        text: &str,
        chinese: bool,
        en_fst: &TnFst,
    ) -> Result<String> {
        if !chinese {
            return en_fst.normalize(matched);
        }
        let value = matched.strip_suffix('年').unwrap_or(matched).trim();
        let before_full = &text[..start];
        let before = before_full
            .rsplit(['。', '！', '？', '.', '!', '?', ';', '；', ',', '，', ':', '：', '\n'])
            .next()
            .unwrap_or("")
            .trim_end();
        let after = text[end..].trim_start();
        let digitwise = || -> String {
            let mut s: String = value.chars().map(zh_digit).collect();
            s.push('年');
            s
        };
        if value.contains(',') || value.contains('.') {
            return Ok(format!("{}年", self.number(value, true, en_fst)?));
        }
        if self.re_year_month.is_match(after).unwrap_or(false)
            || self.re_year_era.is_match(before).unwrap_or(false)
            || self.re_year_event.is_match(after).unwrap_or(false)
            || after.starts_with('代')
        {
            return Ok(digitwise());
        }
        if self.re_year_duration.is_match(before).unwrap_or(false) {
            return Ok(format!("{}年", self.number(value, true, en_fst)?));
        }
        if self.re_year_anchor_before.is_match(before).unwrap_or(false)
            || self.re_year_anchor_after.is_match(after).unwrap_or(false)
        {
            return Ok(digitwise());
        }
        if self.re_year_dur_after1.is_match(after).unwrap_or(false)
            || self.re_year_dur_after2.is_match(after).unwrap_or(false)
        {
            return Ok(format!("{}年", self.number(value, true, en_fst)?));
        }
        if value.len() == 4 {
            Ok(digitwise())
        } else {
            Ok(format!("{}年", self.number(value, true, en_fst)?))
        }
    }

    fn date(&self, text: &str, chinese: bool, en_fst: &TnFst) -> Result<String> {
        let parts: Vec<&str> = text.split(['-', '/', '.']).collect();
        if parts.len() != 3 {
            return Ok(text.to_string());
        }
        let (year, mut month, mut day) = if parts[0].len() == 4 {
            let Ok(y) = parts[0].parse::<i32>() else {
                return Ok(text.to_string());
            };
            let Ok(m) = parts[1].parse::<u32>() else {
                return Ok(text.to_string());
            };
            let Ok(d) = parts[2].parse::<u32>() else {
                return Ok(text.to_string());
            };
            (y, m, d)
        } else {
            let Ok(m) = parts[0].parse::<u32>() else {
                return Ok(text.to_string());
            };
            let Ok(d) = parts[1].parse::<u32>() else {
                return Ok(text.to_string());
            };
            let Ok(y) = parts[2].parse::<i32>() else {
                return Ok(text.to_string());
            };
            (y, m, d)
        };
        if parts[0].len() != 4 && month > 12 {
            std::mem::swap(&mut month, &mut day);
        }
        if !valid_gregorian_date(year, month, day) {
            return Ok(text.to_string());
        }
        if chinese {
            let y_str: String = year.to_string().chars().map(zh_digit).collect();
            let m_str = self.number(&month.to_string(), true, en_fst)?;
            let d_str = self.number(&day.to_string(), true, en_fst)?;
            return Ok(format!("{y_str}年{m_str}月{d_str}日"));
        }
        let months = [
            "January",
            "February",
            "March",
            "April",
            "May",
            "June",
            "July",
            "August",
            "September",
            "October",
            "November",
            "December",
        ];
        let month_name = months[(month - 1) as usize];
        let ord = en_fst.normalize(&ordinal_digits(day))?;
        let y_word = self.number(&year.to_string(), false, en_fst)?;
        Ok(format!("{month_name} {ord}, {y_word}"))
    }

    fn serial(
        &self,
        text: &str,
        chinese: bool,
        zh_fst: &TnFst,
        en_fst: &TnFst,
    ) -> Result<String> {
        let caps = self.serial.captures(text)?.context("serial fullmatch")?;
        let label = caps.get(1).unwrap().as_str();
        let digits = caps.get(2).unwrap().as_str();
        let use_yao =
            label.contains("身份证") || label.contains("电话") || label.contains("手机");
        let values: Vec<String> = digits
            .chars()
            .filter(|c| c.is_ascii_digit() || *c == '+')
            .map(|c| {
                if c.is_ascii_digit() {
                    if chinese {
                        (if use_yao { zh_digit_yao(c) } else { zh_digit(c) }).to_string()
                    } else {
                        en_digit_word(c).to_string()
                    }
                } else if chinese {
                    "加".to_string()
                } else {
                    "plus".to_string()
                }
            })
            .collect();
        let fst = if chinese { zh_fst } else { en_fst };
        let label_norm = fst.normalize(label)?;
        let sep = if chinese { "" } else { " " };
        Ok(format!("{}{sep}{}", label_norm.trim_end(), values.join(sep)))
    }

    fn datetime(
        &self,
        text: &str,
        chinese: bool,
        zh_fst: &TnFst,
        en_fst: &TnFst,
    ) -> Result<String> {
        let caps = self
            .datetime
            .captures(text)?
            .context("datetime fullmatch")?;
        let day = caps.get(1).unwrap().as_str();
        let clock = caps.get(2).unwrap().as_str();
        let zone = caps.get(3).map(|m| m.as_str());
        let fst = if chinese { zh_fst } else { en_fst };
        let mut value = format!(
            "{}{}{}",
            self.date(day, chinese, en_fst)?,
            if chinese { "" } else { " at " },
            fst.normalize(clock)?
        );
        if let Some(z) = zone {
            value.push_str(if chinese { "协调世界时" } else { " UTC" });
            if z != "Z" {
                let sign = z.as_bytes()[0] as char;
                let (hour, minute) = z[1..].split_once(':').unwrap();
                value.push_str(if chinese {
                    if sign == '+' { "加" } else { "减" }
                } else if sign == '+' {
                    " plus "
                } else {
                    " minus "
                });
                value.push_str(&self.number(hour, chinese, en_fst)?);
                if chinese {
                    value.push_str("小时");
                } else {
                    value.push(' ');
                    value.push_str(&Self::plural("hour", hour));
                }
                if minute.parse::<u32>().unwrap_or(0) != 0 {
                    if !chinese {
                        value.push(' ');
                    }
                    value.push_str(&self.number(minute, chinese, en_fst)?);
                    if chinese {
                        value.push_str("分钟");
                    } else {
                        value.push(' ');
                        value.push_str(&Self::plural("minute", minute));
                    }
                }
            }
        }
        Ok(value)
    }

    fn version(&self, text: &str, chinese: bool, context: &str, en_fst: &TnFst) -> Result<String> {
        let (prefix, rest) = if text.starts_with('v') || text.starts_with('V') {
            (&text[..1], &text[1..])
        } else {
            ("", text)
        };
        let parts: Vec<&str> = rest.split('.').collect();
        if prefix.is_empty()
            && parts.len() == 4
            && parts
                .iter()
                .all(|n| n.parse::<u32>().is_ok_and(|v| v <= 255))
            && !self.re_version_ctx.is_match(context).unwrap_or(false)
        {
            if chinese {
                return Ok(parts
                    .iter()
                    .map(|n| n.chars().map(zh_digit_yao).collect::<String>())
                    .collect::<Vec<_>>()
                    .join("点"));
            }
            let rendered: Result<Vec<String>> =
                parts.iter().map(|n| self.number(n, false, en_fst)).collect();
            return Ok(rendered?.join(" dot "));
        }
        let rendered: Result<Vec<String>> = parts
            .iter()
            .map(|n| self.number(n, chinese, en_fst))
            .collect();
        let space = if !prefix.is_empty() && !chinese {
            " "
        } else {
            ""
        };
        let sep = if chinese { "点" } else { " point " };
        Ok(format!("{prefix}{space}{}", rendered?.join(sep)))
    }

    fn operand(&self, text: &str, chinese: bool, en_fst: &TnFst) -> Result<String> {
        if let Some(rest) = text.strip_prefix('√') {
            return Ok(format!(
                "{}{}",
                if chinese { "根号" } else { "square root of " },
                self.operand(rest.trim(), chinese, en_fst)?
            ));
        }
        if let Ok(Some(caps)) = self.re_power_full.captures(text) {
            let base = caps.get(1).unwrap().as_str();
            let exp_owned = if let Some(m) = caps.get(2) {
                m.as_str().to_string()
            } else {
                match caps.get(3).unwrap().as_str() {
                    "²" => "2".to_string(),
                    "³" => "3".to_string(),
                    other => other.to_string(),
                }
            };
            return Ok(format!(
                "{}{}{}{}",
                self.operand(base, chinese, en_fst)?,
                if chinese { "的" } else { " to the power of " },
                self.number(&exp_owned, chinese, en_fst)?,
                if chinese { "次方" } else { "" }
            ));
        }
        if self.re_number.is_match(text).unwrap_or(false) {
            self.number(text, chinese, en_fst)
        } else {
            Ok(text.to_string())
        }
    }

    fn math(&self, text: &str, chinese: bool, formula: bool, en_fst: &TnFst) -> Result<String> {
        let op_word = |op: &str| -> &'static str {
            if chinese {
                match op {
                    "+" => "加",
                    "-" => "减",
                    "*" | "×" => "乘",
                    "÷" => "除以",
                    "=" => "等于",
                    ">" => "大于",
                    "<" => "小于",
                    ">=" | "≥" => "大于等于",
                    "<=" | "≤" => "小于等于",
                    "≠" => "不等于",
                    "≈" => "约等于",
                    _ => "",
                }
            } else {
                match op {
                    "+" => "plus",
                    "-" => "minus",
                    "*" | "×" => "times",
                    "÷" => "divided by",
                    "=" => "equals",
                    ">" => "greater than",
                    "<" => "less than",
                    ">=" | "≥" => "greater than or equal to",
                    "<=" | "≤" => "less than or equal to",
                    "≠" => "not equal to",
                    "≈" => "approximately equals",
                    _ => "",
                }
            }
        };
        let Some(first) = self.re_operand_start.find(text)? else {
            return Ok(text.to_string());
        };
        let mut tokens: Vec<&str> = vec![first.as_str()];
        let mut offset = first.end();
        while offset < text.len() {
            let Some(caps) = self.re_op_operand.captures(&text[offset..])? else {
                break;
            };
            tokens.push(caps.get(1).unwrap().as_str());
            tokens.push(caps.get(2).unwrap().as_str());
            offset += caps.get(0).unwrap().end();
        }
        if !formula
            && tokens.len() == 3
            && tokens[1] == "-"
            && self.re_number.is_match(tokens[0]).unwrap_or(false)
            && self.re_number.is_match(tokens[2]).unwrap_or(false)
        {
            return self.quantity(text, chinese, en_fst);
        }
        if !formula && tokens.len() == 3 && tokens[1] == "-" {
            return Ok(text.to_string());
        }
        let mut spoken: Vec<String> = Vec::with_capacity(tokens.len());
        for (i, tok) in tokens.iter().enumerate() {
            if i % 2 == 0 {
                spoken.push(self.operand(tok, chinese, en_fst)?);
            } else {
                spoken.push(op_word(tok).to_string());
            }
        }
        Ok(spoken.join(if chinese { "" } else { " " }))
    }

    pub fn normalize(
        &self,
        text: &str,
        chinese: bool,
        zh_fst: &TnFst,
        en_fst: &TnFst,
    ) -> Result<String> {
        let fst = if chinese { zh_fst } else { en_fst };
        let ordinary = |part: &str| -> Result<String> {
            if crate::text::py_strip(part).is_empty() {
                return Ok(part.to_string());
            }
            let mut work = part.to_string();
            let symbols: [(&str, &str); 5] = if chinese {
                [
                    ("±", "正负"),
                    ("√", "根号"),
                    ("π", "派"),
                    ("≠", "不等于"),
                    ("≈", "约等于"),
                ]
            } else {
                [
                    ("±", " plus or minus "),
                    ("√", " square root of "),
                    ("π", " pi "),
                    ("≠", " not equal to "),
                    ("≈", " approximately equals "),
                ]
            };
            for (sym, spoken) in symbols {
                if work.contains(sym) {
                    work = work.replace(sym, spoken);
                }
            }
            let value = fst.normalize(&work)?;
            let lead = if work.chars().next().is_some_and(crate::text::py_isspace) {
                " "
            } else {
                ""
            };
            let trail = if work.chars().last().is_some_and(crate::text::py_isspace) {
                " "
            } else {
                ""
            };
            Ok(format!("{lead}{}{trail}", crate::text::py_strip(&value)))
        };

        let mut pieces: Vec<String> = Vec::new();
        let mut offset = 0usize;
        for cap_res in self.scanner.captures_iter(text) {
            let caps = cap_res?;
            let m = caps.get(0).unwrap();
            pieces.push(ordinary(&text[offset..m.start()])?);

            let kind = KIND_NAMES
                .iter()
                .copied()
                .find(|name| caps.name(name).is_some())
                .unwrap_or("");
            let raw = m.as_str();
            let rendered = match kind {
                "formula" => {
                    let inner = raw.trim_matches('$').trim();
                    self.math(inner, chinese, true, en_fst)?
                }
                "money_range" => {
                    let rc = self
                        .money_range
                        .captures(raw)?
                        .context("money_range fullmatch")?;
                    let a = rc.get(1).unwrap().as_str();
                    let b = rc.get(2).unwrap().as_str();
                    let c = rc.get(3).map(|x| x.as_str());
                    let d = rc.get(4).unwrap().as_str();
                    let e = rc.get(5).unwrap().as_str();
                    let f = rc.get(6).map(|x| x.as_str());
                    let left = self.money_value(a, b, c, chinese, raw, en_fst)?;
                    let right = self.money_value(d, e, f, chinese, raw, en_fst)?;
                    format!("{left}{}{right}", if chinese { "至" } else { " to " })
                }
                "money_before" | "money_after" => self.money(kind, raw, chinese, en_fst)?,
                "measure" => self.measure(raw, chinese, en_fst)?,
                "ratio" => {
                    let sym = raw.chars().last().unwrap();
                    let qty = raw[..raw.len() - sym.len_utf8()].trim();
                    if chinese {
                        let pre = match sym {
                            '%' => "百分之",
                            '‰' => "千分之",
                            '‱' => "万分之",
                            _ => "",
                        };
                        format!("{pre}{}", self.quantity(qty, true, en_fst)?)
                    } else {
                        let suf = match sym {
                            '%' => "percent",
                            '‰' => "per thousand",
                            '‱' => "per ten thousand",
                            _ => "",
                        };
                        format!("{} {suf}", self.quantity(qty, false, en_fst)?)
                    }
                }
                "date" => self.date(raw, chinese, en_fst)?,
                "year" => self.year(raw, m.start(), m.end(), text, chinese, en_fst)?,
                "datetime" => self.datetime(raw, chinese, zh_fst, en_fst)?,
                "serial" => self.serial(raw, chinese, zh_fst, en_fst)?,
                "proper_noun" => {
                    if chinese {
                        self.proper_nouns
                            .get(raw)
                            .cloned()
                            .unwrap_or_else(|| raw.to_string())
                    } else {
                        fst.normalize(raw)?
                    }
                }
                "time" => {
                    let sep = if chinese { "至" } else { " to " };
                    let mut parts: Vec<String> = Vec::new();
                    let mut last = 0usize;
                    for sm in self.re_time_split.find_iter(raw) {
                        let sm = sm?;
                        parts.push(fst.normalize(&raw[last..sm.start()])?);
                        last = sm.end();
                    }
                    parts.push(fst.normalize(&raw[last..])?);
                    parts.join(sep)
                }
                "scientific" | "range" => self.quantity(raw, chinese, en_fst)?,
                "math" => self.math(raw, chinese, false, en_fst)?,
                "power" => self.operand(raw, chinese, en_fst)?,
                "version" => {
                    let ctx = prev_chars_slice(text, m.start(), 20);
                    self.version(raw, chinese, ctx, en_fst)?
                }
                "programming" => match raw.to_ascii_uppercase().as_str() {
                    "C++" => {
                        if chinese { "C加加" } else { "C plus plus" }.to_string()
                    }
                    "C#" => {
                        if chinese { "C井号" } else { "C sharp" }.to_string()
                    }
                    _ => raw.to_string(),
                },
                "ordinal" => en_fst.normalize(raw)?,
                "unicode_number" => {
                    if let Some(v) = raw.chars().next().and_then(unicode_number_value) {
                        self.number(&v.to_string(), chinese, en_fst)?
                    } else {
                        raw.to_string()
                    }
                }
                "long_number" => {
                    let ctx = prev_chars_slice(text, m.start(), 50);
                    if self.re_long_num_ctx.is_match(ctx).unwrap_or(false)
                        || self.re_long_num_intl.is_match(raw).unwrap_or(false)
                    {
                        if chinese {
                            let use_yao = ctx.contains("电话") || ctx.contains("手机");
                            raw.chars()
                                .map(|c| {
                                    if c.is_ascii_digit() {
                                        if use_yao { zh_digit_yao(c) } else { zh_digit(c) }
                                    } else if c == '+' {
                                        '加'
                                    } else {
                                        c
                                    }
                                })
                                .collect()
                        } else {
                            raw.chars()
                                .map(|c| {
                                    if c.is_ascii_digit() {
                                        en_digit_word(c)
                                    } else if c == '+' {
                                        "plus"
                                    } else {
                                        ""
                                    }
                                })
                                .collect::<Vec<_>>()
                                .join(" ")
                        }
                    } else if chinese && self.re_cn_mobile.is_match(raw).unwrap_or(false) {
                        fst.normalize(raw)?
                    } else {
                        self.number(raw, chinese, en_fst)?
                    }
                }
                // url, technical, identifier, name keep original characters verbatim
                _ => raw.to_string(),
            };
            pieces.push(rendered);
            offset = m.end();
        }
        pieces.push(ordinary(&text[offset..])?);
        Ok(pieces.concat())
    }
}

fn prev_chars_slice(text: &str, byte_end: usize, max_chars: usize) -> &str {
    let prefix = &text[..byte_end];
    let start = prefix
        .char_indices()
        .rev()
        .nth(max_chars.saturating_sub(1))
        .map(|(i, _)| i)
        .unwrap_or(0);
    &prefix[start..]
}
