//! OpenAI-compatible (llama-swap) subtitle translation & movie reading-speed shortening.
//!
//! - Groups consecutive cues that belong to the same sentence before translating so that
//!   timestamp cuts mid-sentence are not translated as separate sentences.
//! - Preserves multi-speaker dialogue cues (`- ...\n- ...`) across grouping, translation,
//!   shortening, and line wrapping.
//! - Never breaks inside numeric groups (`1 000`, `1,000`, `10000`) when splitting or wrapping.
//! - Chat/instruct models (qwen3.5, gemma-4, ...): translates in contextual batches and
//!   condenses to movie reading speed in the same pass, with a safety-net shortening pass on the
//!   same loaded model for any cue that is still too long.
//! - Dedicated MT specialists (hy-mt2, plamo-3-translate): translates synchronously in Stage 1
//!   using each model's native format, then shortens only over-budget cues in Stage 2 using a
//!   chat model (swapping models on llama-swap at most once).

use reqwest::blocking::Client;
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

const BATCH_SIZE: usize = 10;
const CONTEXT_CUES: usize = 2;
const MAX_SENTENCE_GAP_SECS: f64 = 0.8;
const MAX_GROUP_CUES: usize = 5;

#[derive(Clone, Debug)]
pub struct LlmConfig {
    pub url: String,
    pub model: Option<String>,
    pub shorten_model: Option<String>,
    pub api_key: Option<String>,
    pub no_shorten: bool,
    pub target_cps: Option<f64>,
    pub max_lines: usize,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            url: default_llm_url(),
            model: None,
            shorten_model: None,
            api_key: None,
            no_shorten: false,
            target_cps: None,
            max_lines: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    HyMt,
    PlamoTranslate,
    Chat,
}

#[derive(Clone, Debug)]
struct SentenceGroup {
    start: f64,
    end: f64,
    source: String,
    /// Original (start, end, char_len) of each cue in this group.
    cues: Vec<(f64, f64, usize)>,
    /// Populated when the cue represents 2+ dashed speaker turns that must stay on separate lines.
    dialogue_turns: Option<Vec<String>>,
    /// Optional normalized speaker label prefix (e.g. `"[S1]"`), stripped before LLM calls.
    speaker_label: Option<String>,
}

pub fn default_llm_url() -> String {
    if let Ok(u) = std::env::var("LLM_URL") {
        let trimmed = u.trim();
        if !trimmed.is_empty() {
            return normalize_base_url(trimmed);
        }
    }
    let port = std::env::var("LLM_PORT")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| "9931".to_string());
    format!("http://127.0.0.1:{port}/v1")
}

pub fn normalize_base_url(url: &str) -> String {
    let mut u = url.trim().trim_end_matches('/').to_string();
    if let Some(stripped) = u.strip_suffix("/chat/completions") {
        u = stripped.trim_end_matches('/').to_string();
    }
    let after_scheme = u.split_once("://").map(|(_, rest)| rest).unwrap_or(&u);
    if !after_scheme.contains('/') {
        u.push_str("/v1");
    }
    u
}

pub fn resolve_api_key(explicit: Option<&str>) -> Option<String> {
    if let Some(k) = explicit.map(str::trim).filter(|k| !k.is_empty()) {
        return Some(k.to_string());
    }
    if let Ok(k) = std::env::var("OPENAI_API_KEY") {
        if !k.trim().is_empty() {
            return Some(k.trim().to_string());
        }
    }
    if std::env::var("LLM_NO_KEY")
        .ok()
        .is_some_and(|v| !v.is_empty())
    {
        return None;
    }
    let llm_home = std::env::var("LLM_HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .or_else(|| std::env::var("HOME").ok().map(|h| format!("{h}/llm")));
    if let Some(dir) = llm_home {
        let no_key = Path::new(&dir).join("no-key");
        let key_file = Path::new(&dir).join("api-key");
        if !no_key.exists() && key_file.is_file() {
            if let Ok(k) = std::fs::read_to_string(key_file) {
                let k = k.trim();
                if !k.is_empty() {
                    return Some(k.to_string());
                }
            }
        }
    }
    None
}

pub fn parse_lang(s: &str) -> (&'static str, String) {
    match s.trim().to_lowercase().as_str() {
        "ja" | "jp" | "jpn" | "japanese" => ("ja", "Japanese".into()),
        "en" | "eng" | "english" => ("en", "English".into()),
        "zh" | "cn" | "zho" | "chi" | "chinese" | "zh-cn" | "zh-hans" => {
            ("zh", "Simplified Chinese".into())
        }
        "zh-tw" | "zh-hant" => ("zh-TW", "Traditional Chinese".into()),
        "ko" | "kr" | "kor" | "korean" => ("ko", "Korean".into()),
        "fr" | "fra" | "fre" | "french" => ("fr", "French".into()),
        "es" | "spa" | "spanish" => ("es", "Spanish".into()),
        "de" | "deu" | "ger" | "german" => ("de", "German".into()),
        "pt" | "por" | "portuguese" => ("pt", "Portuguese".into()),
        "it" | "ita" | "italian" => ("it", "Italian".into()),
        "ru" | "rus" | "russian" => ("ru", "Russian".into()),
        "th" | "tha" | "thai" => ("th", "Thai".into()),
        "vi" | "vie" | "vietnamese" => ("vi", "Vietnamese".into()),
        "km" | "khm" | "khmer" => ("km", "Khmer".into()),
        "hi" | "hin" | "hindi" => ("hi", "Hindi".into()),
        "ar" | "ara" | "arabic" => ("ar", "Arabic".into()),
        "id" | "ind" | "indonesian" => ("id", "Indonesian".into()),
        "nl" | "nld" | "dut" | "dutch" => ("nl", "Dutch".into()),
        "pl" | "pol" | "polish" => ("pl", "Polish".into()),
        "tr" | "tur" | "turkish" => ("tr", "Turkish".into()),
        "uk" | "ukr" | "ukrainian" => ("uk", "Ukrainian".into()),
        other => {
            let static_code = Box::leak(other.to_string().into_boxed_str());
            let mut chars = other.chars();
            let cap = match chars.next() {
                Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
                None => other.to_string(),
            };
            (static_code, cap)
        }
    }
}

pub fn is_cjk_code(code: &str) -> bool {
    matches!(
        code.trim().to_ascii_lowercase().as_str(),
        "ja" | "zh" | "zh-tw" | "ko"
    )
}

pub fn classify_model(model_id: &str) -> ModelKind {
    let low = model_id
        .split(':')
        .next()
        .unwrap_or(model_id)
        .to_lowercase();
    if low.contains("hy-mt") || low.contains("hunyuan-mt") {
        ModelKind::HyMt
    } else if low.contains("plamo")
        && (low.contains("translate")
            || low.contains("plamo3")
            || low.contains("plamo-3")
            || low.contains("plamo2")
            || low.contains("plamo-2"))
    {
        ModelKind::PlamoTranslate
    } else {
        ModelKind::Chat
    }
}

fn is_non_chat_model(id: &str) -> bool {
    let low = id.to_lowercase();
    low.contains("embedding") || low.contains("reranker") || low.contains("glm-ocr")
}

fn is_qwen_thinking_model(model_id: &str) -> bool {
    let low = model_id
        .split(':')
        .next()
        .unwrap_or(model_id)
        .to_lowercase();
    low.contains("qwen3.5")
        || low.contains("qwen3_5")
        || low.contains("qwen3.6")
        || low.contains("qwen3_6")
        || low.contains("qwen4")
}

fn alias_prefix(base_lower: &str) -> String {
    match base_lower {
        "plamo3-0.8b" => "plamo-3-translate-0.8b".into(),
        "plamo3-2b" => "plamo-3-translate-2b".into(),
        "plamo3-8b" => "plamo-3-translate-8b".into(),
        "plamo3-31b" => "plamo-3-translate-31b".into(),
        _ if base_lower.starts_with("gemma4-") => base_lower.replacen("gemma4-", "gemma-4-", 1),
        _ => base_lower.to_string(),
    }
}

pub fn resolve_model_name(requested: &str, available: &[String]) -> String {
    if available.iter().any(|m| m == requested) {
        return requested.to_string();
    }
    if let Some(m) = available.iter().find(|m| m.eq_ignore_ascii_case(requested)) {
        return m.clone();
    }
    let (base, suffix) = match requested.split_once(':') {
        Some((b, s)) => (b, Some(s)),
        None => (requested, None),
    };
    let low = base.to_lowercase();
    let mapped = alias_prefix(&low);
    let mut candidates = vec![low.as_str()];
    if mapped != low {
        candidates.insert(0, mapped.as_str());
    }
    for cand in candidates {
        if let Some(m) = available.iter().find(|m| m.eq_ignore_ascii_case(cand)) {
            return match suffix {
                Some(s) => format!("{m}:{s}"),
                None => m.clone(),
            };
        }
        if let Some(m) = available
            .iter()
            .find(|m| m.to_lowercase().starts_with(cand))
        {
            return match suffix {
                Some(s) => format!("{m}:{s}"),
                None => m.clone(),
            };
        }
    }
    requested.to_string()
}

pub fn auto_pick_translation_model(
    tgt_code: &str,
    src_code: Option<&str>,
    available: &[String],
) -> Result<String, String> {
    let usable: Vec<&String> = available.iter().filter(|m| !is_non_chat_model(m)).collect();
    if usable.is_empty() {
        return Err("LLM server reported no usable models on /v1/models; pass --llm-model".into());
    }
    let mut prefs: Vec<&str> = Vec::new();
    if tgt_code == "ja" || src_code == Some("ja") {
        prefs.extend(["plamo-3-translate-8b", "plamo-3-translate-2b"]);
    }
    prefs.extend([
        "hy-mt2-7b",
        "hy-mt2-1.8b",
        "qwen3.5-4b",
        "gemma-4-e2b",
        "qwen3.5-2b",
        "huihui-qwen3.5-9b",
        "gemma-4-26b",
        "qwen3.6-35b",
    ]);
    for p in prefs {
        if let Some(m) = usable.iter().find(|m| m.to_lowercase().starts_with(p)) {
            return Ok((*m).clone());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if let Ok(def) = std::fs::read_to_string(format!("{home}/llm/default-model")) {
            let def = def.trim();
            if !def.is_empty() {
                if let Some(m) = usable.iter().find(|m| m.eq_ignore_ascii_case(def)) {
                    return Ok((*m).clone());
                }
            }
        }
    }
    Ok(usable[0].clone())
}

pub fn auto_pick_shorten_model(available: &[String]) -> Option<String> {
    let chat: Vec<&String> = available
        .iter()
        .filter(|m| !is_non_chat_model(m) && classify_model(m) == ModelKind::Chat)
        .collect();
    if chat.is_empty() {
        return None;
    }
    let prefs = [
        "qwen3.5-4b",
        "gemma-4-e2b",
        "qwen3.5-2b",
        "huihui-qwen3.5-9b",
        "gemma-4-26b",
        "qwen3.6-35b",
    ];
    for p in prefs {
        if let Some(m) = chat.iter().find(|m| m.to_lowercase().starts_with(p)) {
            return Some((*m).clone());
        }
    }
    Some(chat[0].clone())
}

fn parse_srt_timestamp(s: &str) -> Option<f64> {
    let s = s.trim().replace(',', ".");
    let mut parts = s.split(':');
    let h: f64 = parts.next()?.trim().parse().ok()?;
    let m: f64 = parts.next()?.trim().parse().ok()?;
    let sec: f64 = parts.next()?.trim().parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(h * 3600.0 + m * 60.0 + sec)
}

pub fn parse_srt(content: &str) -> Result<Vec<(f64, f64, String)>, String> {
    let normalized = content
        .trim_start_matches('\u{feff}')
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    let mut cues = Vec::new();
    for block in normalized.split("\n\n") {
        let lines: Vec<&str> = block
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty())
            .collect();
        if lines.is_empty() {
            continue;
        }
        let Some(ts_idx) = lines.iter().position(|l| l.contains("-->")) else {
            continue;
        };
        let Some((s_str, e_rest)) = lines[ts_idx].split_once("-->") else {
            continue;
        };
        let e_str = e_rest.split_whitespace().next().unwrap_or("");
        let (Some(start), Some(end)) = (parse_srt_timestamp(s_str), parse_srt_timestamp(e_str))
        else {
            continue;
        };
        let text = lines[ts_idx + 1..].join("\n").trim().to_string();
        if !text.is_empty() {
            cues.push((start, end, text));
        }
    }
    if cues.is_empty() {
        return Err("no valid subtitle cues found in SRT input".into());
    }
    Ok(cues)
}

pub fn visible_chars(s: &str) -> usize {
    s.chars().filter(|c| *c != '\n' && *c != '\r').count()
}

pub fn cue_char_limit(
    start: f64,
    end: f64,
    max_chars: usize,
    is_cjk: bool,
    target_cps: Option<f64>,
    max_lines: usize,
) -> usize {
    let hard_cap = (max_chars * max_lines.max(1)).max(1);
    let dur = (end - start).max(1.0);
    let cps = target_cps
        .filter(|&c| c.is_finite() && c > 0.0)
        .unwrap_or(if is_cjk { 6.0 } else { 15.0 });
    let floor = if is_cjk {
        10.min(hard_cap)
    } else {
        18.min(hard_cap)
    };
    ((dur * cps).ceil() as usize).max(floor).min(hard_cap)
}

fn group_char_limit(
    g: &SentenceGroup,
    max_chars: usize,
    is_cjk: bool,
    target_cps: Option<f64>,
    max_lines: usize,
) -> usize {
    cue_char_limit(g.start, g.end, max_chars, is_cjk, target_cps, max_lines).max(1)
}

/// Detects a leading normalized speaker tag like `"[S1] "` (must start with `[S<digits>]` followed
/// by whitespace or end-of-string). Returns `(Some("[S1]"), body)` or `(None, original)`.
pub fn split_speaker_label(text: &str) -> (Option<&str>, &str) {
    let trimmed = text.trim_start();
    let Some(after_open) = trimmed.strip_prefix("[S") else {
        return (None, text);
    };
    let Some(close_idx) = after_open.find(']') else {
        return (None, text);
    };
    let digits = &after_open[..close_idx];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return (None, text);
    }
    let tag_end = 2 + close_idx + 1;
    let rest = &trimmed[tag_end..];
    if rest.is_empty() {
        return (Some(&trimmed[..tag_end]), "");
    }
    if rest.chars().next().is_some_and(char::is_whitespace) {
        return (Some(&trimmed[..tag_end]), rest.trim_start());
    }
    (None, text)
}

fn attach_speaker_label(label: Option<&str>, text: &str) -> String {
    let trimmed = text.trim();
    if let Some(tag) = label {
        if !trimmed.is_empty() {
            let (_, body) = split_speaker_label(trimmed);
            let clean_body = body.trim();
            if clean_body.is_empty() {
                return tag.to_string();
            }
            return format!("{tag} {clean_body}");
        }
    }
    trimmed.to_string()
}

/// Returns true for a line beginning with a subtitle dialogue dash (`- `, `— `, `– `, `－`).
fn strip_dialogue_dash(line: &str) -> Option<&str> {
    let t = line.trim_start();
    if let Some(rest) = t.strip_prefix('－') {
        return Some(rest.trim());
    }
    for prefix in ["- ", "— ", "– "] {
        if let Some(rest) = t.strip_prefix(prefix) {
            return Some(rest.trim());
        }
    }
    None
}

/// Returns `Some(turns)` when a cue contains 2+ speaker lines marked with dialogue dashes.
fn split_dialogue_cue(text: &str) -> Option<Vec<String>> {
    let lines: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if lines.len() < 2 {
        return None;
    }
    let stripped: Vec<String> = lines
        .iter()
        .filter_map(|l| strip_dialogue_dash(l).map(|r| r.to_string()))
        .collect();
    if stripped.len() == lines.len() && stripped.iter().all(|s| !s.is_empty()) {
        Some(stripped)
    } else {
        None
    }
}

fn format_dialogue_turns(turns: &[String]) -> String {
    turns
        .iter()
        .map(|t| {
            let clean = strip_dialogue_dash(t).unwrap_or(t.trim());
            format!("- {clean}")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Prevents splitting inside numbers such as `1000`, `1 000`, `1\u{202F}000`, `1,000`, or `3.14`.
fn is_inside_number(chars: &[char], i: usize) -> bool {
    if i == 0 || i >= chars.len() {
        return false;
    }
    let prev = chars[i - 1];
    let next = chars[i];
    if prev.is_ascii_digit() && next.is_ascii_digit() {
        return true;
    }
    if prev.is_ascii_digit()
        && (next.is_whitespace() || matches!(next, ',' | '.'))
        && i + 1 < chars.len()
        && chars[i + 1].is_ascii_digit()
    {
        return true;
    }
    if (prev.is_whitespace() || matches!(prev, ',' | '.'))
        && next.is_ascii_digit()
        && i >= 2
        && chars[i - 2].is_ascii_digit()
    {
        return true;
    }
    false
}

/// Returns true for characters that should not start a new line or subtitle cue
/// in any script (closing punctuation, closing brackets/quotes, combining marks,
/// prolonged/iteration marks, and Japanese small kana).
fn is_no_line_start(c: char) -> bool {
    let cp = c as u32;

    // 1. Combining marks, vowel signs, diacritics, and variation selectors
    let is_combining_or_mark = matches!(
        cp,
        0x0300..=0x036F
        | 0x0483..=0x0489
        | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5 | 0x05C7
        | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4 | 0x06E7..=0x06E8 | 0x06EA..=0x06ED
        | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957 | 0x0962..=0x0963
        | 0x0981..=0x0983 | 0x09BC | 0x09BE..=0x09CD | 0x09D7 | 0x09E2..=0x09E3
        | 0x0E31 | 0x0E34..=0x0E3A | 0x0E47..=0x0E4E
        | 0x0EB1 | 0x0EB4..=0x0EBC | 0x0EC8..=0x0ECD
        | 0x17B4..=0x17D3
        | 0x1AB0..=0x1AFF
        | 0x1DC0..=0x1DFF
        | 0x20D0..=0x20FF
        | 0xFE00..=0xFE0F
        | 0xFE20..=0xFE2F
        | 0x3099..=0x309A
    );
    if is_combining_or_mark {
        return true;
    }

    // 2. Universal sentence/clause punctuation, closing brackets/quotes, and script-specific marks
    matches!(
        c,
        '.' | ','
            | '!'
            | '?'
            | ':'
            | ';'
            | ')'
            | ']'
            | '}'
            | '%'
            | '…'
            | '·'
            | '—'
            | '–'
            | '»'
            | '›'
            | '”'
            | '’'
            | '′'
            | '″'
            | '‰'
            | '‽'
            | '。'
            | '、'
            | '，'
            | '．'
            | '！'
            | '？'
            | '：'
            | '；'
            | 'ー'
            | '〜'
            | '～'
            | '」'
            | '』'
            | '）'
            | '】'
            | '〉'
            | '》'
            | '〕'
            | '〗'
            | '〙'
            | '〛'
            | '｝'
            | '］'
            | '々'
            | 'ゝ'
            | 'ゞ'
            | 'ヽ'
            | 'ヾ'
            | '،'
            | '؛'
            | '؟'
            | '۔'
            | '٪'
            | '।'
            | '॥'
            | '॰'
            | 'ๆ'
            | 'ฯ'
            | '៖'
            | '។'
            | '៕'
            | '။'
            | '၊'
            | '։'
            | '՜'
            | '՞'
            | '፣'
            | '፤'
            | '።'
            | '་'
            | '།'
            | '༎'
            | 'っ'
            | 'ゃ'
            | 'ゅ'
            | 'ょ'
            | 'ぁ'
            | 'ぃ'
            | 'ぅ'
            | 'ぇ'
            | 'ぉ'
            | 'ッ'
            | 'ャ'
            | 'ュ'
            | 'ョ'
            | 'ァ'
            | 'ィ'
            | 'ゥ'
            | 'ェ'
            | 'ォ'
            | 'ゎ'
            | 'ヮ'
            | 'ヵ'
            | 'ヶ'
    )
}

/// Returns true if a line or cue can naturally break right after this punctuation character.
fn is_break_after_punct(c: char) -> bool {
    matches!(
        c,
        ' ' | '\u{3000}'
            | '\t'
            | ','
            | ';'
            | ':'
            | '.'
            | '!'
            | '?'
            | '…'
            | '—'
            | '–'
            | '、'
            | '。'
            | '，'
            | '．'
            | '！'
            | '？'
            | '：'
            | '；'
            | '،'
            | '؛'
            | '؟'
            | '۔'
            | '।'
            | '॥'
            | '።'
            | '፣'
            | '፤'
            | '។'
            | '៕'
            | '៖'
            | '။'
            | '၊'
            | '։'
            | '՜'
            | '՞'
            | '་'
            | '།'
            | '༎'
    )
}

fn has_japanese_kana(s: &str) -> bool {
    s.chars().any(|c| matches!(c as u32, 0x3040..=0x30FF))
}

fn is_ja_particle(c: char) -> bool {
    matches!(c, 'は' | 'が' | 'を' | 'に' | 'で' | 'と' | 'も' | 'の')
}

/// Returns true if the string ends with terminal sentence punctuation in any script,
/// ignoring trailing closing quotes or brackets.
fn ends_sentence(s: &str) -> bool {
    let trimmed = s.trim_end().trim_end_matches(|c| {
        matches!(
            c,
            '"' | '\''
                | '”'
                | '’'
                | '»'
                | '›'
                | '」'
                | '』'
                | ')'
                | '）'
                | ']'
                | '】'
                | '}'
                | '》'
                | '〉'
        )
    });
    trimmed.ends_with([
        '.', '?', '!', '…', '。', '？', '！', '؟', '۔', '।', '॥', '።', '៕', '။', '։', '՜', '՞',
        '།', '༎',
    ])
}

fn group_into_sentences(
    cues: &[(f64, f64, String)],
    max_gap: f64,
    max_group_cues: usize,
) -> Vec<SentenceGroup> {
    let mut groups: Vec<SentenceGroup> = Vec::new();
    for &(s, e, ref text) in cues {
        let dialogue_turns = split_dialogue_cue(text);
        if dialogue_turns.is_some() {
            let flat = flatten_source(text);
            let char_len = flat.chars().count();
            groups.push(SentenceGroup {
                start: s,
                end: e,
                source: flat,
                cues: vec![(s, e, char_len)],
                dialogue_turns,
                speaker_label: None,
            });
            continue;
        }

        let (label, body) = split_speaker_label(text);
        let flat = flatten_source(body);
        let char_len = flat.chars().count();

        let should_merge = groups.last().is_some_and(|g| {
            g.dialogue_turns.is_none()
                && g.speaker_label.as_deref() == label
                && g.cues.len() < max_group_cues
                && (s - g.end) <= max_gap
                && !ends_sentence(&g.source)
        });

        if should_merge {
            let g = groups.last_mut().unwrap();
            let sep = if crate::no_space_script(&g.source) || crate::no_space_script(&flat) {
                ""
            } else {
                " "
            };
            g.source.push_str(sep);
            g.source.push_str(&flat);
            g.end = e;
            g.cues.push((s, e, char_len));
        } else {
            groups.push(SentenceGroup {
                start: s,
                end: e,
                source: flat,
                cues: vec![(s, e, char_len)],
                dialogue_turns: None,
                speaker_label: label.map(str::to_string),
            });
        }
    }
    groups
}

/// Find the best split index (in `chars`) near `target`, staying within `[lo, hi]`.
fn best_split_index(chars: &[char], target: usize, lo: usize, hi: usize, spaceless: bool) -> usize {
    if lo >= hi {
        return lo.clamp(1, chars.len().saturating_sub(1));
    }
    let has_ja = chars.iter().any(|&c| matches!(c as u32, 0x3040..=0x30FF));
    let mut best: Option<(i64, usize)> = None;
    for i in lo..=hi {
        let prev = chars[i - 1];
        let next = chars[i];
        if is_no_line_start(next) || is_inside_number(chars, i) {
            continue;
        }
        let dist = (i as i64 - target as i64).abs();
        let score = if next.is_whitespace() || prev.is_whitespace() {
            dist
        } else if is_break_after_punct(prev) {
            dist + 1
        } else if has_ja && is_ja_particle(prev) {
            dist + 4
        } else if spaceless {
            dist + 12
        } else {
            continue;
        };
        if best.is_none_or(|(bs, _)| score < bs) {
            best = Some((score, i));
        }
    }
    best.map(|(_, i)| i).unwrap_or_else(|| target.clamp(lo, hi))
}

/// Split a translated sentence group back onto its original cue timestamps proportionally.
fn split_translated_group(
    translated: &str,
    group: &SentenceGroup,
    max_chars: usize,
) -> Vec<(f64, f64, String)> {
    // Keep multi-speaker dialogue cues intact on separate lines.
    if group.dialogue_turns.is_some() {
        return vec![(group.start, group.end, translated.trim().to_string())];
    }

    let label_ref = group.speaker_label.as_deref();
    let label_len = label_ref.map_or(0, |l| l.chars().count() + 1);
    let flat = flatten_source(translated);
    let k = group.cues.len();
    if k <= 1 || flat.is_empty() {
        return vec![(
            group.start,
            group.end,
            attach_speaker_label(label_ref, &flat),
        )];
    }

    let chars: Vec<char> = flat.chars().collect();
    let total_chars = chars.len();
    if total_chars < k * 4 {
        return vec![(
            group.start,
            group.end,
            attach_speaker_label(label_ref, &flat),
        )];
    }

    if total_chars + label_len <= max_chars && (group.end - group.start) <= 4.0 {
        return vec![(
            group.start,
            group.end,
            attach_speaker_label(label_ref, &flat),
        )];
    }

    let spaceless = crate::no_space_script(&flat);
    let total_src_chars: usize = group.cues.iter().map(|(_, _, len)| *len).sum();
    let total_dur: f64 = group.cues.iter().map(|(s, e, _)| (e - s).max(0.1)).sum();
    let min_frag = if spaceless { 4 } else { 8 };

    // Avoid splitting a 2-cue group into a tiny orphan fragment (e.g. "ん。", "すか？")
    // when one source cue is a tiny tail and the whole translation fits comfortably on 2 lines.
    if k == 2 && total_chars + label_len <= max_chars * 2 && (group.end - group.start) <= 4.5 {
        let min_src = group.cues.iter().map(|(_, _, len)| *len).min().unwrap_or(0);
        let min_dur = group
            .cues
            .iter()
            .map(|(s, e, _)| (e - s).max(0.0))
            .fold(f64::INFINITY, f64::min);
        if (total_src_chars > 0 && min_src * 6 < total_src_chars)
            || min_dur < 0.85
            || total_chars < k * min_frag
        {
            return vec![(
                group.start,
                group.end,
                attach_speaker_label(label_ref, &flat),
            )];
        }
    }

    let min_piece = if total_chars >= k * min_frag {
        min_frag
    } else {
        1
    };

    let mut result = Vec::with_capacity(k);
    let mut start_idx = 0usize;
    let mut cum_weight = 0.0f64;

    for (i, &(cue_start, cue_end, cue_src_len)) in group.cues.iter().enumerate().take(k) {
        let is_last = i + 1 == k;

        let end_idx = if is_last {
            total_chars
        } else {
            let weight = if total_src_chars > 0 {
                cue_src_len as f64 / total_src_chars as f64
            } else {
                (cue_end - cue_start).max(0.1) / total_dur
            };
            cum_weight += weight;
            let ideal = ((total_chars as f64) * cum_weight).round() as usize;
            let remaining_cues = k - 1 - i;
            let reserve = remaining_cues * min_piece;
            let lo = (start_idx + min_piece).min(total_chars.saturating_sub(reserve));
            let hi = total_chars.saturating_sub(reserve).max(lo);
            let target = ideal.clamp(lo, hi);
            best_split_index(&chars, target, lo, hi, spaceless)
        };

        let slice: String = chars[start_idx..end_idx].iter().collect();
        let trimmed = slice.trim();
        if !trimmed.is_empty() {
            result.push((cue_start, cue_end, attach_speaker_label(label_ref, trimmed)));
        }
        start_idx = end_idx;
    }

    if result.is_empty() {
        vec![(
            group.start,
            group.end,
            attach_speaker_label(label_ref, &flat),
        )]
    } else {
        result
    }
}

pub fn wrap_cue_text(text: &str, max_chars: usize, max_lines: usize) -> String {
    // A dialogue cue (`- line one` / `- line two`) always keeps one speaker per line, even with
    // `--max-lines 1`: dashes run together on one line are much harder to scan.
    if let Some(turns) = split_dialogue_cue(text) {
        return format_dialogue_turns(&turns);
    }
    let max_lines = max_lines.max(1);
    if max_lines == 1 {
        let parts: Vec<&str> = text
            .lines()
            .flat_map(|l| l.split(" / "))
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if parts.is_empty() {
            return String::new();
        }
        let mut joined = String::new();
        for part in parts {
            if !joined.is_empty() {
                let needs_space = part.starts_with("- ")
                    || (!crate::no_space_script(&joined) && !crate::no_space_script(part));
                if needs_space {
                    joined.push(' ');
                }
            }
            joined.push_str(part);
        }
        return joined;
    }

    let max_chars = max_chars.max(4);
    let existing: Vec<&str> = text
        .lines()
        .flat_map(|l| l.split(" / "))
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if existing.is_empty() {
        return String::new();
    }
    if existing.len() <= max_lines && existing.iter().all(|l| l.chars().count() <= max_chars) {
        return existing.join("\n");
    }
    let sep = if existing.iter().any(|l| crate::no_space_script(l)) {
        ""
    } else {
        " "
    };
    let flat = existing.join(sep);
    let chars: Vec<char> = flat.chars().collect();
    let total = chars.len();
    if total <= max_chars {
        return flat;
    }
    let label_end = split_speaker_label(&flat)
        .0
        .map_or(0, |t| t.chars().count() + 1)
        .min(total);
    let mid = total / 2;
    let spaceless = crate::no_space_script(&flat);
    let floor_split = if label_end < total {
        label_end.max(1)
    } else {
        1
    };
    let min_split = total.saturating_sub(max_chars).max(floor_split);
    let max_split = max_chars.min(total - 1);
    let has_ja = has_japanese_kana(&flat);

    let best_in_range = |lo: usize, hi: usize| -> Option<usize> {
        if lo > hi {
            return None;
        }
        let mut best: Option<(i64, usize)> = None;
        for i in lo..=hi {
            let prev = chars[i - 1];
            let next = chars[i];
            if is_no_line_start(next) || is_inside_number(&chars, i) {
                continue;
            }
            let dist = (i as i64 - mid as i64).abs();
            let score = if next.is_whitespace() || prev.is_whitespace() {
                dist
            } else if is_break_after_punct(prev) {
                dist + 1
            } else if has_ja && is_ja_particle(prev) {
                dist + 4
            } else if spaceless {
                dist + 12
            } else {
                continue;
            };

            if best.is_none_or(|(bs, _)| score < bs) {
                best = Some((score, i));
            }
        }
        best.map(|(_, i)| i)
    };

    let split = best_in_range(min_split, max_split)
        .or_else(|| best_in_range(floor_split, total - 1))
        .unwrap_or(mid.max(floor_split).min(total - 1));

    let left: String = chars[..split].iter().collect();
    let right: String = chars[split..].iter().collect();
    let left = left.trim();
    let right = right.trim();
    if left.is_empty() {
        right.to_string()
    } else if right.is_empty() {
        left.to_string()
    } else {
        format!("{left}\n{right}")
    }
}

pub fn clean_output(raw: &str, preserve_quotes: bool) -> String {
    let mut s = raw.to_string();
    for (open, close) in [("<think>", "</think>"), ("<thought>", "</thought>")] {
        while let Some(start) = s.find(open) {
            if let Some(rel_end) = s[start + open.len()..].find(close) {
                let end = start + open.len() + rel_end + close.len();
                s.replace_range(start..end, "");
            } else {
                s.truncate(start);
                break;
            }
        }
    }
    let mut out = s.trim().to_string();
    for prefix in ["Translation:", "Translated:", "訳:", "翻訳:"] {
        if let Some(rest) = out.strip_prefix(prefix) {
            out = rest.trim().to_string();
        }
    }
    if !preserve_quotes {
        let chars: Vec<char> = out.chars().collect();
        if chars.len() >= 2 {
            let pair = (chars[0], chars[chars.len() - 1]);
            if matches!(pair, ('"', '"') | ('“', '”') | ('「', '」') | ('『', '』')) {
                out = chars[1..chars.len() - 1]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string();
            }
        }
    }
    out
}

pub fn parse_numbered_lines(output: &str, count: usize) -> Vec<Option<String>> {
    let mut results: Vec<Option<String>> = vec![None; count];
    for raw_line in output.lines() {
        let line = raw_line.trim();
        let Some(rest) = line.strip_prefix('[') else {
            continue;
        };
        let Some((num_str, after)) = rest.split_once(']') else {
            continue;
        };
        let Ok(idx1) = num_str.trim().parse::<usize>() else {
            continue;
        };
        if idx1 == 0 || idx1 > count {
            continue;
        }
        let cleaned = after
            .trim()
            .trim_start_matches(':')
            .trim_start_matches('-')
            .trim();
        if !cleaned.is_empty() {
            results[idx1 - 1] = Some(cleaned.to_string());
        }
    }
    results
}

fn flatten_source(s: &str) -> String {
    let lines: Vec<&str> = s.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
    let sep = if lines.iter().any(|l| crate::no_space_script(l)) {
        ""
    } else {
        " "
    };
    lines.join(sep)
}

struct LlmClient {
    http: Client,
    base_url: String,
    api_key: Option<String>,
    fast_unsupported: bool,
}

impl LlmClient {
    fn new(base_url: String, api_key: Option<String>) -> Result<Self, String> {
        let http = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(600))
            .build()
            .map_err(|e| format!("could not initialize HTTP client: {e}"))?;
        Ok(Self {
            http,
            base_url,
            api_key,
            fast_unsupported: false,
        })
    }

    fn request(&self, url: &str, payload: Option<&Value>) -> Result<(u16, String), String> {
        let mut req = match payload {
            Some(body) => self.http.post(url).json(body),
            None => self.http.get(url),
        };
        if let Some(ref k) = self.api_key {
            req = req.bearer_auth(k);
        }
        let resp = req
            .send()
            .map_err(|e| format!("could not reach LLM server at {url}: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp
            .text()
            .map_err(|e| format!("failed reading response from {url}: {e}"))?;
        Ok((status, text))
    }

    fn list_models(&self) -> Result<Vec<String>, String> {
        let url = format!("{}/models", self.base_url);
        let (status, body) = self.request(&url, None)?;
        if !(200..300).contains(&status) {
            return Err(format!("GET {url} returned HTTP {status}: {}", body.trim()));
        }
        let v: Value =
            serde_json::from_str(&body).map_err(|e| format!("invalid /models JSON: {e}"))?;
        let mut ids = Vec::new();
        if let Some(arr) = v.get("data").and_then(Value::as_array) {
            for item in arr {
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    ids.push(id.to_string());
                }
            }
        }
        Ok(ids)
    }

    fn chat(
        &mut self,
        model: &str,
        messages: Value,
        extra_kwargs: Option<Value>,
        max_tokens: Option<u32>,
    ) -> Result<String, String> {
        let use_fast =
            is_qwen_thinking_model(model) && !model.contains(':') && !self.fast_unsupported;
        let model_id = if use_fast {
            format!("{model}:fast")
        } else {
            model.to_string()
        };
        match self.send_chat(
            &model_id,
            messages.clone(),
            extra_kwargs.clone(),
            max_tokens,
            false,
        ) {
            Ok(text) => Ok(text),
            Err((status, _)) if use_fast && matches!(status, 400 | 404) => {
                self.fast_unsupported = true;
                self.send_chat(model, messages, extra_kwargs, max_tokens, true)
                    .map_err(|(st, m)| format!("LLM request failed (HTTP {st}): {m}"))
            }
            Err((status, msg)) => Err(format!("LLM request failed (HTTP {status}): {msg}")),
        }
    }

    fn send_chat(
        &self,
        model_id: &str,
        messages: Value,
        extra_kwargs: Option<Value>,
        max_tokens: Option<u32>,
        disable_thinking_kwarg: bool,
    ) -> Result<String, (u16, String)> {
        let mut payload = json!({
            "model": model_id,
            "messages": messages,
            "stream": false,
            "temperature": 0.2,
        });
        if let Some(mt) = max_tokens {
            payload["max_tokens"] = json!(mt);
        }
        let mut kwargs = extra_kwargs
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        if disable_thinking_kwarg {
            kwargs.insert("enable_thinking".into(), json!(false));
        }
        if !kwargs.is_empty() {
            payload["chat_template_kwargs"] = Value::Object(kwargs);
        }
        let url = format!("{}/chat/completions", self.base_url);
        let (status, resp) = self.request(&url, Some(&payload)).map_err(|e| (0, e))?;
        if !(200..300).contains(&status) {
            return Err((status, resp.trim().chars().take(400).collect()));
        }
        let v: Value = serde_json::from_str(&resp)
            .map_err(|e| (status, format!("invalid JSON response: {e}")))?;
        let content = v
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .ok_or_else(|| (status, "missing choices[0].message.content".to_string()))?;
        Ok(content.to_string())
    }
}

fn translate_hymt_cue(
    client: &mut LlmClient,
    model: &str,
    src_text: &str,
    context_pairs: &[(String, String)],
    tgt_name: &str,
) -> Result<String, String> {
    let prompt = if context_pairs.is_empty() {
        format!(
            "Translate the following text into {tgt_name}. Note that you should only output the translated result without any additional explanation:\n{src_text}"
        )
    } else {
        let ctx: String = context_pairs
            .iter()
            .map(|(s, t)| format!("{s} -> {t}"))
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "{ctx}\n\nReference the above information and translate the following text into {tgt_name}. Note that you should only output the translated result without any additional explanation:\n{src_text}"
        )
    };
    let raw = client.chat(
        model,
        json!([{"role": "user", "content": prompt}]),
        None,
        Some(256),
    )?;
    Ok(clean_output(&raw, source_is_quoted(src_text)))
}

fn translate_plamo_cue(
    client: &mut LlmClient,
    model: &str,
    src_text: &str,
    context_pairs: &[(String, String)],
    src_code: Option<&str>,
    tgt_code: &str,
) -> Result<String, String> {
    let mut messages = Vec::new();
    for (s, t) in context_pairs {
        messages.push(json!({"role": "user", "content": s}));
        messages.push(json!({"role": "assistant", "content": t}));
    }
    messages.push(json!({"role": "user", "content": src_text}));
    let mut kwargs = serde_json::Map::new();
    kwargs.insert("target_lang".into(), json!(tgt_code));
    if let Some(sc) = src_code {
        if sc != "auto" && !sc.is_empty() {
            kwargs.insert("source_lang".into(), json!(sc));
        }
    }
    let raw = client.chat(
        model,
        Value::Array(messages),
        Some(Value::Object(kwargs)),
        Some(256),
    )?;
    Ok(clean_output(&raw, source_is_quoted(src_text)))
}

fn translate_chat_batch(
    client: &mut LlmClient,
    model: &str,
    batch: &[(String, usize)],
    context_pairs: &[(String, String)],
    tgt_name: &str,
    shorten: bool,
) -> Result<Vec<Option<String>>, String> {
    let system = if shorten {
        format!(
            "You are a professional movie subtitle translator. Translate each numbered sentence into natural, concise {tgt_name} subtitles that fit comfortably within each item's max character count for comfortable reading on screen. Output ONLY the numbered translations as `[1] ...`, `[2] ...`, one line per item (use `/` if you want a line break). Preserve numbers accurately. No explanations or quotes."
        )
    } else {
        format!(
            "You are a professional movie subtitle translator. Translate each numbered sentence into natural {tgt_name} subtitles. Output ONLY the numbered translations as `[1] ...`, `[2] ...`, one line per item (use `/` if you want a line break). Preserve numbers accurately. No explanations or quotes."
        )
    };
    let mut user = String::new();
    if !context_pairs.is_empty() {
        user.push_str("Previous context (do not output):\n");
        for (s, t) in context_pairs {
            user.push_str(&format!("- {s} => {t}\n"));
        }
        user.push('\n');
    }
    user.push_str("Translate these items:\n");
    for (i, (src, budget)) in batch.iter().enumerate() {
        if shorten {
            user.push_str(&format!("[{}] (max {budget} chars) {src}\n", i + 1));
        } else {
            user.push_str(&format!("[{}] {src}\n", i + 1));
        }
    }
    let raw = client.chat(
        model,
        json!([
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]),
        None,
        Some((batch.len() as u32) * 160 + 128),
    )?;
    let cleaned = clean_output(&raw, true);
    Ok(parse_numbered_lines(&cleaned, batch.len()))
}

fn translate_chat_single(
    client: &mut LlmClient,
    model: &str,
    src_text: &str,
    budget: usize,
    tgt_name: &str,
    shorten: bool,
) -> Result<String, String> {
    let prompt = if shorten {
        format!(
            "Translate this movie subtitle into natural, concise {tgt_name} in at most {budget} characters so viewers can read it quickly. Preserve numbers accurately. Output only the translation:\n{src_text}"
        )
    } else {
        format!(
            "Translate this movie subtitle into natural {tgt_name}. Preserve numbers accurately. Output only the translation:\n{src_text}"
        )
    };
    let raw = client.chat(
        model,
        json!([{"role": "user", "content": prompt}]),
        None,
        Some(192),
    )?;
    Ok(clean_output(&raw, source_is_quoted(src_text)))
}

fn shorten_single_cue(
    client: &mut LlmClient,
    model: &str,
    text: &str,
    budget: usize,
    tgt_name: &str,
) -> Result<String, String> {
    let flat = flatten_source(text);
    let prompt = format!(
        "Shorten this {tgt_name} movie subtitle to AT MOST {budget} characters while keeping the core meaning, exact numbers, and natural spoken tone. Output only the shortened subtitle:\n{flat}"
    );
    let raw = client.chat(
        model,
        json!([{"role": "user", "content": prompt}]),
        None,
        Some(160),
    )?;
    Ok(clean_output(&raw, source_is_quoted(&flat)))
}

fn source_is_quoted(s: &str) -> bool {
    let chars: Vec<char> = s.trim().chars().collect();
    if chars.len() < 2 {
        return false;
    }
    matches!(
        (chars[0], chars[chars.len() - 1]),
        ('"', '"') | ('“', '”') | ('「', '」') | ('『', '』')
    )
}

fn shorten_dialogue_cue(
    client: &mut LlmClient,
    model: &str,
    turns: &[String],
    total_budget: usize,
    tgt_name: &str,
) -> Result<String, String> {
    let total_chars: usize = turns
        .iter()
        .map(|t| t.chars().count())
        .sum::<usize>()
        .max(1);
    let usable_budget = total_budget
        .saturating_sub(turns.len() * 2)
        .max(turns.len() * 6);
    let mut out_turns = Vec::with_capacity(turns.len());
    for t in turns {
        let share = ((usable_budget as f64) * (t.chars().count() as f64 / total_chars as f64))
            .round() as usize;
        let line_budget = share.max(6);
        let cand = if t.chars().count() > line_budget {
            let s = shorten_single_cue(client, model, t, line_budget, tgt_name)?;
            if !s.is_empty() && s.chars().count() < t.chars().count() {
                s
            } else {
                t.clone()
            }
        } else {
            t.clone()
        };
        out_turns.push(cand);
    }
    Ok(format_dialogue_turns(&out_turns))
}

fn shorten_cue_preserving_label(
    client: &mut LlmClient,
    model: &str,
    text: &str,
    budget: usize,
    tgt_name: &str,
) -> Result<String, String> {
    if let Some(turns) = split_dialogue_cue(text) {
        return shorten_dialogue_cue(client, model, &turns, budget, tgt_name);
    }
    let (label, body) = split_speaker_label(text);
    let prefix_len = label.map_or(0, |t| t.chars().count() + 1);
    let body_budget = budget.saturating_sub(prefix_len).max(6);
    let shortened = shorten_single_cue(client, model, body, body_budget, tgt_name)?;
    if shortened.trim().is_empty() {
        return Ok(String::new());
    }
    Ok(attach_speaker_label(label, &shortened))
}

pub type TranslateResult = (Vec<(f64, f64, String)>, Vec<crate::TimedStep>);

pub fn translate_and_shorten(
    cues: &[(f64, f64, String)],
    src_code: Option<&str>,
    tgt_code: &str,
    tgt_name: &str,
    max_chars: usize,
    cfg: &LlmConfig,
) -> Result<TranslateResult, String> {
    if cues.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut steps: Vec<crate::TimedStep> = Vec::new();
    let t_trans = Instant::now();
    let base_url = normalize_base_url(&cfg.url);
    let mut client = LlmClient::new(base_url.clone(), cfg.api_key.clone())?;
    let available = client.list_models()?;
    let model = match cfg.model.as_deref() {
        Some(req) => resolve_model_name(req, &available),
        None => auto_pick_translation_model(tgt_code, src_code, &available)?,
    };
    let kind = classify_model(&model);
    let is_cjk = is_cjk_code(tgt_code);
    let max_lines = cfg.max_lines.max(1);

    // Group cues that belong to the same sentence (while keeping multi-speaker dialogue cues and
    // differing [S<n>] speaker labels isolated).
    let groups = group_into_sentences(cues, MAX_SENTENCE_GAP_SECS, MAX_GROUP_CUES);
    let group_budgets: Vec<usize> = groups
        .iter()
        .map(|g| group_char_limit(g, max_chars, is_cjk, cfg.target_cps, max_lines))
        .collect();
    let mut translated_groups: Vec<String> = Vec::with_capacity(groups.len());

    match kind {
        ModelKind::Chat => {
            eprintln!(
                "Translating {} sentence groups ({} cues) -> {tgt_name} with {model} (combined translate+shorten pass) ...",
                groups.len(),
                cues.len()
            );
            let mut idx = 0;
            while idx < groups.len() {
                if let Some(ref turns) = groups[idx].dialogue_turns {
                    let line_budget = (group_budgets[idx] / turns.len().max(1)).max(6);
                    let mut out_turns = Vec::with_capacity(turns.len());
                    for turn in turns {
                        let t = translate_chat_single(
                            &mut client,
                            &model,
                            turn,
                            line_budget,
                            tgt_name,
                            !cfg.no_shorten,
                        )?;
                        out_turns.push(t);
                    }
                    translated_groups.push(format_dialogue_turns(&out_turns));
                    idx += 1;
                } else {
                    let mut end = idx;
                    while end < groups.len()
                        && (end - idx) < BATCH_SIZE
                        && groups[end].dialogue_turns.is_none()
                    {
                        end += 1;
                    }
                    let batch: Vec<(String, usize)> = (idx..end)
                        .map(|i| {
                            let prefix_len = groups[i]
                                .speaker_label
                                .as_ref()
                                .map_or(0, |l| l.chars().count() + 1);
                            let body_budget = group_budgets[i].saturating_sub(prefix_len).max(6);
                            (groups[i].source.clone(), body_budget)
                        })
                        .collect();
                    let ctx_start = idx.saturating_sub(CONTEXT_CUES);
                    let ctx: Vec<(String, String)> = (ctx_start..idx)
                        .map(|i| {
                            (
                                groups[i].source.clone(),
                                flatten_source(&translated_groups[i]),
                            )
                        })
                        .collect();
                    let parsed = translate_chat_batch(
                        &mut client,
                        &model,
                        &batch,
                        &ctx,
                        tgt_name,
                        !cfg.no_shorten,
                    )?;
                    for (offset, maybe_text) in parsed.into_iter().enumerate() {
                        let i = idx + offset;
                        let body_budget = batch[offset].1;
                        let text = match maybe_text {
                            Some(t) => clean_output(&t, source_is_quoted(&groups[i].source)),
                            None => translate_chat_single(
                                &mut client,
                                &model,
                                &groups[i].source,
                                body_budget,
                                tgt_name,
                                !cfg.no_shorten,
                            )?,
                        };
                        translated_groups.push(text);
                    }
                    idx = end;
                }
                eprint!(
                    "\r  Translated {}/{} groups  ({})   ",
                    translated_groups.len(),
                    groups.len(),
                    crate::fmt_dur(t_trans.elapsed().as_secs_f64())
                );
                let _ = std::io::stderr().flush();
            }
            let trans_secs = t_trans.elapsed().as_secs_f64();
            eprintln!(
                "\r  Translated {}/{} groups ({} cues) in {}       ",
                translated_groups.len(),
                groups.len(),
                cues.len(),
                crate::fmt_dur(trans_secs)
            );
            steps.push(crate::TimedStep {
                name: if cfg.no_shorten {
                    "Translating"
                } else {
                    "Translating + condensing"
                },
                secs: trans_secs,
                detail: format!("{model}, {} groups / {} cues", groups.len(), cues.len()),
            });
        }
        ModelKind::HyMt | ModelKind::PlamoTranslate => {
            let mode = if kind == ModelKind::HyMt {
                "Hy-MT2"
            } else {
                "PLaMo-3 Translate"
            };
            eprintln!(
                "Translating {} sentence groups ({} cues) -> {tgt_name} with {model} ({mode}, stage 1/2) ...",
                groups.len(),
                cues.len()
            );
            for i in 0..groups.len() {
                let ctx_start = i.saturating_sub(CONTEXT_CUES);
                let ctx: Vec<(String, String)> = (ctx_start..i)
                    .map(|j| {
                        (
                            groups[j].source.clone(),
                            flatten_source(&translated_groups[j]),
                        )
                    })
                    .collect();
                let text = if let Some(ref turns) = groups[i].dialogue_turns {
                    let mut out_turns = Vec::with_capacity(turns.len());
                    for turn in turns {
                        let t = match kind {
                            ModelKind::HyMt => {
                                translate_hymt_cue(&mut client, &model, turn, &ctx, tgt_name)?
                            }
                            ModelKind::PlamoTranslate => translate_plamo_cue(
                                &mut client,
                                &model,
                                turn,
                                &ctx,
                                src_code,
                                tgt_code,
                            )?,
                            ModelKind::Chat => unreachable!(),
                        };
                        out_turns.push(t);
                    }
                    format_dialogue_turns(&out_turns)
                } else {
                    match kind {
                        ModelKind::HyMt => translate_hymt_cue(
                            &mut client,
                            &model,
                            &groups[i].source,
                            &ctx,
                            tgt_name,
                        )?,
                        ModelKind::PlamoTranslate => translate_plamo_cue(
                            &mut client,
                            &model,
                            &groups[i].source,
                            &ctx,
                            src_code,
                            tgt_code,
                        )?,
                        ModelKind::Chat => unreachable!(),
                    }
                };
                translated_groups.push(text);
                eprint!(
                    "\r  Translated {}/{} groups  ({})   ",
                    i + 1,
                    groups.len(),
                    crate::fmt_dur(t_trans.elapsed().as_secs_f64())
                );
                let _ = std::io::stderr().flush();
            }
            let trans_secs = t_trans.elapsed().as_secs_f64();
            eprintln!(
                "\r  Translated {}/{} groups ({} cues) in {}       ",
                translated_groups.len(),
                groups.len(),
                cues.len(),
                crate::fmt_dur(trans_secs)
            );
            steps.push(crate::TimedStep {
                name: "Translating",
                secs: trans_secs,
                detail: format!("{model}, {} groups / {} cues", groups.len(), cues.len()),
            });
        }
    }

    // Re-split translated sentence groups back onto timed cues.
    let mut timed_cues: Vec<(f64, f64, String)> = Vec::with_capacity(cues.len());
    for (group, text) in groups.iter().zip(translated_groups.iter()) {
        timed_cues.extend(split_translated_group(text, group, max_chars));
    }

    let budgets: Vec<usize> = timed_cues
        .iter()
        .map(|(s, e, _)| cue_char_limit(*s, *e, max_chars, is_cjk, cfg.target_cps, max_lines))
        .collect();
    let mut translated: Vec<String> = timed_cues.iter().map(|(_, _, t)| t.clone()).collect();

    if cfg.no_shorten {
        steps.push(crate::TimedStep {
            name: "Shortening",
            secs: 0.0,
            detail: "skipped (--no-shorten)".into(),
        });
    } else {
        let too_long: Vec<usize> = (0..translated.len())
            .filter(|&i| visible_chars(&translated[i]) > budgets[i])
            .collect();
        if too_long.is_empty() {
            steps.push(crate::TimedStep {
                name: "Shortening",
                secs: 0.0,
                detail: "0 cues over budget".into(),
            });
        } else {
            let shorten_model = match kind {
                ModelKind::Chat => Some(model.clone()),
                ModelKind::HyMt | ModelKind::PlamoTranslate => match cfg.shorten_model.as_deref() {
                    Some(req) => Some(resolve_model_name(req, &available)),
                    None => auto_pick_shorten_model(&available),
                },
            };
            if let Some(sm) = shorten_model {
                let t_short = Instant::now();
                eprintln!(
                    "Shortening {}/{} over-budget cues for movie reading speed with {sm} ...",
                    too_long.len(),
                    translated.len()
                );
                let mut shortened_count = 0usize;
                for (pos, &i) in too_long.iter().enumerate() {
                    let orig_len = visible_chars(&translated[i]);
                    let mut candidate = shorten_cue_preserving_label(
                        &mut client,
                        &sm,
                        &translated[i],
                        budgets[i],
                        tgt_name,
                    )?;
                    if visible_chars(&candidate) > budgets[i] {
                        let tighter = budgets[i].saturating_sub(3).max(8);
                        let retry = shorten_cue_preserving_label(
                            &mut client,
                            &sm,
                            &candidate,
                            tighter,
                            tgt_name,
                        );
                        if let Ok(c2) = retry {
                            if !c2.is_empty() && visible_chars(&c2) < visible_chars(&candidate) {
                                candidate = c2;
                            }
                        }
                    }
                    if !candidate.is_empty() && visible_chars(&candidate) < orig_len {
                        translated[i] = candidate;
                        shortened_count += 1;
                    }
                    eprint!(
                        "\r  Shortened {}/{}  ({})   ",
                        pos + 1,
                        too_long.len(),
                        crate::fmt_dur(t_short.elapsed().as_secs_f64())
                    );
                    let _ = std::io::stderr().flush();
                }
                let short_secs = t_short.elapsed().as_secs_f64();
                eprintln!(
                    "\r  Shortened {}/{} in {} ({shortened_count} updated)   ",
                    too_long.len(),
                    too_long.len(),
                    crate::fmt_dur(short_secs)
                );
                steps.push(crate::TimedStep {
                    name: "Shortening",
                    secs: short_secs,
                    detail: format!(
                        "{sm}, {shortened_count}/{} over-budget cues",
                        too_long.len()
                    ),
                });
            } else {
                eprintln!(
                    "subs-rs: note: {}/{} cues exceed reading-speed budget, but no chat model is available to shorten them (pass --shorten-model).",
                    too_long.len(),
                    translated.len()
                );
                steps.push(crate::TimedStep {
                    name: "Shortening",
                    secs: 0.0,
                    detail: format!("skipped (no chat model for {} cues)", too_long.len()),
                });
            }
        }
    }

    let t_wrap = Instant::now();
    let wrapped: Vec<(f64, f64, String)> = timed_cues
        .iter()
        .zip(translated)
        .map(|((s, e, _), text)| (*s, *e, wrap_cue_text(&text, max_chars, max_lines)))
        .collect();
    let wrap_secs = t_wrap.elapsed().as_secs_f64();
    if wrap_secs >= 0.01 {
        steps.push(crate::TimedStep {
            name: "Wrapping cues",
            secs: wrap_secs,
            detail: format!("{} cues", wrapped.len()),
        });
    }

    Ok((wrapped, steps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_srt_handles_crlf_and_multiline() {
        let srt = "\u{feff}1\r\n00:00:01,000 --> 00:00:03,500\r\nHello world\r\nSecond line\r\n\r\n2\r\n00:01:02.250 --> 00:01:05.000\r\nBye!\r\n";
        let cues = parse_srt(srt).unwrap();
        assert_eq!(cues.len(), 2);
        assert!((cues[0].0 - 1.0).abs() < 1e-6);
        assert!((cues[0].1 - 3.5).abs() < 1e-6);
        assert_eq!(cues[0].2, "Hello world\nSecond line");
        assert!((cues[1].0 - 62.25).abs() < 1e-6);
        assert_eq!(cues[1].2, "Bye!");
    }

    #[test]
    fn model_resolution_and_classification() {
        let avail = vec![
            "glm-ocr-q8_0".to_string(),
            "hy-mt2-1.8b-q4_k_m".to_string(),
            "hy-mt2-7b-q4_k_m".to_string(),
            "plamo-3-translate-2b-q4_k_m".to_string(),
            "plamo-3-translate-8b-q4_k_m".to_string(),
            "qwen3.5-2b-q4_k_m".to_string(),
            "qwen3.5-4b-q4_k_m".to_string(),
            "gemma-4-e2b-it-q4_k_m".to_string(),
        ];
        assert_eq!(classify_model("hy-mt2-1.8b-q4_k_m"), ModelKind::HyMt);
        assert_eq!(classify_model("hy-mt2-7b"), ModelKind::HyMt);
        assert_eq!(classify_model("plamo3-2b"), ModelKind::PlamoTranslate);
        assert_eq!(classify_model("plamo3-8b"), ModelKind::PlamoTranslate);
        assert_eq!(classify_model("qwen3.5-2b-q4_k_m"), ModelKind::Chat);
        assert_eq!(classify_model("qwen3.5-4b-q4_k_m"), ModelKind::Chat);
        assert_eq!(classify_model("gemma-4-e2b-it-q4_k_m"), ModelKind::Chat);

        assert_eq!(
            resolve_model_name("plamo3-2b", &avail),
            "plamo-3-translate-2b-q4_k_m"
        );
        assert_eq!(
            resolve_model_name("plamo3-8b", &avail),
            "plamo-3-translate-8b-q4_k_m"
        );
        assert_eq!(resolve_model_name("hy-mt2-7b", &avail), "hy-mt2-7b-q4_k_m");
        assert_eq!(
            resolve_model_name("hy-mt2-1.8b-q4_k_m", &avail),
            "hy-mt2-1.8b-q4_k_m"
        );
        assert_eq!(
            auto_pick_translation_model("ja", Some("en"), &avail).unwrap(),
            "plamo-3-translate-8b-q4_k_m"
        );
        assert_eq!(
            auto_pick_shorten_model(&avail).unwrap(),
            "qwen3.5-4b-q4_k_m"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:9931"),
            "http://127.0.0.1:9931/v1"
        );
        assert_eq!(
            normalize_base_url("http://127.0.0.1:9931/v1/chat/completions"),
            "http://127.0.0.1:9931/v1"
        );
    }

    #[test]
    fn clean_output_strips_thinking_and_added_quotes() {
        assert_eq!(
            clean_output("<think>reasoning here</think>\n「こんにちは」", false),
            "こんにちは"
        );
        assert_eq!(clean_output("Translation: \"Hello\"", false), "Hello");
        assert_eq!(clean_output("「引用」", true), "「引用」");
    }

    #[test]
    fn numbered_batch_parsing_and_fallback_detection() {
        let out = "[1] こんにちは\n[3] さようなら\n";
        let parsed = parse_numbered_lines(out, 3);
        assert_eq!(parsed[0].as_deref(), Some("こんにちは"));
        assert!(parsed[1].is_none());
        assert_eq!(parsed[2].as_deref(), Some("さようなら"));
    }

    #[test]
    fn cue_budget_and_japanese_kinsoku_wrapping() {
        assert_eq!(cue_char_limit(0.0, 2.0, 18, true, None, 2), 12);
        assert_eq!(cue_char_limit(0.0, 1.0, 18, true, None, 2), 10);
        assert_eq!(cue_char_limit(0.0, 10.0, 18, true, None, 2), 36);
        assert_eq!(cue_char_limit(0.0, 10.0, 18, true, None, 1), 18);
        assert_eq!(cue_char_limit(0.0, 3.0, 36, false, None, 2), 45);
        assert_eq!(cue_char_limit(0.0, 1.0, 36, false, None, 2), 18);
        assert_eq!(cue_char_limit(0.0, 3.0, 36, false, Some(10.0), 2), 30);
        let wrapped = wrap_cue_text(
            "今日はとてもいい天気なので、公園へ散歩に行きましょう。",
            18,
            2,
        );
        let lines: Vec<&str> = wrapped.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines.iter().all(|l| l.chars().count() <= 18), "{wrapped}");
        assert!(
            !is_no_line_start(lines[1].chars().next().unwrap()),
            "{wrapped}"
        );
        let one_line = wrap_cue_text("今日はとてもいい天気なので、\n公園へ散歩に行こう。", 18, 1);
        assert!(!one_line.contains('\n'), "{one_line}");
        let one_line_en = wrap_cue_text("Hello world\nfrom subtitles", 12, 1);
        assert_eq!(one_line_en, "Hello world from subtitles");
    }

    #[test]
    fn never_splits_inside_numbers_or_thousands() {
        let w1 = wrap_cue_text("Pay 1 000 francs now", 11, 2);
        assert!(!w1.contains("1\n000"), "{w1}");
        let w2 = wrap_cue_text("Pay 1,000 francs now", 11, 2);
        assert!(!w2.contains("1,\n000"), "{w2}");
        let w3 = wrap_cue_text("今日は10000円の買い物をします。", 10, 2);
        assert!(!w3.contains("10\n000"), "{w3}");
        assert!(!w3.contains("100\n00"), "{w3}");
        assert!(!w3.contains("1000\n0"), "{w3}");
    }

    #[test]
    fn preserves_dialogue_dashes_in_grouping_and_wrapping() {
        let cues = vec![
            (0.0, 1.5, "And then".to_string()),
            (1.6, 3.0, "- Qui va là ?\n- C'est moi.".to_string()),
            (3.1, 4.5, "Wait a moment.".to_string()),
        ];
        let groups = group_into_sentences(&cues, MAX_SENTENCE_GAP_SECS, MAX_GROUP_CUES);
        assert_eq!(groups.len(), 3);
        assert_eq!(
            groups[1].dialogue_turns.as_deref(),
            Some(&["Qui va là ?".to_string(), "C'est moi.".to_string()][..])
        );
        let wrapped = wrap_cue_text("- どこへ行くの？\n- 市場だよ。", 6, 2);
        assert_eq!(wrapped, "- どこへ行くの？\n- 市場だよ。");
        // Dialogue stays on two lines even with --max-lines 1 (never "- A - B" on one line).
        let one_line_dialogue = wrap_cue_text("- Where are you going?\n- Home.", 36, 1);
        assert_eq!(one_line_dialogue, "- Where are you going?\n- Home.");
    }

    #[test]
    fn groups_and_splits_mid_sentence_cues() {
        let cues = vec![
            (0.0, 2.0, "I want to".to_string()),
            (2.1, 4.5, "go to the store.".to_string()),
            (5.0, 7.0, "See you later!".to_string()),
        ];
        let groups = group_into_sentences(&cues, MAX_SENTENCE_GAP_SECS, MAX_GROUP_CUES);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].source, "I want to go to the store.");
        assert_eq!(groups[0].cues.len(), 2);
        assert_eq!(groups[1].source, "See you later!");

        let split = split_translated_group(
            "私は今日、近所のスーパーへ買い物に行きたいと思っています。",
            &SentenceGroup {
                start: 0.0,
                end: 9.0,
                source: "I want to go to the neighborhood supermarket today.".to_string(),
                cues: vec![(0.0, 4.5, 25), (4.6, 9.0, 26)],
                dialogue_turns: None,
                speaker_label: None,
            },
            14,
        );
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].0, 0.0);
        assert_eq!(split[1].1, 9.0);
    }

    #[test]
    fn group_budget_uses_span_not_sum_of_floored_cues() {
        let g = SentenceGroup {
            start: 0.0,
            end: 3.0,
            source: "One two three".to_string(),
            cues: vec![(0.0, 1.0, 3), (1.0, 2.0, 3), (2.0, 3.0, 5)],
            dialogue_turns: None,
            speaker_label: None,
        };
        // 3s CJK span at 6.0 CPS -> 18 chars (not 3 * 10 = 30).
        assert_eq!(group_char_limit(&g, 18, true, None, 2), 18);
        // 3s non-CJK span at 15.0 CPS -> 45 chars (not 3 * 18 = 54).
        assert_eq!(group_char_limit(&g, 36, false, None, 2), 45);
    }

    #[test]
    fn split_translated_group_respects_tightened_thresholds() {
        let g = SentenceGroup {
            start: 0.0,
            end: 5.0,
            source: "We are heading out to the market".to_string(),
            cues: vec![(0.0, 2.5, 16), (2.6, 5.0, 16)],
            dialogue_turns: None,
            speaker_label: None,
        };
        // Total chars (24) <= max_chars*2 (36) but > max_chars (18) and span 5.0s > 4.0s -> splits.
        let split =
            split_translated_group("私たちはこれからすぐ市場へ出かけるところです。", &g, 18);
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].0, 0.0);
        assert_eq!(split[1].1, 5.0);

        // Short span (3.5s) and fits within single max_chars -> stays merged.
        let short_g = SentenceGroup {
            start: 0.0,
            end: 3.5,
            source: "Let us go now".to_string(),
            cues: vec![(0.0, 1.7, 6), (1.8, 3.5, 6)],
            dialogue_turns: None,
            speaker_label: None,
        };
        let kept = split_translated_group("もう行きましょう。", &short_g, 18);
        assert_eq!(kept.len(), 1);

        // Orphan trailing source cue (67 chars vs 4 chars, 3.26s) stays merged instead of
        // producing a 2-char Japanese fragment like "ん。".
        let orphan_g = SentenceGroup {
            start: 125.96,
            end: 129.22,
            source: "Et je n'ai même pas la force de souhaiter que les choses ne fussent pas."
                .to_string(),
            cues: vec![(125.96, 128.47, 67), (128.52, 129.22, 4)],
            dialogue_turns: None,
            speaker_label: None,
        };
        let merged =
            split_translated_group("そんなことを望む力さえ私にはありません。", &orphan_g, 18);
        assert_eq!(merged.len(), 1);
        assert!((merged[0].0 - 125.96).abs() < 1e-6);
        assert!((merged[0].1 - 129.22).abs() < 1e-6);
    }

    #[test]
    fn speaker_labels_stay_separate_and_preserved() {
        assert_eq!(
            split_speaker_label("[S1] Hello there."),
            (Some("[S1]"), "Hello there.")
        );
        assert_eq!(
            split_speaker_label("[S12] こんにちは"),
            (Some("[S12]"), "こんにちは")
        );
        assert_eq!(split_speaker_label("[1] Item one"), (None, "[1] Item one"));
        assert_eq!(
            split_speaker_label("[S] No digits"),
            (None, "[S] No digits")
        );
        assert_eq!(split_speaker_label("[S1]NoSpace"), (None, "[S1]NoSpace"));

        let cues = vec![
            (0.0, 1.5, "[S1] I want to".to_string()),
            (1.6, 3.0, "[S2] Wait a second.".to_string()),
            (3.1, 4.5, "[S2] Come back".to_string()),
            (4.6, 6.0, "[S2] right now.".to_string()),
        ];
        let groups = group_into_sentences(&cues, MAX_SENTENCE_GAP_SECS, MAX_GROUP_CUES);
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0].speaker_label.as_deref(), Some("[S1]"));
        assert_eq!(groups[0].source, "I want to");
        assert_eq!(groups[1].speaker_label.as_deref(), Some("[S2]"));
        assert_eq!(groups[1].source, "Wait a second.");
        assert_eq!(groups[2].speaker_label.as_deref(), Some("[S2]"));
        assert_eq!(groups[2].source, "Come back right now.");

        let split = split_translated_group(
            "今すぐここに戻ってきなさいと私は言っています。",
            &SentenceGroup {
                start: 0.0,
                end: 5.0,
                source: "I am telling you to come back right now.".to_string(),
                cues: vec![(0.0, 2.5, 20), (2.6, 5.0, 20)],
                dialogue_turns: None,
                speaker_label: Some("[S2]".to_string()),
            },
            18,
        );
        assert_eq!(split.len(), 2);
        assert!(split[0].2.starts_with("[S2] "), "{}", split[0].2);
        assert!(split[1].2.starts_with("[S2] "), "{}", split[1].2);

        let wrapped = wrap_cue_text("[S1] This is a fairly long subtitle line", 18, 2);
        assert!(wrapped.starts_with("[S1] "), "{wrapped}");
        assert!(!wrapped.starts_with("[S1]\n"), "{wrapped}");
        assert_eq!(
            attach_speaker_label(Some("[S1]"), "[S1] Hello"),
            "[S1] Hello"
        );
    }

    #[test]
    fn is_cjk_code_is_case_insensitive() {
        assert!(is_cjk_code("ja"));
        assert!(is_cjk_code("zh-TW"));
        assert!(is_cjk_code("zh-tw"));
        assert!(is_cjk_code("ko"));
        assert!(!is_cjk_code("fr"));
    }
}
