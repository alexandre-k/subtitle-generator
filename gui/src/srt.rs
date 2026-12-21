use encoding_rs::SHIFT_JIS;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cue {
    pub index: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairedCue {
    pub index: usize,
    pub start: f64,
    pub end: f64,
    pub start_tc: String,
    pub end_tc: String,
    pub source_text: Option<String>,
    pub translated_text: Option<String>,
    pub cps: f64,
    pub char_count: usize,
    pub over_budget: bool,
    pub is_dashed: bool,
    pub speaker_label: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExportFormat {
    #[default]
    Srt,
    Ass,
    Vtt,
    Txt,
}

impl ExportFormat {
    pub fn extension(self) -> &'static str {
        match self {
            ExportFormat::Srt => "srt",
            ExportFormat::Ass => "ass",
            ExportFormat::Vtt => "vtt",
            ExportFormat::Txt => "txt",
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            ExportFormat::Srt => "application/x-subrip; charset=utf-8",
            ExportFormat::Ass => "text/plain; charset=utf-8",
            ExportFormat::Vtt => "text/vtt; charset=utf-8",
            ExportFormat::Txt => "text/plain; charset=utf-8",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TrackSelection {
    Translated,
    #[default]
    Bilingual,
    Source,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TextEncoding {
    #[default]
    Utf8,
    Utf8Bom,
    ShiftJis,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LineEnding {
    #[default]
    Lf,
    Crlf,
}

impl LineEnding {
    fn as_str(self) -> &'static str {
        match self {
            LineEnding::Lf => "\n",
            LineEnding::Crlf => "\r\n",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExportOptions {
    #[serde(default)]
    pub format: ExportFormat,
    #[serde(default)]
    pub track: TrackSelection,
    #[serde(default)]
    pub encoding: TextEncoding,
    #[serde(default)]
    pub line_ending: LineEnding,
    #[serde(default = "default_true")]
    pub include_speaker_dashes: bool,
    #[serde(default)]
    pub include_cps_comments: bool,
    #[serde(default)]
    pub filename: Option<String>,
}

fn default_true() -> bool {
    true
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            format: ExportFormat::Srt,
            track: TrackSelection::Bilingual,
            encoding: TextEncoding::Utf8,
            line_ending: LineEnding::Lf,
            include_speaker_dashes: true,
            include_cps_comments: false,
            filename: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExportResult {
    pub preview_text: String,
    pub bytes: Vec<u8>,
    pub byte_len: usize,
    pub cue_count: usize,
}

pub fn format_srt_ts(secs: f64) -> String {
    let ms = (secs.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02},{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

pub fn format_vtt_ts(secs: f64) -> String {
    let ms = (secs.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

pub fn format_ass_ts(secs: f64) -> String {
    let cs = (secs.max(0.0) * 100.0).round() as u64;
    format!(
        "{}:{:02}:{:02}.{:02}",
        cs / 360_000,
        cs / 6_000 % 60,
        cs / 100 % 60,
        cs % 100
    )
}

pub fn parse_srt_ts(raw: &str) -> Result<f64, String> {
    let s = raw.trim().replace(',', ".");
    let mut parts = s.split(':');
    let h: f64 = parts
        .next()
        .ok_or_else(|| format!("invalid timestamp '{raw}'"))?
        .trim()
        .parse()
        .map_err(|_| format!("invalid hours in '{raw}'"))?;
    let m: f64 = parts
        .next()
        .ok_or_else(|| format!("invalid timestamp '{raw}'"))?
        .trim()
        .parse()
        .map_err(|_| format!("invalid minutes in '{raw}'"))?;
    let sec: f64 = parts
        .next()
        .ok_or_else(|| format!("invalid timestamp '{raw}'"))?
        .trim()
        .parse()
        .map_err(|_| format!("invalid seconds in '{raw}'"))?;
    if parts.next().is_some() {
        return Err(format!("invalid timestamp '{raw}'"));
    }
    Ok((h * 3600.0 + m * 60.0 + sec).max(0.0))
}

pub fn parse_srt(raw: &str) -> Result<Vec<Cue>, String> {
    let cleaned = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    let normalized = cleaned.replace("\r\n", "\n").replace('\r', "\n");
    let mut cues = Vec::new();
    let mut lines = normalized.lines().peekable();

    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip optional cue sequence number line if followed by a timing line.
        let timing_line = if trimmed.contains("-->") {
            trimmed.to_string()
        } else {
            let next = match lines.next() {
                Some(n) => n.trim().to_string(),
                None => continue,
            };
            if !next.contains("-->") {
                continue;
            }
            next
        };

        let Some((start_s, end_rest)) = timing_line.split_once("-->") else {
            continue;
        };
        let end_s = end_rest.split_whitespace().next().unwrap_or("");
        let start = parse_srt_ts(start_s)?;
        let end = parse_srt_ts(end_s)?;

        let mut text_lines = Vec::new();
        for tline in lines.by_ref() {
            if tline.trim().is_empty() {
                break;
            }
            text_lines.push(tline.trim_end().to_string());
        }
        cues.push(Cue {
            index: cues.len() + 1,
            start,
            end: end.max(start),
            text: text_lines.join("\n"),
        });
    }

    Ok(cues)
}

/// Extract an optional `[S<n>] ` speaker label prefix (matches `subs-rs` conventions).
pub fn split_speaker_label(text: &str) -> (Option<String>, &str) {
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("[S") {
        if let Some(bracket) = rest.find(']') {
            let num = &rest[..bracket];
            if !num.is_empty() && num.chars().all(|c| c.is_ascii_digit()) {
                let after = &rest[bracket + 1..];
                let body = after.strip_prefix(' ').unwrap_or(after);
                return (Some(format!("[S{num}]")), body);
            }
        }
    }
    (None, text)
}

pub fn is_dashed_dialogue(text: &str) -> bool {
    let non_empty: Vec<&str> = text
        .lines()
        .map(str::trim_start)
        .filter(|l| !l.is_empty())
        .collect();
    non_empty.len() >= 2
        && non_empty
            .iter()
            .all(|l| l.starts_with("- ") || l.starts_with('-'))
}

pub fn visible_char_count(text: &str) -> usize {
    let (_, body) = split_speaker_label(text);
    body.lines()
        .map(|line| {
            let l = line.trim_start();
            let stripped = l.strip_prefix("- ").unwrap_or(l);
            stripped.trim().chars().count()
        })
        .sum()
}

pub fn compute_cps(start: f64, end: f64, text: &str) -> f64 {
    let dur = (end - start).max(0.1);
    let chars = visible_char_count(text) as f64;
    ((chars / dur) * 10.0).round() / 10.0
}

pub fn is_cjk_lang(lang: &str) -> bool {
    matches!(
        lang.trim().to_ascii_lowercase().as_str(),
        "ja" | "jp" | "jpn" | "japanese" | "zh" | "zh-cn" | "zh-tw" | "zh-hans" | "zh-hant" | "ko"
    )
}

pub fn default_cps_for_lang(lang: &str) -> f64 {
    if is_cjk_lang(lang) {
        6.0
    } else {
        15.0
    }
}

pub fn build_paired_cue(
    index: usize,
    start: f64,
    end: f64,
    source_text: Option<String>,
    translated_text: Option<String>,
    target_cps: f64,
) -> PairedCue {
    let active_text = translated_text
        .as_deref()
        .or(source_text.as_deref())
        .unwrap_or("");
    let char_count = visible_char_count(active_text);
    let cps = compute_cps(start, end, active_text);
    let is_dashed = source_text.as_deref().is_some_and(is_dashed_dialogue)
        || translated_text.as_deref().is_some_and(is_dashed_dialogue);
    let speaker_label = translated_text
        .as_deref()
        .and_then(|t| split_speaker_label(t).0)
        .or_else(|| {
            source_text
                .as_deref()
                .and_then(|t| split_speaker_label(t).0)
        });
    let over_budget = target_cps > 0.0 && cps > target_cps + 0.05;

    PairedCue {
        index,
        start,
        end,
        start_tc: format_srt_ts(start),
        end_tc: format_srt_ts(end),
        source_text,
        translated_text,
        cps,
        char_count,
        over_budget,
        is_dashed,
        speaker_label,
    }
}

pub fn pair_cues(source: &[Cue], translated: &[Cue], target_cps: f64) -> Vec<PairedCue> {
    if source.is_empty() && translated.is_empty() {
        return Vec::new();
    }
    if translated.is_empty() {
        return source
            .iter()
            .enumerate()
            .map(|(i, c)| {
                build_paired_cue(
                    i + 1,
                    c.start,
                    c.end,
                    Some(c.text.clone()),
                    None,
                    target_cps,
                )
            })
            .collect();
    }
    if source.is_empty() {
        return translated
            .iter()
            .enumerate()
            .map(|(i, c)| {
                build_paired_cue(
                    i + 1,
                    c.start,
                    c.end,
                    None,
                    Some(c.text.clone()),
                    target_cps,
                )
            })
            .collect();
    }
    if source.len() == translated.len() {
        return source
            .iter()
            .zip(translated.iter())
            .enumerate()
            .map(|(i, (s, t))| {
                build_paired_cue(
                    i + 1,
                    t.start,
                    t.end,
                    Some(s.text.clone()),
                    Some(t.text.clone()),
                    target_cps,
                )
            })
            .collect();
    }

    // Unequal counts: anchor on translated cues and pair with the source cue with best overlap.
    translated
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let t_mid = 0.5 * (t.start + t.end);
            let matched = source
                .iter()
                .map(|s| {
                    let overlap = (s.end.min(t.end) - s.start.max(t.start)).max(0.0);
                    let s_mid = 0.5 * (s.start + s.end);
                    let dist = (s_mid - t_mid).abs();
                    (overlap, dist, s)
                })
                .filter(|(ov, dist, _)| *ov > 0.0 || *dist <= 1.5)
                .max_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)))
                .map(|(_, _, s)| s.text.clone());

            build_paired_cue(
                i + 1,
                t.start,
                t.end,
                matched,
                Some(t.text.clone()),
                target_cps,
            )
        })
        .collect()
}

fn strip_speaker_dashes(text: &str) -> String {
    text.lines()
        .map(|l| {
            let trimmed = l.trim_start();
            if let Some(rest) = trimmed.strip_prefix("- ") {
                rest.to_string()
            } else if let Some(rest) = trimmed.strip_prefix("-\u{2009}") {
                rest.to_string()
            } else {
                l.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn cue_text_for_track(cue: &PairedCue, track: TrackSelection, include_dashes: bool) -> String {
    let raw = match track {
        TrackSelection::Translated => cue
            .translated_text
            .as_deref()
            .or(cue.source_text.as_deref())
            .unwrap_or("")
            .to_string(),
        TrackSelection::Source => cue
            .source_text
            .as_deref()
            .or(cue.translated_text.as_deref())
            .unwrap_or("")
            .to_string(),
        TrackSelection::Bilingual => match (&cue.translated_text, &cue.source_text) {
            (Some(t), Some(s)) if !t.is_empty() && !s.is_empty() && t != s => format!("{t}\n{s}"),
            (Some(t), _) if !t.is_empty() => t.clone(),
            (_, Some(s)) => s.clone(),
            _ => String::new(),
        },
    };
    if include_dashes {
        raw
    } else {
        strip_speaker_dashes(&raw)
    }
}

pub fn render_export(cues: &[PairedCue], opts: &ExportOptions) -> ExportResult {
    let eol = opts.line_ending.as_str();
    let mut text = String::new();

    match opts.format {
        ExportFormat::Srt => {
            for (i, cue) in cues.iter().enumerate() {
                let body = cue_text_for_track(cue, opts.track, opts.include_speaker_dashes);
                let normalized_body = body.replace("\r\n", "\n").replace('\n', eol);
                if opts.include_cps_comments {
                    text.push_str(&format!(
                        "{}{eol}{} --> {}{eol}{{{:.1} cps, {} chars}}{eol}{}{eol}{eol}",
                        i + 1,
                        format_srt_ts(cue.start),
                        format_srt_ts(cue.end),
                        cue.cps,
                        cue.char_count,
                        normalized_body
                    ));
                } else {
                    text.push_str(&format!(
                        "{}{eol}{} --> {}{eol}{}{eol}{eol}",
                        i + 1,
                        format_srt_ts(cue.start),
                        format_srt_ts(cue.end),
                        normalized_body
                    ));
                }
            }
        }
        ExportFormat::Vtt => {
            text.push_str(&format!("WEBVTT{eol}{eol}"));
            for cue in cues {
                let body = cue_text_for_track(cue, opts.track, opts.include_speaker_dashes)
                    .replace("\r\n", "\n")
                    .replace('\n', eol);
                if opts.include_cps_comments {
                    text.push_str(&format!(
                        "NOTE {:.1} cps · {} chars{eol}",
                        cue.cps, cue.char_count
                    ));
                }
                text.push_str(&format!(
                    "{} --> {}{eol}{}{eol}{eol}",
                    format_vtt_ts(cue.start),
                    format_vtt_ts(cue.end),
                    body
                ));
            }
        }
        ExportFormat::Ass => {
            text.push_str(&format!(
                "[Script Info]{eol}\
                 ScriptType: v4.00+{eol}\
                 PlayResX: 1920{eol}\
                 PlayResY: 1080{eol}\
                 WrapStyle: 0{eol}{eol}\
                 [V4+ Styles]{eol}\
                 Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding{eol}\
                 Style: Default,Inter,54,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,0,0,0,0,100,100,0,0,1,2,1,2,40,40,36,1{eol}{eol}\
                 [Events]{eol}\
                 Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text{eol}"
            ));
            for cue in cues {
                let body = cue_text_for_track(cue, opts.track, opts.include_speaker_dashes)
                    .replace("\r\n", "\n")
                    .replace('\n', "\\N");
                let start = format_ass_ts(cue.start);
                let end = format_ass_ts(cue.end);
                if opts.include_cps_comments {
                    text.push_str(&format!(
                        "Comment: 0,{start},{end},Default,,0,0,0,,{:.1} cps, {} chars{eol}",
                        cue.cps, cue.char_count
                    ));
                }
                text.push_str(&format!(
                    "Dialogue: 0,{start},{end},Default,,0,0,0,,{body}{eol}"
                ));
            }
        }
        ExportFormat::Txt => {
            for cue in cues {
                let body = cue_text_for_track(cue, opts.track, opts.include_speaker_dashes)
                    .replace("\r\n", "\n")
                    .replace('\n', eol);
                if opts.include_cps_comments {
                    text.push_str(&format!(
                        "[{} | {:.1} cps]{eol}{}{eol}{eol}",
                        format_vtt_ts(cue.start),
                        cue.cps,
                        body
                    ));
                } else {
                    text.push_str(&format!("{body}{eol}"));
                }
            }
        }
    }

    let bytes = match opts.encoding {
        TextEncoding::Utf8 => text.as_bytes().to_vec(),
        TextEncoding::Utf8Bom => {
            let mut buf = Vec::with_capacity(3 + text.len());
            buf.extend_from_slice(&[0xEF, 0xBB, 0xBF]);
            buf.extend_from_slice(text.as_bytes());
            buf
        }
        TextEncoding::ShiftJis => {
            let (cow, _, _) = SHIFT_JIS.encode(&text);
            cow.into_owned()
        }
    };

    let preview_lines: Vec<&str> = text.lines().take(28).collect();
    let mut preview_text = preview_lines.join("\n");
    if text.lines().count() > 28 {
        preview_text.push_str("\n...");
    }

    ExportResult {
        preview_text,
        byte_len: bytes.len(),
        bytes,
        cue_count: cues.len(),
    }
}

pub fn suggest_export_filename(
    media_path: Option<&str>,
    track: TrackSelection,
    src_lang: &str,
    tgt_lang: &str,
    format: ExportFormat,
) -> String {
    let base = media_path
        .and_then(|p| std::path::Path::new(p).file_stem())
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("subtitles");
    let src = if src_lang.is_empty() || src_lang == "auto" {
        "src"
    } else {
        src_lang
    };
    let tgt = if tgt_lang.is_empty() { "ja" } else { tgt_lang };
    let suffix = match track {
        TrackSelection::Translated => tgt.to_string(),
        TrackSelection::Source => src.to_string(),
        TrackSelection::Bilingual => format!("{tgt}-{src}"),
    };
    format!("{base}.{suffix}.{}", format.extension())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_srt_handles_bom_crlf_and_dot_separator() {
        let raw = "\u{FEFF}1\r\n00:01:44,825 --> 00:01:47.510\r\nEt quoi, charmante Élise...\r\n\r\n2\r\n00:03:39,068 --> 00:03:41,560\r\n- なぜそんなに不安なの？\r\n- 何も恐れることはないわ\r\n";
        let cues = parse_srt(raw).expect("valid srt");
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].index, 1);
        assert!((cues[0].start - 104.825).abs() < 1e-3);
        assert!((cues[0].end - 107.510).abs() < 1e-3);
        assert!(is_dashed_dialogue(&cues[1].text));
    }

    #[test]
    fn visible_char_count_and_cps_work_across_scripts() {
        assert_eq!(visible_char_count("[S1] こんにちは"), 5);
        assert_eq!(visible_char_count("- مرحبا\n- أهلا"), 9);
        assert_eq!(visible_char_count("สวัสดีครับ"), 10);
        let cps = compute_cps(0.0, 2.0, "どうした、愛しいエリーゼ");
        assert!((cps - 6.0).abs() < 0.2);
    }

    #[test]
    fn pair_cues_matches_equal_and_unequal_lists() {
        let src = vec![
            Cue {
                index: 1,
                start: 1.0,
                end: 3.0,
                text: "Hello there".into(),
            },
            Cue {
                index: 2,
                start: 4.0,
                end: 6.0,
                text: "How are you?".into(),
            },
        ];
        let tgt = vec![
            Cue {
                index: 1,
                start: 1.0,
                end: 3.0,
                text: "こんにちは".into(),
            },
            Cue {
                index: 2,
                start: 4.0,
                end: 6.0,
                text: "お元気ですか？".into(),
            },
        ];
        let paired = pair_cues(&src, &tgt, 6.0);
        assert_eq!(paired.len(), 2);
        assert_eq!(paired[0].source_text.as_deref(), Some("Hello there"));
        assert_eq!(paired[0].translated_text.as_deref(), Some("こんにちは"));

        let shorter_tgt = vec![Cue {
            index: 1,
            start: 3.9,
            end: 6.1,
            text: "お元気ですか？".into(),
        }];
        let aligned = pair_cues(&src, &shorter_tgt, 6.0);
        assert_eq!(aligned.len(), 1);
        assert_eq!(aligned[0].source_text.as_deref(), Some("How are you?"));
    }

    #[test]
    fn export_renders_all_formats_encodings_and_endings() {
        let cues = vec![build_paired_cue(
            1,
            104.825,
            107.510,
            Some("- Et quoi ?\n- Rien.".into()),
            Some("- どうした？\n- 何でもない。".into()),
            6.0,
        )];

        let srt = render_export(
            &cues,
            &ExportOptions {
                format: ExportFormat::Srt,
                track: TrackSelection::Bilingual,
                encoding: TextEncoding::Utf8Bom,
                line_ending: LineEnding::Crlf,
                include_speaker_dashes: false,
                include_cps_comments: true,
                filename: None,
            },
        );
        assert!(srt.bytes.starts_with(&[0xEF, 0xBB, 0xBF]));
        assert!(srt.preview_text.contains("どうした？"));
        assert!(!srt.preview_text.contains("- どうした？"));
        assert!(srt.preview_text.contains("cps"));
        assert!(String::from_utf8_lossy(&srt.bytes).contains("\r\n"));

        let vtt = render_export(
            &cues,
            &ExportOptions {
                format: ExportFormat::Vtt,
                track: TrackSelection::Translated,
                include_cps_comments: true,
                ..ExportOptions::default()
            },
        );
        assert!(vtt.preview_text.starts_with("WEBVTT"));
        assert!(vtt.preview_text.contains("00:01:44.825 --> 00:01:47.510"));
        assert!(vtt.preview_text.contains("NOTE "));

        let ass = render_export(
            &cues,
            &ExportOptions {
                format: ExportFormat::Ass,
                track: TrackSelection::Translated,
                ..ExportOptions::default()
            },
        );
        assert!(ass.preview_text.contains("[Events]"));
        assert!(ass
            .preview_text
            .contains("Dialogue: 0,0:01:44.83,0:01:47.51,Default"));
        assert!(ass.preview_text.contains("\\N"));

        let txt = render_export(
            &cues,
            &ExportOptions {
                format: ExportFormat::Txt,
                track: TrackSelection::Translated,
                encoding: TextEncoding::ShiftJis,
                ..ExportOptions::default()
            },
        );
        assert_eq!(txt.cue_count, 1);
        assert!(txt.byte_len > 0);
        // Shift-JIS bytes for Japanese should differ from UTF-8.
        let utf8_len = "- どうした？\n- 何でもない。\n".len();
        assert_ne!(txt.byte_len, utf8_len);
    }

    #[test]
    fn suggest_filename_respects_track_and_format() {
        let name = suggest_export_filename(
            Some("/videos/The.Miser.1980.1080p.mp4"),
            TrackSelection::Bilingual,
            "fr",
            "ja",
            ExportFormat::Srt,
        );
        assert_eq!(name, "The.Miser.1980.1080p.ja-fr.srt");
        let vtt = suggest_export_filename(
            Some("/videos/clip.mp4"),
            TrackSelection::Translated,
            "auto",
            "en",
            ExportFormat::Vtt,
        );
        assert_eq!(vtt, "clip.en.vtt");
    }
}
