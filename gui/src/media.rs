use crate::srt::{pair_cues, parse_srt, PairedCue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use tokio::process::Command;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AudioTrackInfo {
    pub index: usize,
    pub codec: String,
    pub channels: u32,
    pub channel_layout: String,
    pub sample_rate: String,
    pub language: Option<String>,
    pub title: Option<String>,
    pub label: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompanionFile {
    pub lang: String,
    pub path: String,
    pub filename: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MediaProbeResult {
    pub path: String,
    pub filename: String,
    pub file_size: u64,
    pub is_srt: bool,
    pub duration_secs: Option<f64>,
    pub duration_display: String,
    pub audio_tracks: Vec<AudioTrackInfo>,
    pub companion_srt: Option<String>,
    pub companion_translated: Vec<CompanionFile>,
    pub companion_rttm: Option<String>,
    pub initial_cues: Vec<PairedCue>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DirEntryInfo {
    pub name: String,
    pub path: String,
    pub is_dir: bool,
    pub size: u64,
    pub kind: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DirListing {
    pub current: String,
    pub parent: Option<String>,
    pub entries: Vec<DirEntryInfo>,
}

pub fn format_duration(secs: f64) -> String {
    let total = secs.max(0.0).round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let s = total % 60;
    if h > 0 {
        format!("{h}h {m:02}m {s:02}s")
    } else {
        format!("{m:02}m {s:02}s")
    }
}

pub fn classify_file_kind(path: &Path) -> &'static str {
    if path.is_dir() {
        return "dir";
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "mp4" | "mkv" | "webm" | "mov" | "avi" | "m4v" | "ts" | "mp3" | "wav" | "flac" | "m4a"
        | "ogg" | "opus" | "aac" => "media",
        "srt" => "srt",
        "rttm" => "rttm",
        _ => "other",
    }
}

fn audio_track(
    index: usize,
    codec: String,
    channels: u32,
    channel_layout: String,
    sample_rate_hz: Option<f64>,
    language: Option<String>,
    title: Option<String>,
) -> AudioTrackInfo {
    let sample_rate = sample_rate_hz
        .map(|hz| {
            if hz >= 1000.0 {
                format!("{:.1} kHz", hz / 1000.0).replace(".0 kHz", " kHz")
            } else {
                format!("{hz:.0} Hz")
            }
        })
        .unwrap_or_else(|| "unknown".into());
    let lang_or_title = match (&language, &title) {
        (Some(l), Some(t)) => format!("{l} · {t}"),
        (Some(l), None) => l.clone(),
        (None, Some(t)) => t.clone(),
        (None, None) => "Audio".into(),
    };
    let label =
        format!("Track {index} · {lang_or_title} ({codec} {channel_layout} · {sample_rate})");
    AudioTrackInfo {
        index,
        codec,
        channels,
        channel_layout,
        sample_rate,
        language,
        title,
        label,
    }
}

/// Duration and audio tracks from `ffmpeg -hide_banner -i <file>` (its stderr), for when
/// `ffprobe` is not installed (the static ffmpeg that subs-rs downloads comes without it).
pub fn parse_ffmpeg_info(stderr: &str) -> (Option<f64>, Vec<AudioTrackInfo>) {
    let duration = stderr.lines().find_map(|l| {
        let rest = l.trim().strip_prefix("Duration:")?.trim();
        let hms = rest.split(',').next()?.trim();
        let mut parts = hms.split(':');
        let (h, m, sec) = (parts.next()?, parts.next()?, parts.next()?);
        let d = h.parse::<f64>().ok()? * 3600.0
            + m.parse::<f64>().ok()? * 60.0
            + sec.parse::<f64>().ok()?;
        (d > 0.0).then_some(d)
    });
    let mut tracks: Vec<AudioTrackInfo> = Vec::new();
    let lines: Vec<&str> = stderr.lines().collect();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim();
        let Some(pos) = t.find(": Audio: ").filter(|_| t.starts_with("Stream #")) else {
            continue;
        };
        let head = &t[..pos];
        let language = head
            .find('(')
            .and_then(|a| head[a + 1..].split(')').next())
            .map(str::trim)
            .filter(|l| !l.is_empty() && *l != "und")
            .map(str::to_string);
        let fields: Vec<&str> = t[pos + ": Audio: ".len()..].split(", ").collect();
        let codec = fields
            .first()
            .and_then(|c| c.split_whitespace().next())
            .unwrap_or("audio")
            .to_uppercase();
        let rate = fields
            .iter()
            .find_map(|f| f.trim().strip_suffix(" Hz")?.trim().parse::<f64>().ok());
        let layout = fields
            .iter()
            .skip_while(|f| !f.trim().ends_with(" Hz"))
            .nth(1)
            .map(|f| f.trim().to_string())
            .unwrap_or_else(|| "2ch".into());
        let channels = match layout.as_str() {
            "mono" => 1,
            "stereo" => 2,
            l if l.starts_with("5.1") => 6,
            l if l.starts_with("7.1") => 8,
            l => l.trim_end_matches(" channels").parse().unwrap_or(2),
        };
        // Stream metadata follows as indented `key : value` lines.
        let title = lines[i + 1..]
            .iter()
            .take_while(|m| !m.trim_start().starts_with("Stream #"))
            .find_map(|m| {
                let (k, v) = m.split_once(':')?;
                (k.trim() == "title").then(|| v.trim().to_string())
            })
            .filter(|t| !t.is_empty());
        tracks.push(audio_track(
            tracks.len(),
            codec,
            channels,
            layout,
            rate,
            language,
            title,
        ));
    }
    (duration, tracks)
}

/// A program on `PATH`, else the copy `subs-rs` downloads into `<cache>/subs-rs/bin`.
pub fn find_program(name: &str) -> Option<PathBuf> {
    let file = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    if let Some(p) = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|d| d.join(&file))
            .find(|p| p.is_file())
    }) {
        return Some(p);
    }
    if let Some(beside) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(&file)))
        .filter(|p| p.is_file())
    {
        return Some(beside);
    }
    let cached = dirs::cache_dir()?.join("subs-rs").join("bin").join(&file);
    cached.is_file().then_some(cached)
}

pub fn parse_ffprobe_json(raw: &str) -> (Option<f64>, Vec<AudioTrackInfo>) {
    let Ok(v) = serde_json::from_str::<Value>(raw) else {
        return (None, Vec::new());
    };
    let duration = v
        .get("format")
        .and_then(|f| f.get("duration"))
        .and_then(|d| {
            d.as_str()
                .and_then(|s| s.parse::<f64>().ok())
                .or_else(|| d.as_f64())
        })
        .filter(|d| d.is_finite() && *d > 0.0);

    let mut tracks = Vec::new();
    if let Some(streams) = v.get("streams").and_then(Value::as_array) {
        let mut audio_idx = 0usize;
        for s in streams {
            if s.get("codec_type").and_then(Value::as_str) != Some("audio") {
                continue;
            }
            let codec = s
                .get("codec_name")
                .and_then(Value::as_str)
                .unwrap_or("audio")
                .to_uppercase();
            let channels = s.get("channels").and_then(Value::as_u64).unwrap_or(2) as u32;
            let channel_layout = s
                .get("channel_layout")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| format!("{channels}ch"));
            let sample_rate = s
                .get("sample_rate")
                .and_then(Value::as_str)
                .and_then(|r| r.parse::<f64>().ok());
            let tags = s.get("tags");
            let language = tags
                .and_then(|t| t.get("language"))
                .and_then(Value::as_str)
                .map(|l| l.trim().to_string())
                .filter(|l| !l.is_empty() && l != "und");
            let title = tags
                .and_then(|t| t.get("title"))
                .and_then(Value::as_str)
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty());

            tracks.push(audio_track(
                audio_idx,
                codec,
                channels,
                channel_layout,
                sample_rate,
                language,
                title,
            ));
            audio_idx += 1;
        }
    }

    (duration, tracks)
}

pub fn discover_companions(
    media_path: &Path,
) -> (Option<String>, Vec<CompanionFile>, Option<String>) {
    let Some(parent) = media_path.parent() else {
        return (None, Vec::new(), None);
    };
    let Some(stem) = media_path.file_stem().and_then(|s| s.to_str()) else {
        return (None, Vec::new(), None);
    };

    let exact_srt = parent.join(format!("{stem}.srt"));
    let companion_srt = exact_srt
        .is_file()
        .then(|| exact_srt.to_string_lossy().into_owned());

    let exact_rttm = parent.join(format!("{stem}.rttm"));
    let companion_rttm = exact_rttm
        .is_file()
        .then(|| exact_rttm.to_string_lossy().into_owned());

    let mut translated = Vec::new();
    let prefix = format!("{stem}.");
    if let Ok(read_dir) = std::fs::read_dir(parent) {
        for entry in read_dir.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("srt")) {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if let Some(rest) = name.strip_prefix(&prefix) {
                if let Some(lang) = rest.strip_suffix(".srt") {
                    if !lang.is_empty()
                        && matches!(lang.len(), 2..=5)
                        && lang.chars().all(|c| c.is_ascii_alphabetic() || c == '-')
                    {
                        translated.push(CompanionFile {
                            lang: lang.to_string(),
                            path: p.to_string_lossy().into_owned(),
                            filename: name.to_string(),
                        });
                    }
                }
            }
        }
    }
    translated.sort_by(|a, b| a.lang.cmp(&b.lang));

    (companion_srt, translated, companion_rttm)
}

pub async fn probe_media(path: &Path, default_cps: f64) -> Result<MediaProbeResult, String> {
    if !path.is_file() {
        return Err(format!("file not found: {}", path.display()));
    }
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot stat file: {e}"))?;
    let filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("unknown")
        .to_string();
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let is_srt = canonical
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"));

    if is_srt {
        let raw = tokio::fs::read_to_string(&canonical)
            .await
            .map_err(|e| format!("could not read SRT: {e}"))?;
        let cues = parse_srt(&raw)?;
        let dur = cues.last().map(|c| c.end);
        let initial_cues = pair_cues(&cues, &[], default_cps);
        let duration_display = dur
            .map(format_duration)
            .unwrap_or_else(|| format!("{} cues", cues.len()));
        return Ok(MediaProbeResult {
            path: canonical.to_string_lossy().into_owned(),
            filename,
            file_size: meta.len(),
            is_srt: true,
            duration_secs: dur,
            duration_display,
            audio_tracks: Vec::new(),
            companion_srt: None,
            companion_translated: Vec::new(),
            companion_rttm: None,
            initial_cues,
        });
    }

    let (duration_secs, audio_tracks) =
        match Command::new(find_program("ffprobe").unwrap_or_else(|| PathBuf::from("ffprobe")))
            .args([
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
            ])
            .arg(&canonical)
            .output()
            .await
        {
            Ok(out) if out.status.success() => {
                parse_ffprobe_json(&String::from_utf8_lossy(&out.stdout))
            }
            // No ffprobe: read the same facts from `ffmpeg -i` (which exits non-zero without an output).
            _ => match find_program("ffmpeg") {
                Some(ffmpeg) => match Command::new(ffmpeg)
                    .arg("-hide_banner")
                    .arg("-i")
                    .arg(&canonical)
                    .output()
                    .await
                {
                    Ok(out) => parse_ffmpeg_info(&String::from_utf8_lossy(&out.stderr)),
                    Err(_) => (None, Vec::new()),
                },
                None => (None, Vec::new()),
            },
        };

    let (companion_srt, companion_translated, companion_rttm) = discover_companions(&canonical);
    let duration_display = duration_secs
        .map(format_duration)
        .unwrap_or_else(|| "Unknown duration".into());

    Ok(MediaProbeResult {
        path: canonical.to_string_lossy().into_owned(),
        filename,
        file_size: meta.len(),
        is_srt: false,
        duration_secs,
        duration_display,
        audio_tracks,
        companion_srt,
        companion_translated,
        companion_rttm,
        initial_cues: Vec::new(),
    })
}

pub fn list_directory(
    requested: Option<&str>,
    filter: Option<&str>,
    fallback_dir: &Path,
) -> Result<DirListing, String> {
    let dir = match requested.map(str::trim).filter(|s| !s.is_empty()) {
        Some("~") => dirs::home_dir().unwrap_or_else(|| fallback_dir.to_path_buf()),
        Some(p) => PathBuf::from(p),
        None => fallback_dir.to_path_buf(),
    };
    if !dir.is_dir() {
        return Err(format!("not a directory: {}", dir.display()));
    }
    let current = std::fs::canonicalize(&dir).unwrap_or(dir);
    let parent = current.parent().map(|p| p.to_string_lossy().into_owned());
    let filter_mode = filter.unwrap_or("all").to_ascii_lowercase();

    let mut entries = Vec::new();
    let read_dir = std::fs::read_dir(&current)
        .map_err(|e| format!("cannot read {}: {e}", current.display()))?;
    for item in read_dir.flatten() {
        let p = item.path();
        let name = item.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let is_dir = p.is_dir();
        let kind = classify_file_kind(&p);
        if !is_dir {
            let keep = match filter_mode.as_str() {
                "media" => matches!(kind, "media" | "srt"),
                "srt" => kind == "srt",
                "rttm" => kind == "rttm",
                _ => true,
            };
            if !keep {
                continue;
            }
        }
        let size = if is_dir {
            0
        } else {
            item.metadata().map(|m| m.len()).unwrap_or(0)
        };
        entries.push(DirEntryInfo {
            name,
            path: p.to_string_lossy().into_owned(),
            is_dir,
            size,
            kind: kind.to_string(),
        });
    }

    entries.sort_by(|a, b| {
        b.is_dir
            .cmp(&a.is_dir)
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });

    Ok(DirListing {
        current: current.to_string_lossy().into_owned(),
        parent,
        entries,
    })
}

pub fn sanitize_upload_filename(raw: &str) -> Result<String, String> {
    let base = Path::new(raw.trim())
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    let cleaned: String = base
        .chars()
        .filter(|c| !matches!(c, '/' | '\\' | '\0'))
        .collect();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        return Err("invalid upload filename".into());
    }
    Ok(cleaned)
}

fn parse_xdg_videos_from_user_dirs(content: &str, home: &str) -> Option<PathBuf> {
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("XDG_VIDEOS_DIR=") {
            let unquoted = rest.trim().trim_matches('"').trim_matches('\'');
            let expanded = if let Some(rel) = unquoted.strip_prefix("$HOME/") {
                PathBuf::from(home).join(rel)
            } else if let Some(rel) = unquoted.strip_prefix("${HOME}/") {
                PathBuf::from(home).join(rel)
            } else if unquoted == "$HOME" || unquoted == "${HOME}" {
                PathBuf::from(home)
            } else if !unquoted.is_empty() {
                PathBuf::from(unquoted)
            } else {
                continue;
            };
            if expanded.is_dir() {
                return Some(expanded);
            }
        }
    }
    None
}

pub fn resolve_uploads_dir(
    xdg_videos_dir: Option<&str>,
    user_dirs_content: Option<&str>,
    home_dir: Option<&str>,
) -> PathBuf {
    if let Some(p) = xdg_videos_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let path = PathBuf::from(p);
        if path.is_dir() {
            return path.join("subs-rs");
        }
    }
    if let (Some(content), Some(home)) = (
        user_dirs_content,
        home_dir.map(str::trim).filter(|s| !s.is_empty()),
    ) {
        if let Some(videos) = parse_xdg_videos_from_user_dirs(content, home) {
            return videos.join("subs-rs");
        }
    }
    if let Some(home) = home_dir.map(str::trim).filter(|s| !s.is_empty()) {
        let home_path = PathBuf::from(home);
        for candidate in ["Videos", "Movies"] {
            let dir = home_path.join(candidate);
            if dir.is_dir() {
                return dir.join("subs-rs");
            }
        }
        return home_path.join("subs-rs");
    }
    PathBuf::from("/tmp/subs-rs-uploads")
}

pub fn default_uploads_dir() -> PathBuf {
    let xdg_videos = std::env::var("XDG_VIDEOS_DIR").ok();
    let home = dirs::home_dir().map(|h| h.to_string_lossy().into_owned());
    let user_dirs = home
        .as_deref()
        .and_then(|h| std::fs::read_to_string(Path::new(h).join(".config/user-dirs.dirs")).ok());
    resolve_uploads_dir(xdg_videos.as_deref(), user_dirs.as_deref(), home.as_deref())
}

pub async fn create_upload_dest(dir: &Path, filename: &str) -> Result<PathBuf, String> {
    let safe = sanitize_upload_filename(filename)?;
    tokio::fs::create_dir_all(dir)
        .await
        .map_err(|e| format!("could not create upload dir {}: {e}", dir.display()))?;
    Ok(dir.join(safe))
}

#[cfg(test)]
mod tests {
    #[test]
    fn ffmpeg_info_gives_duration_and_tracks_without_ffprobe() {
        let stderr = "Input #0, matroska,webm, from 'film.mkv':\n  Duration: 01:41:14.50, start: 0.000000, bitrate: 4000 kb/s\n  Stream #0:0: Video: h264 (High), yuv420p, 1920x1080\n  Stream #0:1(fre): Audio: eac3, 48000 Hz, 5.1(side), fltp, 640 kb/s (default)\n    Metadata:\n      title           : VF\n  Stream #0:2(eng): Audio: aac (LC), 44100 Hz, stereo, fltp\n";
        let (dur, tracks) = super::parse_ffmpeg_info(stderr);
        assert_eq!(dur, Some(6074.5));
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].codec, "EAC3");
        assert_eq!(tracks[0].channels, 6);
        assert_eq!(tracks[0].language.as_deref(), Some("fre"));
        assert_eq!(tracks[0].title.as_deref(), Some("VF"));
        assert_eq!(tracks[1].index, 1);
        assert_eq!(tracks[1].sample_rate, "44.1 kHz");
        assert_eq!(tracks[1].title, None);
        assert!(tracks[1].label.starts_with("Track 1 · eng (AAC stereo"));
    }

    use super::*;

    #[test]
    fn sanitize_filename_strips_paths_and_rejects_traversal() {
        assert_eq!(
            sanitize_upload_filename("../../etc/passwd").unwrap(),
            "passwd"
        );
        assert_eq!(
            sanitize_upload_filename("movie 2024.srt").unwrap(),
            "movie 2024.srt"
        );
        assert!(sanitize_upload_filename("..").is_err());
        assert!(sanitize_upload_filename("   ").is_err());
    }

    #[test]
    fn parse_ffprobe_json_extracts_duration_and_audio_streams() {
        let json = r#"{
            "format": { "duration": "7274.50" },
            "streams": [
                { "codec_type": "video", "codec_name": "h264" },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                    "channel_layout": "stereo",
                    "sample_rate": "48000",
                    "tags": { "language": "fre" }
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                    "sample_rate": "48000",
                    "tags": { "title": "Commentary" }
                }
            ]
        }"#;
        let (dur, tracks) = parse_ffprobe_json(json);
        assert!((dur.unwrap() - 7274.5).abs() < 0.01);
        assert_eq!(tracks.len(), 2);
        assert_eq!(tracks[0].index, 0);
        assert_eq!(tracks[0].language.as_deref(), Some("fre"));
        assert!(tracks[0].label.contains("48 kHz"));
        assert_eq!(tracks[1].index, 1);
        assert!(tracks[1].label.contains("Commentary"));
    }

    #[test]
    fn discover_companions_finds_source_translated_and_rttm() {
        let tmp = std::env::temp_dir().join(format!("subs_gui_comp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let mp4 = tmp.join("The.Miser.1980.mp4");
        let srt = tmp.join("The.Miser.1980.srt");
        let ja = tmp.join("The.Miser.1980.ja.srt");
        let rttm = tmp.join("The.Miser.1980.rttm");
        std::fs::write(&mp4, b"").unwrap();
        std::fs::write(&srt, b"").unwrap();
        std::fs::write(&ja, b"").unwrap();
        std::fs::write(&rttm, b"").unwrap();

        let (comp_srt, comp_trans, comp_rttm) = discover_companions(&mp4);
        assert!(comp_srt.is_some());
        assert!(comp_rttm.is_some());
        assert_eq!(comp_trans.len(), 1);
        assert_eq!(comp_trans[0].lang, "ja");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn list_directory_filters_and_sorts_entries() {
        let tmp = std::env::temp_dir().join(format!("subs_gui_ls_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("sub")).unwrap();
        std::fs::write(tmp.join("a.mp4"), b"123").unwrap();
        std::fs::write(tmp.join("b.srt"), b"45").unwrap();
        std::fs::write(tmp.join("c.rttm"), b"6").unwrap();
        std::fs::write(tmp.join("d.txt"), b"7").unwrap();

        let media = list_directory(Some(tmp.to_str().unwrap()), Some("media"), &tmp).unwrap();
        assert_eq!(media.entries[0].name, "sub");
        assert!(media.entries[0].is_dir);
        let file_names: Vec<&str> = media
            .entries
            .iter()
            .filter(|e| !e.is_dir)
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(file_names, vec!["a.mp4", "b.srt"]);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn resolve_uploads_dir_prefers_os_videos_dir() {
        let tmp = std::env::temp_dir().join(format!("subs_gui_videos_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let videos = tmp.join("Videos");
        let custom_vid = tmp.join("ビデオ");
        std::fs::create_dir_all(&videos).unwrap();
        std::fs::create_dir_all(&custom_vid).unwrap();

        // 1) Explicit XDG_VIDEOS_DIR wins when it exists.
        assert_eq!(
            resolve_uploads_dir(custom_vid.to_str(), None, tmp.to_str()),
            custom_vid.join("subs-rs")
        );

        // 2) user-dirs.dirs XDG_VIDEOS_DIR with $HOME expansion.
        let cfg = "XDG_VIDEOS_DIR=\"$HOME/ビデオ\"\n";
        assert_eq!(
            resolve_uploads_dir(None, Some(cfg), tmp.to_str()),
            custom_vid.join("subs-rs")
        );

        // 3) Standard ~/Videos fallback.
        assert_eq!(
            resolve_uploads_dir(None, None, tmp.to_str()),
            videos.join("subs-rs")
        );

        // 4) When neither Videos nor Movies exists, falls back to ~/subs-rs.
        let _ = std::fs::remove_dir_all(&videos);
        assert_eq!(
            resolve_uploads_dir(None, None, tmp.to_str()),
            tmp.join("subs-rs")
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
