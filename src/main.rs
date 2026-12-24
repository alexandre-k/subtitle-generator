//! subs-rs: speech -> .srt subtitles with whisper.cpp, on the GPU when built with `--features cuda`.
//! Optional LLM translation & movie-subtitle shortening via OpenAI-compatible server (e.g. llama-swap).
//!
//!   subs-rs movie.mkv                         -> movie.srt (language detected)
//!   subs-rs movie.mkv --lang ja --max-chars 22
//!   subs-rs movie.mkv --lang en --audio-stream 0 --normalize-audio
//!   subs-rs movie.mkv --duration 10m          -> first 10 minutes
//!   subs-rs movie.mkv --start 25:00 --duration 10m
//!   subs-rs movie.mkv --translate             -> movie.en.srt (English from any language)
//!   subs-rs movie.mkv --to ja                 -> movie.srt + movie.ja.srt (via llama-swap)
//!   subs-rs movie.srt --to ja --llm-model plamo3-8b

mod deps;
mod diarize;
mod gpu;
mod models;
mod tools;
mod translate;

use clap::Parser;
use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperVadContext,
    WhisperVadContextParams, WhisperVadParams,
};

const SAMPLE_RATE: usize = 16_000;
const RESCUE_WINDOW_SECS: f64 = 25.0;
const RESCUE_PAD_SECS: f64 = 1.0;
const RESCUE_SILENCE_RMS: f32 = 0.002; // ~ -54 dBFS: skip truly dead silence
const RESCUE_TARGET_RMS: f32 = 0.08; // gentle target loudness for quiet dialogue
const RESCUE_MAX_GAIN: f32 = 8.0;
/// Seconds of slack around detected speech before a Whisper word counts as "outside speech".
const SPEECH_GATE_PAD_SECS: f64 = 0.30;
/// Minimum share of a word's duration that must touch (padded) speech for the word to be kept.
const SPEECH_MIN_OVERLAP: f64 = 0.25;
/// Largest pause between two speakers' lines that may still share one `- ` dialogue cue.
const DIALOGUE_MAX_GAP_SECS: f64 = 1.2;

pub(crate) struct TimedStep {
    pub name: &'static str,
    pub secs: f64,
    pub detail: String,
}

pub fn fmt_dur(secs: f64) -> String {
    let s = secs.max(0.0);
    if s < 60.0 {
        format!("{s:.2}s")
    } else if s < 3600.0 {
        let m = (s / 60.0).floor() as u64;
        let rem = s - (m as f64) * 60.0;
        format!("{m}m {rem:05.2}s")
    } else {
        let h = (s / 3600.0).floor() as u64;
        let m = ((s - (h as f64) * 3600.0) / 60.0).floor() as u64;
        let rem = (s - (h as f64) * 3600.0 - (m as f64) * 60.0).round() as u64;
        format!("{h}h {m:02}m {rem:02}s")
    }
}

fn read_launch_overhead() -> Option<f64> {
    let raw = std::env::var("SUBS_RS_LAUNCH_NS").ok()?;
    let start_ns: u128 = raw.trim().parse().ok()?;
    let now_ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let delta = now_ns.checked_sub(start_ns)? as f64 / 1_000_000_000.0;
    if (0.0..3600.0).contains(&delta) {
        Some(delta)
    } else {
        None
    }
}

fn print_timing_summary(steps: &[TimedStep], total: f64) {
    eprintln!("\nTiming:");
    for st in steps {
        if st.detail.is_empty() {
            eprintln!("  {:<25}: {:>9}", st.name, fmt_dur(st.secs));
        } else {
            eprintln!(
                "  {:<25}: {:>9}  ({})",
                st.name,
                fmt_dur(st.secs),
                st.detail
            );
        }
    }
    eprintln!("  {:<25}: {:>9}", "Total", fmt_dur(total));
}

#[derive(Parser)]
#[command(
    about = "Make .srt subtitles from speech with Whisper (whisper.cpp), optionally translating & shortening via llama-swap"
)]
struct Args {
    /// Video, audio, or existing .srt file (with --to, skips Whisper)
    #[arg(required_unless_present = "prepare")]
    media: Option<PathBuf>,
    /// Whisper model file (ggml .bin); downloaded on first use if missing and named like a
    /// whisper.cpp model (ggml-*.bin)
    #[arg(short, long, default_value_t = default_model())]
    model: String,
    /// Spoken language code (ja, en, es, th, ...); default: detect
    #[arg(long, default_value = "auto")]
    lang: String,
    /// English subtitles via Whisper, whatever the spoken language
    #[arg(long)]
    translate: bool,
    /// Audio track index in multi-track containers (ffmpeg -map 0:a:<index>)
    #[arg(long)]
    audio_stream: Option<usize>,
    /// Start timestamp in the media or .srt (e.g. 10:00, 01:15:30, 10m, 600)
    #[arg(long, visible_alias = "from", value_name = "TIME")]
    start: Option<String>,
    /// Duration to process from --start (or from 00:00; e.g. 10m, 10:00, 600)
    #[arg(long, conflicts_with = "end", value_name = "TIME")]
    duration: Option<String>,
    /// End timestamp in the media or .srt (e.g. 20:00, 01:25:30, 20m)
    #[arg(long, conflicts_with = "duration", value_name = "TIME")]
    end: Option<String>,
    /// Apply gentle dynamic audio normalization in ffmpeg for quiet movie dialogue
    #[arg(long)]
    normalize_audio: bool,
    /// Whisper no-speech probability threshold for Pass 1 (higher skips less speech; whisper.cpp default ~0.6)
    #[arg(long, default_value_t = 0.8)]
    no_speech_thold: f32,
    /// Whisper average log-probability threshold for Pass 1 (lower keeps more uncertain speech; default ~-1.0)
    #[arg(long, default_value_t = -1.5)]
    logprob_thold: f32,
    /// Whisper beam size for Pass 1 (1 = fast greedy; 5 = beam search for higher recall)
    #[arg(long, default_value_t = 1)]
    beam_size: i32,
    /// Minimum uncovered gap (seconds) to re-transcribe in Pass 2 with recall-biased settings (0 disables)
    #[arg(long, default_value_t = 8.0)]
    min_gap: f64,
    /// Translate subtitles into target language (ja, en, fr, ...) via OpenAI-compatible LLM (llama-swap)
    #[arg(long)]
    to: Option<String>,
    /// OpenAI-compatible LLM base URL (default: $LLM_URL or http://127.0.0.1:${LLM_PORT:-9931}/v1)
    #[arg(long, default_value_t = translate::default_llm_url())]
    llm_url: String,
    /// LLM translation model (e.g. hy-mt2-1.8b-q4_k_m, plamo3-2b, plamo3-8b, hy-mt2-7b, qwen3.5-4b-q4_k_m, gemma-4-e2b-it-q4_k_m); default: auto-pick from server
    #[arg(long)]
    llm_model: Option<String>,
    /// Chat model to shorten long subtitles after MT-only models (hy-mt2/plamo3); default: auto-pick from server
    #[arg(long)]
    shorten_model: Option<String>,
    /// API key for LLM server (default: $OPENAI_API_KEY or ~/llm/api-key if enabled)
    #[arg(long)]
    llm_key: Option<String>,
    /// Do not shorten translated subtitles that exceed movie reading speed
    #[arg(long)]
    no_shorten: bool,
    /// Characters per line (with --to: target width, default 18 CJK / 36 other; without --to: source width, default 22 CJK / 36 other)
    #[arg(long)]
    max_chars: Option<usize>,
    /// Source characters per line (default: --max-chars when --to is omitted, else 22 CJK / 36 other)
    #[arg(long)]
    source_max_chars: Option<usize>,
    /// Maximum duration (seconds) of a single subtitle cue
    #[arg(long, default_value_t = 4.5)]
    max_secs: f64,
    /// Maximum lines per subtitle cue (clamped >= 1; 1 forces single-line cues and flushes speaker turns)
    #[arg(long, default_value_t = 2)]
    max_lines: usize,
    /// Override target translation reading speed in characters per second (default: 6.0 CJK / 15.0 other)
    #[arg(long)]
    cps: Option<f64>,
    /// Pause threshold (seconds) to start a new subtitle cue
    #[arg(long, default_value_t = 0.45)]
    cue_gap: f64,
    /// Pause threshold (seconds) to flush on a sentence end or speaker change
    #[arg(long, default_value_t = 0.25)]
    turn_gap: f64,
    /// Do not combine rapid speaker turns with `- ` dashes; flush each turn into its own cue
    #[arg(long)]
    no_speaker_dashes: bool,
    /// Path to an external RTTM speaker diarization file for multilingual per-speaker separation
    #[arg(long)]
    diarize_rttm: Option<PathBuf>,
    /// Silero VAD model (ggml) used to drop words Whisper invents where nobody speaks
    /// (default: <OS cache dir>/whisper-cpp/ggml-silero-v6.2.0.bin; downloaded on first use)
    #[arg(long)]
    vad_model: Option<String>,
    /// Silero VAD speech probability threshold (lower keeps quieter speech)
    #[arg(long, default_value_t = 0.35)]
    vad_threshold: f32,
    /// Keep every Whisper word, even outside detected speech (disables VAD and RTTM speech gating)
    #[arg(long)]
    no_vad: bool,
    /// Run speaker diarization first (setting up its Python environment on first use) and use the
    /// resulting <media>.rttm
    #[arg(long, conflicts_with = "diarize_rttm")]
    diarize: bool,
    /// Only diarize: write the RTTM file (to --out, default <media>.rttm) and exit. With
    /// --prepare: only check ffmpeg and set up the diarization environment (no Whisper models)
    #[arg(long, conflicts_with_all = ["diarize_rttm", "diarize"])]
    diarize_only: bool,
    /// Diarization backend: nemotron, diarizen, sherpa-onnx, or pyannote
    #[arg(long, default_value = "nemotron", value_name = "NAME")]
    diarize_backend: String,
    /// Diarization device: auto, cuda, mps, or cpu (--cpu also selects cpu)
    #[arg(long, default_value = "auto", value_name = "MODE")]
    diarize_device: String,
    /// Diarization model for nemotron (default: nvidia/Nemotron-3-Diarization) or diarizen
    /// (default: BUT-FIT/diarizen-wavlm-large-s80-md-v2)
    #[arg(long, value_name = "REPO|DIR")]
    diarize_model: Option<String>,
    /// Minimum speaker hint for diarization (diarizen/pyannote; sherpa-onnx: equal min/max fixes
    /// the count; nemotron finds up to 8 speakers itself)
    #[arg(long, value_name = "N")]
    min_speakers: Option<u32>,
    /// Maximum speaker hint for diarization
    #[arg(long, value_name = "N")]
    max_speakers: Option<u32>,
    /// DiariZen batch size (keeps peak VRAM low on 4 GB GPUs)
    #[arg(long, default_value_t = 8, value_name = "N")]
    diarize_batch_size: u32,
    /// sherpa-onnx clustering threshold (lower = more speakers)
    #[arg(long, default_value_t = 0.5, value_name = "F")]
    cluster_threshold: f32,
    /// PyTorch wheel index for the diarization setup (e.g. https://download.pytorch.org/whl/cu126,
    /// or pypi); default: chosen from nvidia-smi
    #[arg(long, value_name = "URL")]
    torch_index: Option<String>,
    /// Never download models, ffmpeg, uv or Python environments; fail fast if something is
    /// missing (also SUBS_RS_OFFLINE=1)
    #[arg(long, visible_alias = "no-auto-download")]
    offline: bool,
    /// Only check ffmpeg and download missing models (plus the diarization environment with
    /// --diarize; only that with --diarize-only), then exit; no media file needed
    #[arg(long)]
    prepare: bool,
    /// Prefix RTTM speaker turns with compact normalized tags (`[S1] `, `[S2] `, ...) instead of `- ` dashes. Note: acoustic voice clusters can drift across long films (whispering, shouting, phone calls); default `- ` dashes + separate cues is recommended for movies while --speaker-labels fits interviews or debugging
    #[arg(long)]
    speaker_labels: bool,
    /// Output .srt (default: next to the input)
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Run Whisper on the CPU even if a GPU build
    #[arg(long)]
    cpu: bool,
    /// Do not automatically unload local llama-swap models before loading Whisper on GPU
    #[arg(long)]
    no_unload_llm: bool,
    /// Pause local llama-swap while Whisper runs on GPU (auto-resumes when Whisper finishes)
    #[arg(long)]
    pause_llm: bool,
    /// Unload local llama-swap models after --to translation finishes to free GPU VRAM immediately
    #[arg(long)]
    unload_llm_after: bool,
    /// CPU threads for Whisper (default: 4 on GPU to keep heat down, all cores on --cpu)
    #[arg(short, long)]
    threads: Option<usize>,
}

fn resolve_threads(explicit: Option<usize>, gpu: bool, avail: usize) -> i32 {
    match explicit {
        Some(n) => n.max(1) as i32,
        None if gpu => avail.clamp(1, 4) as i32,
        None => avail.max(1) as i32,
    }
}

fn default_model() -> String {
    models::default_model_path(models::WHISPER_MODEL)
        .to_string_lossy()
        .into_owned()
}

fn default_vad_model() -> String {
    models::default_model_path(models::VAD_MODEL)
        .to_string_lossy()
        .into_owned()
}

/// True with `--offline` or `SUBS_RS_OFFLINE=1`.
fn offline(a: &Args) -> bool {
    a.offline || tools::offline_env()
}

/// The `ffmpeg` to decode with: the system one when it has the `eac3` decoder, else a static
/// build downloaded once (unless offline); the error gives install steps for this OS.
fn require_ffmpeg(a: &Args) -> Result<PathBuf, String> {
    deps::resolve_ffmpeg(offline(a))
}

/// How to install the diarization backend for this run.
fn diarize_setup(a: &Args) -> diarize::SetupOpts {
    diarize::SetupOpts {
        cpu: a.cpu || a.diarize_device.eq_ignore_ascii_case("cpu"),
        torch_index: a.torch_index.clone(),
        offline: offline(a),
        model: a.diarize_model.clone(),
        prefetch: std::env::var_os("SUBS_RS_NO_PREFETCH").is_none_or(|v| v.is_empty() || v == "0"),
    }
}

/// The diarization job for `media`, mirroring the run's audio track and time range.
fn diarize_opts(a: &Args, media: &Path, out: &Path, range: TimeRange) -> diarize::RunOpts {
    let device = if a.cpu && a.diarize_device.eq_ignore_ascii_case("auto") {
        "cpu".to_string()
    } else {
        a.diarize_device.clone()
    };
    diarize::RunOpts {
        media: media.to_path_buf(),
        out: out.to_path_buf(),
        audio_stream: a.audio_stream,
        range,
        backend: a.diarize_backend.clone(),
        min_speakers: a.min_speakers,
        max_speakers: a.max_speakers,
        device,
        model: a.diarize_model.clone(),
        batch_size: a.diarize_batch_size,
        cluster_threshold: a.cluster_threshold,
        llm_url: a.llm_url.clone(),
        no_unload_llm: a.no_unload_llm,
        setup: diarize_setup(a),
    }
}

/// `--diarize-only`: write the RTTM file and stop.
fn diarize_only(a: &Args) -> Result<(), String> {
    let media = a.media.as_deref().ok_or("missing <MEDIA> argument")?;
    if !media.is_file() {
        return Err(format!("not found: {}", media.display()));
    }
    let range = resolve_time_range(a.start.as_deref(), a.duration.as_deref(), a.end.as_deref())?;
    let out = a
        .out
        .clone()
        .unwrap_or_else(|| media.with_extension("rttm"));
    diarize::run(&diarize_opts(a, media, &out, range))
}

/// `--prepare`: check ffmpeg, fetch missing models, and set up diarization with `--diarize`.
fn prepare(a: &Args) -> Result<(), String> {
    let ffmpeg = require_ffmpeg(a)?;
    eprintln!("Using ffmpeg: {}", ffmpeg.display());
    if a.diarize_only {
        let b = diarize::backend(&a.diarize_backend)?;
        diarize::ensure_backend(b, &diarize_setup(a))?;
        println!("==> {} diarization environment is ready", b.name);
        return Ok(());
    }
    models::ensure_model(Path::new(&a.model), offline(a))?;
    if !a.no_vad {
        let vad = a.vad_model.clone().unwrap_or_else(default_vad_model);
        match models::ensure_model(Path::new(&vad), offline(a)) {
            Ok(_) => {}
            // Only a VAD model the user asked for is required; the default one is optional.
            Err(e) if a.vad_model.is_some() => return Err(e),
            Err(e) => eprintln!("Note: {e}; transcription will run without VAD speech gating"),
        }
    }
    eprintln!(
        "Models ready in {}",
        Path::new(&a.model)
            .parent()
            .unwrap_or(Path::new("."))
            .display()
    );
    if a.diarize {
        let b = diarize::backend(&a.diarize_backend)?;
        diarize::ensure_backend(b, &diarize_setup(a))?;
        println!("==> {} diarization environment is ready", b.name);
    }
    Ok(())
}

fn resolve_source_max_chars(
    source_max_chars: Option<usize>,
    max_chars: Option<usize>,
    has_target: bool,
    source_lang: Option<&str>,
) -> usize {
    if let Some(n) = source_max_chars {
        return n.max(1);
    }
    if !has_target {
        if let Some(n) = max_chars {
            return n.max(1);
        }
    }
    if source_lang.is_some_and(translate::is_cjk_code) {
        22
    } else {
        36
    }
}

fn resolve_target_max_chars(max_chars: Option<usize>, target_code: &str) -> usize {
    if let Some(n) = max_chars {
        return n.max(1);
    }
    if translate::is_cjk_code(target_code) {
        18
    } else {
        36
    }
}

#[derive(Clone, Debug)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub space_before: bool,
    pub speaker: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct CueOptions {
    pub max_chars: usize,
    pub max_lines: usize,
    pub max_secs: f64,
    pub gap: f64,
    pub turn_gap: f64,
    pub speaker_dashes: bool,
    pub speaker_labels: bool,
}

struct RescueConfig<'a> {
    lang: &'a str,
    translate: bool,
    n_threads: i32,
    cue_opts: CueOptions,
    min_gap: f64,
    diar_segs: Option<&'a [(f64, f64, String)]>,
    /// Speech intervals (RTTM and/or Silero VAD) used to target rescue windows and drop invented words.
    speech: Option<&'a [(f64, f64)]>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TimeRange {
    pub start: f64,
    pub duration: Option<f64>,
}

impl TimeRange {
    pub fn is_active(&self) -> bool {
        self.start > 0.0 || self.duration.is_some()
    }

    pub fn end(&self) -> Option<f64> {
        self.duration.map(|d| self.start + d)
    }

    pub fn fmt_window(&self) -> String {
        match self.end() {
            Some(end) => format!("{} .. {}", ts(self.start), ts(end)),
            None => format!("{} .. end", ts(self.start)),
        }
    }
}

fn parse_unit_time(s: &str) -> Result<f64, String> {
    let bytes = s.as_bytes();
    let mut idx = 0usize;
    let mut total = 0.0f64;
    let mut seen_buckets = [false; 4];
    let mut any_component = false;

    while idx < bytes.len() {
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx >= bytes.len() {
            break;
        }

        let num_start = idx;
        let mut digits = 0usize;
        let mut dots = 0usize;
        while idx < bytes.len() {
            let b = bytes[idx];
            if b.is_ascii_digit() {
                digits += 1;
                idx += 1;
            } else if b == b'.' && dots == 0 {
                dots += 1;
                idx += 1;
            } else {
                break;
            }
        }
        if digits == 0 {
            return Err(format!("invalid time '{s}'"));
        }
        let num_str = &s[num_start..idx];
        let val: f64 = num_str
            .parse()
            .map_err(|_| format!("invalid number '{num_str}' in time '{s}'"))?;
        if !val.is_finite() || val < 0.0 {
            return Err(format!("invalid number '{num_str}' in time '{s}'"));
        }

        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        let unit_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_alphabetic() {
            idx += 1;
        }
        if unit_start == idx {
            return Err(format!(
                "missing unit after '{num_str}' in time '{s}' (expected h, m, s, or ms)"
            ));
        }
        let unit = s[unit_start..idx].to_ascii_lowercase();
        let (bucket, mult) = match unit.as_str() {
            "h" | "hr" | "hrs" | "hour" | "hours" => (0, 3600.0),
            "m" | "min" | "mins" | "minute" | "minutes" => (1, 60.0),
            "s" | "sec" | "secs" | "second" | "seconds" => (2, 1.0),
            "ms" | "msec" | "msecs" => (3, 0.001),
            _ => {
                return Err(format!(
                    "unknown unit '{unit}' in time '{s}' (expected h, m, s, or ms)"
                ));
            }
        };
        if seen_buckets[bucket] {
            return Err(format!("duplicate unit '{unit}' in time '{s}'"));
        }
        seen_buckets[bucket] = true;
        total += val * mult;
        any_component = true;
    }

    if !any_component || !total.is_finite() || total < 0.0 {
        return Err(format!("invalid time '{s}'"));
    }
    Ok(total)
}

/// Parse a timestamp or duration string such as `600`, `10:00`, `01:15:30.5`, `10m`, `1h30m`, or `500ms`.
pub fn parse_time_spec(raw: &str) -> Result<f64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("time value cannot be empty".into());
    }
    if s.starts_with('-') {
        return Err(format!("time value cannot be negative: '{s}'"));
    }
    if s.contains(':') {
        let normalized = s.replace(',', ".");
        let parts: Vec<&str> = normalized.split(':').collect();
        return match parts.as_slice() {
            [mm, ss] => {
                let m: u64 = mm
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid minutes '{mm}' in time '{s}'"))?;
                let sec: f64 = ss
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid seconds '{ss}' in time '{s}'"))?;
                if !sec.is_finite() || !(0.0..60.0).contains(&sec) {
                    return Err(format!("seconds must be in [0, 60) in time '{s}'"));
                }
                Ok(m as f64 * 60.0 + sec)
            }
            [hh, mm, ss] => {
                let h: u64 = hh
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid hours '{hh}' in time '{s}'"))?;
                let m: u64 = mm
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid minutes '{mm}' in time '{s}'"))?;
                if m >= 60 {
                    return Err(format!("minutes must be in [0, 60) in time '{s}'"));
                }
                let sec: f64 = ss
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid seconds '{ss}' in time '{s}'"))?;
                if !sec.is_finite() || !(0.0..60.0).contains(&sec) {
                    return Err(format!("seconds must be in [0, 60) in time '{s}'"));
                }
                Ok(h as f64 * 3600.0 + m as f64 * 60.0 + sec)
            }
            _ => Err(format!(
                "invalid time '{s}' (expected MM:SS, HH:MM:SS, seconds, or units like 10m)"
            )),
        };
    }
    if let Ok(val) = s.parse::<f64>() {
        if val.is_finite() && val >= 0.0 {
            return Ok(val);
        }
        return Err(format!("invalid time '{s}'"));
    }
    parse_unit_time(s)
}

pub fn resolve_time_range(
    start: Option<&str>,
    duration: Option<&str>,
    end: Option<&str>,
) -> Result<TimeRange, String> {
    if duration.is_some() && end.is_some() {
        return Err("--duration and --end cannot be used together".into());
    }
    let start_secs = match start {
        Some(s) => parse_time_spec(s).map_err(|e| format!("invalid --start: {e}"))?,
        None => 0.0,
    };
    let dur = if let Some(d) = duration {
        let v = parse_time_spec(d).map_err(|e| format!("invalid --duration: {e}"))?;
        if v <= 0.0 {
            return Err("--duration must be greater than 0".into());
        }
        Some(v)
    } else if let Some(e) = end {
        let end_secs = parse_time_spec(e).map_err(|err| format!("invalid --end: {err}"))?;
        if end_secs <= start_secs {
            return Err(format!(
                "--end ({}) must be greater than --start ({})",
                ts(end_secs),
                ts(start_secs)
            ));
        }
        Some(end_secs - start_secs)
    } else {
        None
    };
    Ok(TimeRange {
        start: start_secs,
        duration: dur,
    })
}

/// Filter and shift RTTM speaker segments into slice-relative `[0, slice_dur]` coordinates.
/// Keeps segments overlapping `[(start_offset - 0.5).max(0.0), start_offset + slice_dur + 0.5]`
/// to match `assign_speakers`'s `0.5s` midpoint drift fallback.
pub fn slice_rttm_segments(
    segs: &[(f64, f64, String)],
    start_offset: f64,
    slice_dur: f64,
) -> Vec<(f64, f64, String)> {
    let win_lo = (start_offset - 0.5).max(0.0);
    let win_hi = start_offset + slice_dur + 0.5;
    segs.iter()
        .filter(|(ss, se, _)| *se > win_lo && *ss < win_hi)
        .map(|(ss, se, spk)| {
            let ns = (*ss - start_offset).max(-0.5);
            let ne = (*se - start_offset).min(slice_dur + 0.5);
            (ns, ne, spk.clone())
        })
        .collect()
}

/// Clamp trailing cue ends to `slice_dur` (when a duration/end was requested) and shift
/// slice-relative timestamps back onto the original media timeline.
pub fn finalize_slice_cues(cues: &mut Vec<(f64, f64, String)>, range: TimeRange, slice_dur: f64) {
    if range.duration.is_some() && slice_dur > 0.0 {
        cues.retain(|(s, _, _)| *s < slice_dur);
        for (s, e, _) in cues.iter_mut() {
            *e = e.min(slice_dur).max(*s + 0.05_f64.min(slice_dur - *s));
        }
    }
    if range.start > 0.0 {
        for (s, e, _) in cues.iter_mut() {
            *s += range.start;
            *e += range.start;
        }
    }
}

/// Filter `.srt` cues to `range`, keeping interior cues and straddling cues with `>= 0.25s`
/// overlap past `range.start`, clamping cue boundaries to `[start, end]`.
pub fn filter_cues_by_range(
    cues: Vec<(f64, f64, String)>,
    range: TimeRange,
) -> Vec<(f64, f64, String)> {
    if !range.is_active() {
        return cues;
    }
    let lo = range.start;
    let hi = range.end().unwrap_or(f64::INFINITY);
    cues.into_iter()
        .filter_map(|(s, e, text)| {
            if s < hi && e > lo && (s >= lo || (e.min(hi) - lo) >= 0.25) {
                let ns = s.max(lo);
                let ne = e.min(hi);
                if ne > ns {
                    Some((ns, ne, text))
                } else {
                    None
                }
            } else {
                None
            }
        })
        .collect()
}

/// Decode any media to 16 kHz mono f32 samples with ffmpeg (what Whisper expects).
fn load_audio(
    ffmpeg: &Path,
    path: &Path,
    audio_stream: Option<usize>,
    normalize_audio: bool,
    range: TimeRange,
) -> Result<Vec<f32>, String> {
    let mut cmd = Command::new(ffmpeg);
    cmd.args(["-nostdin", "-loglevel", "error"]);
    if range.start > 0.0 {
        cmd.args(["-ss", &format!("{:.3}", range.start)]);
    }
    cmd.arg("-i").arg(path);
    if let Some(idx) = audio_stream {
        cmd.args(["-map", &format!("0:a:{idx}")]);
    }
    if let Some(dur) = range.duration {
        cmd.args(["-t", &format!("{:.3}", dur)]);
    }
    cmd.args(["-vn", "-ac", "1", "-ar", "16000"]);
    if normalize_audio {
        // Gentle dynamic loudness leveling helps quiet whispered movie dialogue survive no_speech filtering.
        cmd.args(["-af", "dynaudnorm=f=150:g=15:m=10"]);
    }
    cmd.args(["-f", "f32le", "-"]).stdout(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("could not run {} ({e})", ffmpeg.display()))?;
    let mut bytes = Vec::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() {
        return Err(format!(
            "ffmpeg could not read the audio of {}",
            path.display()
        ));
    }
    if bytes.is_empty() {
        if range.start > 0.0 {
            return Err(format!(
                "no audio decoded from {} starting at {} (check that --start is within the media duration)",
                path.display(),
                ts(range.start)
            ));
        }
        return Err(format!(
            "ffmpeg could not read the audio of {}",
            path.display()
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

/// Debug WAV dumps (`debug_pass1.wav`, `debug_gap_*.wav`) are written only when
/// `SUBS_RS_DEBUG_WAV=1`, so normal runs do not leave large files in the working directory.
fn debug_wav_enabled() -> bool {
    std::env::var_os("SUBS_RS_DEBUG_WAV").is_some_and(|v| !v.is_empty() && v != "0")
}

fn write_wav_mono(path: &Path, samples: &[f32], sample_rate: u32) -> std::io::Result<()> {
    use std::io::Write;
    let data_bytes = (samples.len() as u32).saturating_mul(2);
    let mut f = std::fs::File::create(path)?;
    f.write_all(b"RIFF")?;
    f.write_all(&(36u32.saturating_add(data_bytes)).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // linear PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&sample_rate.to_le_bytes())?;
    f.write_all(&(sample_rate * 2).to_le_bytes())?; // byte rate
    f.write_all(&2u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // bits per sample
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    let mut buf = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let pcm = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        buf.extend_from_slice(&pcm.to_le_bytes());
    }
    f.write_all(&buf)
}

/// Scripts written without spaces between words: every token is its own unit and is joined without a space.
pub(crate) fn no_space_script(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(c as u32,
        0x3040..=0x30FF | 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | // Japanese, Chinese
        0x0E00..=0x0E7F | 0x1780..=0x17FF | 0x0E80..=0x0EFF | 0x1000..=0x109F)
    }) // Thai, Khmer, Lao, Burmese
}

/// Trailing/closing punctuation tokens that should bind to the preceding word rather than
/// becoming standalone `Word`s (prevents orphaned `- ?` / `- !` turns in French and other scripts).
fn is_attaching_punct(s: &str) -> bool {
    !s.is_empty()
        && s.chars().all(|c| {
            matches!(
                c,
                '.' | ','
                    | '!'
                    | '?'
                    | ';'
                    | ':'
                    | '…'
                    | '。'
                    | '、'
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
                    | '៕'
                    | '။'
                    | '։'
                    | '՜'
                    | '՞'
                    | '།'
                    | '༎'
                    | ')'
                    | ']'
                    | '}'
                    | '）'
                    | '】'
                    | '」'
                    | '』'
                    | '》'
                    | '〉'
                    | '”'
                    | '’'
                    | '»'
                    | '›'
            )
        })
}

/// Whisper tokens (sub-words with times in 10 ms units) -> words.
pub fn tokens_to_words(tokens: &[(String, i64, i64)]) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut pending_space = false;
    for (text, t0, t1) in tokens {
        if text.starts_with("[_") || text.starts_with("<|") || text.is_empty() {
            continue; // special tokens (timestamps, language tags)
        }
        let safe_t0 = (*t0).max(0);
        let safe_t1 = (*t1).max(safe_t0);
        let (start, end) = (safe_t0 as f64 / 100.0, safe_t1 as f64 / 100.0);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            pending_space = true;
            continue;
        }
        let leading_space = pending_space || text.chars().next().is_some_and(char::is_whitespace);
        pending_space = false;
        let cjk = no_space_script(trimmed);
        match words.last_mut() {
            Some(w) if is_attaching_punct(trimmed) => {
                if leading_space
                    && !no_space_script(&w.text)
                    && trimmed
                        .chars()
                        .next()
                        .is_some_and(|c| matches!(c, '?' | '!' | ';' | ':' | '»' | '›'))
                {
                    w.text.push(' ');
                }
                w.text.push_str(trimmed);
                w.end = end.max(w.end);
            }
            Some(w) if !leading_space && !cjk && !no_space_script(&w.text) => {
                w.text.push_str(trimmed); // continuation of the same word
                w.end = end.max(w.end);
            }
            _ => words.push(Word {
                text: trimmed.to_string(),
                start,
                end,
                space_before: leading_space,
                speaker: None,
            }),
        }
    }
    words.retain(|w| !w.text.is_empty());
    words
}

fn is_thousands_group_token(text: &str) -> bool {
    let s = text.trim_start_matches(|c: char| c.is_whitespace());
    let rest = s.strip_prefix(',').unwrap_or(s);
    let digit_count = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
    if digit_count != 3 {
        return false;
    }
    let tail = &rest[digit_count..];
    tail.chars().next().is_none_or(|c| !c.is_alphanumeric())
}

fn prev_accepts_thousands_merge(text: &str, was_merged: bool) -> bool {
    let t = text.trim_end();
    if t.is_empty() || t.ends_with('.') {
        return false;
    }
    if let Some(before_comma) = t.strip_suffix(',') {
        let digits = before_comma
            .bytes()
            .rev()
            .take_while(|b| b.is_ascii_digit())
            .count();
        return (1..=3).contains(&digits) || (was_merged && digits > 0);
    }
    let digits = t.bytes().rev().take_while(|b| b.is_ascii_digit()).count();
    (1..=3).contains(&digits) || (was_merged && digits > 0)
}

/// Merge split thousands groups emitted as separate Whisper tokens:
/// e.g. `"1" + "\u{202F}000" -> "1000"`, `"1," + "000" -> "1,000"`,
/// without merging sentence-ending years like `"1980."` or standalone 4-digit years.
pub fn merge_split_numbers(words: Vec<Word>) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::with_capacity(words.len());
    let mut prev_was_merged = false;
    for w in words {
        let can_merge = out.last().is_some_and(|prev| {
            (w.start - prev.end) <= 0.8
                && prev_accepts_thousands_merge(&prev.text, prev_was_merged)
                && is_thousands_group_token(&w.text)
        });
        if can_merge {
            let prev = out.last_mut().unwrap();
            let clean_curr = w.text.trim_start_matches(|c: char| c.is_whitespace());
            prev.text.push_str(clean_curr);
            prev.end = prev.end.max(w.end);
            prev_was_merged = true;
        } else {
            out.push(w);
            prev_was_merged = false;
        }
    }
    out
}

/// Detect cues containing standalone `"000"`, `",000"`, or `".000"` tokens so users can
/// inspect potential split-number artifacts without silently rewriting numbers.
pub fn find_suspicious_zero_cues(cues: &[(f64, f64, String)]) -> Vec<(usize, f64, String)> {
    let mut hits = Vec::new();
    for (idx, (start, _, text)) in cues.iter().enumerate() {
        let suspicious = text.split_whitespace().any(|tok| {
            let cleaned = tok
                .trim_start_matches(|c| {
                    matches!(
                        c,
                        '"' | '\'' | '“' | '‘' | '«' | '‹' | '(' | '[' | '{' | '-' | '—' | '–'
                    )
                })
                .trim_end_matches(|c| {
                    matches!(
                        c,
                        '.' | ','
                            | '!'
                            | '?'
                            | ';'
                            | ':'
                            | '…'
                            | '"'
                            | '\''
                            | '”'
                            | '’'
                            | '»'
                            | '›'
                            | ')'
                            | ']'
                            | '}'
                    )
                });
            matches!(cleaned, "000" | ",000" | ".000")
        });
        if suspicious {
            hits.push((idx + 1, *start, text.clone()));
        }
    }
    hits
}

/// Parse a standard RTTM diarization file into sorted `(start, end, speaker_id)` segments.
/// Skips comments, blank lines, non-`SPEAKER` entries, malformed rows, and zero/negative durations.
pub fn parse_rttm(content: &str) -> Vec<(f64, f64, String)> {
    let mut segs = Vec::new();
    for raw in content.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 8 || fields[0] != "SPEAKER" {
            continue;
        }
        let (Ok(start), Ok(dur)) = (fields[3].parse::<f64>(), fields[4].parse::<f64>()) else {
            continue;
        };
        if !start.is_finite() || !dur.is_finite() || start < 0.0 || dur <= 0.0 {
            continue;
        }
        let spk = fields[7];
        if spk.is_empty() || spk == "<NA>" {
            continue;
        }
        segs.push((start, start + dur, spk.to_string()));
    }
    segs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    segs
}

/// Shift/compress leading words of an utterance chunk whose timestamps started prematurely
/// (e.g., Whisper stretching words backward across preceding silence or music) so the chunk
/// begins at `target_start`.
fn shift_chunk_onset(chunk: &mut [Word], target_start: f64) {
    if chunk.is_empty() {
        return;
    }
    let chunk_end = chunk.last().unwrap().end;
    if target_start <= chunk[0].start + 0.05 || target_start >= chunk_end - 0.10 {
        return;
    }

    // Find the first word cleanly past `target_start` with enough room before it to fit leading words.
    let mut end_idx = chunk.len() - 1;
    for (idx, w) in chunk.iter().enumerate().skip(1) {
        let avail = w.start - target_start;
        if w.start >= target_start + 0.15 && avail >= (idx as f64) * 0.12 {
            end_idx = idx - 1;
            let span_end = w.start;
            redistribute_words(&mut chunk[..=end_idx], target_start, span_end);
            return;
        }
    }

    // Otherwise, find the earliest word whose end gives enough room for chunk[0..=i].
    for (idx, w) in chunk.iter().enumerate() {
        let avail = w.end - target_start;
        if avail >= ((idx + 1) as f64) * 0.18 || idx == chunk.len() - 1 {
            end_idx = idx;
            break;
        }
    }
    let span_end = chunk[end_idx].end.max(target_start + 0.10);
    redistribute_words(&mut chunk[..=end_idx], target_start, span_end);
}

fn redistribute_words(slice: &mut [Word], start: f64, end: f64) {
    if slice.is_empty() || end <= start {
        return;
    }
    let weights: Vec<f64> = slice
        .iter()
        .map(|w| w.text.chars().count().max(1) as f64)
        .collect();
    let total_w: f64 = weights.iter().sum::<f64>().max(1.0);
    let span = end - start;
    let mut cur = start;
    let n = slice.len();
    for (i, w) in slice.iter_mut().enumerate() {
        let next = if i + 1 == n {
            end
        } else {
            cur + span * (weights[i] / total_w)
        };
        w.start = cur;
        w.end = next.max(cur);
        cur = next;
    }
}

/// Merge overlapping or closely adjacent RTTM segments (gap <= 0.15s) into sorted speech intervals.
fn merge_speech_intervals(segs: &[(f64, f64, String)], merge_gap: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for &(ss, se, _) in segs {
        if se <= ss {
            continue;
        }
        if let Some(last) = out.last_mut() {
            if ss <= last.1 + merge_gap {
                last.1 = last.1.max(se);
                continue;
            }
        }
        out.push((ss, se));
    }
    out
}

/// Sort and merge plain `(start, end)` speech intervals whose gap is `<= merge_gap`.
pub fn merge_intervals(intervals: &[(f64, f64)], merge_gap: f64) -> Vec<(f64, f64)> {
    let mut sorted: Vec<(f64, f64)> = intervals
        .iter()
        .copied()
        .filter(|(s, e)| s.is_finite() && e.is_finite() && e > s)
        .collect();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (ss, se) in sorted {
        if let Some(last) = out.last_mut() {
            if ss <= last.1 + merge_gap {
                last.1 = last.1.max(se);
                continue;
            }
        }
        out.push((ss, se));
    }
    out
}

/// Union of the speech found by RTTM diarization and by Silero VAD. Using the union keeps a
/// word whenever either detector heard someone, so only words that both agree are silence,
/// music, or noise get dropped.
pub fn combine_speech(
    diar: Option<&[(f64, f64, String)]>,
    vad: Option<&[(f64, f64)]>,
) -> Option<Vec<(f64, f64)>> {
    if diar.is_none() && vad.is_none() {
        return None;
    }
    let mut all: Vec<(f64, f64)> = vad.map(<[_]>::to_vec).unwrap_or_default();
    if let Some(segs) = diar {
        all.extend(segs.iter().map(|(s, e, _)| (*s, *e)));
    }
    Some(merge_intervals(&all, 0.15))
}

/// Overlap (seconds) between `[start, end]` and `speech` intervals widened by `pad` on each side.
fn padded_speech_overlap(start: f64, end: f64, speech: &[(f64, f64)], pad: f64) -> f64 {
    let (lo, hi) = (start.min(end), start.max(end));
    // Zero-length words still count when they sit inside padded speech.
    let probe_hi = if hi - lo < 0.02 { lo + 0.02 } else { hi };
    let first = speech.partition_point(|&(_, se)| se + pad <= lo);
    speech[first..]
        .iter()
        .take_while(|&&(ss, _)| ss - pad < probe_hi)
        .map(|&(ss, se)| (probe_hi.min(se + pad) - lo.max(ss - pad)).max(0.0))
        .sum()
}

/// Drop words that Whisper placed where neither VAD nor diarization heard speech, which is
/// where invented words come from (music, room tone, SFX, end-of-film silence). A word stays
/// when at least `SPEECH_MIN_OVERLAP` of it (or any of it, for very short words) touches speech
/// padded by `SPEECH_GATE_PAD_SECS`, which absorbs Whisper's usual word-timestamp drift.
/// Returns the kept words and how many were dropped.
pub fn drop_words_outside_speech(words: Vec<Word>, speech: &[(f64, f64)]) -> (Vec<Word>, usize) {
    if speech.is_empty() {
        // No speech detected at all: keep Whisper's output rather than emptying the file.
        return (words, 0);
    }
    let before = words.len();
    let kept: Vec<Word> = words
        .into_iter()
        .filter(|w| {
            let dur = (w.end - w.start).max(0.0);
            let ov = padded_speech_overlap(w.start, w.end, speech, SPEECH_GATE_PAD_SECS);
            if dur < 0.25 {
                ov > 0.0
            } else {
                ov >= dur * SPEECH_MIN_OVERLAP
            }
        })
        .collect();
    let dropped = before - kept.len();
    (kept, dropped)
}

/// Run Silero VAD (whisper.cpp, CPU only so no VRAM is used) over 16 kHz mono `audio` and return
/// speech intervals in seconds.
fn detect_speech_vad(
    model_path: &str,
    audio: &[f32],
    threshold: f32,
    n_threads: i32,
) -> Result<Vec<(f64, f64)>, String> {
    let mut ctx_params = WhisperVadContextParams::new();
    ctx_params.set_n_threads(n_threads.max(1));
    ctx_params.set_use_gpu(false);
    let mut vad = WhisperVadContext::new(model_path, ctx_params)
        .map_err(|e| format!("could not load VAD model {model_path}: {e:?}"))?;
    let mut params = WhisperVadParams::new();
    params.set_threshold(threshold.clamp(0.05, 0.95));
    params.set_min_speech_duration(150);
    params.set_min_silence_duration(300);
    params.set_speech_pad(200);
    let segs = vad
        .segments_from_samples(params, audio)
        .map_err(|e| format!("VAD failed: {e:?}"))?;
    // whisper.cpp reports VAD segment bounds in centiseconds.
    let intervals: Vec<(f64, f64)> = segs
        .map(|seg| (seg.start as f64 / 100.0, seg.end as f64 / 100.0))
        .collect();
    Ok(merge_intervals(&intervals, 0.0))
}

/// Tighten early-stretched Whisper word onsets using RTTM neural speech intervals (`segs`).
/// When Whisper places the start of a new sentence inside preceding music/silence (or grazing
/// the last <= 0.30s tail of the previous speaker before a non-speech gap), shifts the onset
/// forward to the actual RTTM speech start.
pub fn tighten_words_with_rttm(words: &mut [Word], segs: &[(f64, f64, String)]) {
    let speech = merge_speech_intervals(segs, 0.15);
    if speech.is_empty() || words.is_empty() {
        return;
    }
    let mut c_start = 0usize;
    while c_start < words.len() {
        let mut c_end = c_start + 1;
        while c_end < words.len() {
            let gap = (words[c_end].start - words[c_end - 1].end).max(0.0);
            if word_ends_sentence(&words[c_end - 1].text) || gap >= 0.40 {
                break;
            }
            c_end += 1;
        }
        let chunk = &mut words[c_start..c_end];
        let w_start = chunk[0].start;
        let w_end = chunk.last().unwrap().end;

        // Collect speech intervals overlapping this utterance chunk.
        let overlapping: Vec<(f64, f64)> = speech
            .iter()
            .copied()
            .filter(|&(ss, se)| se > w_start && ss < w_end)
            .collect();

        if !overlapping.is_empty() {
            let mut onset = overlapping[0].0;
            // If the very first overlap is only a brief <= 0.30s tail graze of a previous turn
            // followed by a > 0.30s non-speech gap into the real speech segment, snap to the next.
            if overlapping.len() >= 2 {
                let first_ov = overlapping[0].1 - w_start;
                let gap_to_second = overlapping[1].0 - overlapping[0].1;
                let second_ov = w_end.min(overlapping[1].1) - overlapping[1].0;
                if first_ov <= 0.30 && gap_to_second > 0.30 && second_ov >= 0.30 {
                    onset = overlapping[1].0;
                }
            }
            if onset > w_start + 0.25 && onset < w_end - 0.10 {
                shift_chunk_onset(chunk, onset);
            }
        }
        c_start = c_end;
    }
}

/// Fallback onset tightening when `--diarize-rttm` is not used: trims leading dead silence
/// (`RMS` far below the utterance's speech level) from early-stretched Whisper sentence starts.
pub fn tighten_words_with_audio_rms(words: &mut [Word], audio: &[f32]) {
    if words.is_empty() || audio.is_empty() {
        return;
    }
    let frame_len = SAMPLE_RATE / 50; // 20 ms frames
    let mut c_start = 0usize;
    while c_start < words.len() {
        let mut c_end = c_start + 1;
        while c_end < words.len() {
            let gap = (words[c_end].start - words[c_end - 1].end).max(0.0);
            if word_ends_sentence(&words[c_end - 1].text) || gap >= 0.40 {
                break;
            }
            c_end += 1;
        }
        let chunk = &mut words[c_start..c_end];
        let w_start = chunk[0].start.max(0.0);
        let w_end = chunk.last().unwrap().end.max(w_start);
        if w_end - w_start >= 0.8 {
            let s_idx = (w_start * SAMPLE_RATE as f64).floor() as usize;
            let e_idx = ((w_end * SAMPLE_RATE as f64).ceil() as usize).min(audio.len());
            if e_idx > s_idx + frame_len * 4 {
                let mut peak_rms = 0.0f32;
                let mut pos = s_idx;
                while pos + frame_len <= e_idx {
                    let r = slice_rms(&audio[pos..pos + frame_len]);
                    if r > peak_rms {
                        peak_rms = r;
                    }
                    pos += frame_len;
                }
                if peak_rms >= 0.015 {
                    let thresh = (peak_rms * 0.18).clamp(0.005, 0.015);
                    let mut onset_idx = s_idx;
                    let mut p = s_idx;
                    while p + frame_len <= e_idx {
                        if slice_rms(&audio[p..p + frame_len]) >= thresh {
                            onset_idx = p;
                            break;
                        }
                        p += frame_len;
                    }
                    let onset = onset_idx as f64 / SAMPLE_RATE as f64;
                    if onset > w_start + 0.35 && onset < w_end - 0.15 {
                        let target = (onset - 0.08).max(w_start);
                        shift_chunk_onset(chunk, target);
                    }
                }
            }
        }
        c_start = c_end;
    }
}

/// Assign each word a speaker from RTTM segments using summed temporal overlap,
/// `<= 0.5 s` midpoint drift fallback, `last_spk` continuity fallback, and single-word flicker smoothing.
pub fn assign_speakers(words: &mut [Word], segs: &[(f64, f64, String)]) {
    if segs.is_empty() || words.is_empty() {
        return;
    }
    let mut last_spk: Option<String> = None;
    for w in words.iter_mut() {
        let mut overlaps: BTreeMap<&str, f64> = BTreeMap::new();
        for (ss, se, spk) in segs {
            if *se <= w.start {
                continue;
            }
            if *ss >= w.end {
                break;
            }
            let ov = (w.end.min(*se) - w.start.max(*ss)).max(0.0);
            if ov > 0.0 {
                *overlaps.entry(spk.as_str()).or_insert(0.0) += ov;
            }
        }

        let chosen = if let Some((best_spk, _)) = overlaps
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(a.0)))
        {
            Some(best_spk.to_string())
        } else {
            let mid = 0.5 * (w.start + w.end);
            let nearest = segs
                .iter()
                .map(|(ss, se, spk)| {
                    let dist = if mid < *ss {
                        *ss - mid
                    } else if mid > *se {
                        mid - *se
                    } else {
                        0.0
                    };
                    (dist, spk)
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            match nearest {
                Some((dist, spk)) if dist <= 0.5 => Some(spk.clone()),
                _ => last_spk.clone(),
            }
        };

        if chosen.is_some() {
            last_spk = chosen.clone();
        }
        w.speaker = chosen;
    }

    // Smooth isolated single-word flicker surrounded closely by the same speaker.
    if words.len() >= 3 {
        let orig: Vec<Option<String>> = words.iter().map(|w| w.speaker.clone()).collect();
        for i in 1..words.len() - 1 {
            let dur = words[i].end - words[i].start;
            let gap_prev = (words[i].start - words[i - 1].end).max(0.0);
            let gap_next = (words[i + 1].start - words[i].end).max(0.0);
            if dur < 0.35
                && gap_prev < 0.3
                && gap_next < 0.3
                && orig[i - 1].is_some()
                && orig[i - 1] == orig[i + 1]
                && orig[i] != orig[i - 1]
            {
                words[i].speaker = orig[i - 1].clone();
            }
        }
    }

    // Consolidate RTTM boundary lag inside continuous uninterrupted sentences:
    // Whisper word timestamps and RTTM diarization boundaries often differ by 0.2–0.6s,
    // which otherwise assigns the first 1–2 words of a new sentence to the previous speaker.
    let mut span_start = 0usize;
    while span_start < words.len() {
        let mut span_end = span_start + 1;
        while span_end < words.len() {
            let gap = (words[span_end].start - words[span_end - 1].end).max(0.0);
            if word_ends_sentence(&words[span_end - 1].text) || gap >= 0.35 {
                break;
            }
            span_end += 1;
        }
        smooth_sentence_span_speakers(&mut words[span_start..span_end]);
        span_start = span_end;
    }
}

/// Snap short RTTM boundary-lag runs inside one continuous sentence span (no internal
/// sentence-ending punctuation and no pause >= 0.35s) to the dominant speaker of the span,
/// while still preserving genuine mid-sentence interruptions where two speakers each hold
/// a substantial contiguous run (>= 1.2s and >= 3 words).
fn smooth_sentence_span_speakers(span: &mut [Word]) {
    if span.len() < 2 {
        return;
    }
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    for w in span.iter() {
        if let Some(ref spk) = w.speaker {
            let weight = (w.end - w.start).max(0.05);
            *totals.entry(spk.clone()).or_insert(0.0) += weight;
        }
    }
    if totals.len() <= 1 {
        return;
    }

    // Build contiguous speaker runs (start_idx, end_idx, spk, dur_secs, word_count).
    let mut runs: Vec<(usize, usize, Option<String>, f64)> = Vec::new();
    let mut i = 0usize;
    while i < span.len() {
        let spk = span[i].speaker.clone();
        let mut j = i + 1;
        let mut dur = (span[i].end - span[i].start).max(0.05);
        while j < span.len() && span[j].speaker == spk {
            dur += (span[j].end - span[j].start).max(0.05);
            j += 1;
        }
        runs.push((i, j, spk, dur));
        i = j;
    }

    let substantial_speakers: std::collections::HashSet<&str> = runs
        .iter()
        .filter_map(|(s, e, spk, dur)| {
            if *dur >= 1.2 && (e - s) >= 3 {
                spk.as_deref()
            } else {
                None
            }
        })
        .collect();

    if substantial_speakers.len() < 2 {
        if let Some((dom_spk, _)) = totals
            .into_iter()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        {
            for w in span.iter_mut() {
                w.speaker = Some(dom_spk.clone());
            }
        }
        return;
    }

    // Genuine long mid-sentence interruption: still absorb tiny boundary-lag runs at the edges.
    if let Some(&(s, e, _, dur)) = runs.first() {
        if dur < 0.8 || (e - s) < 3 {
            if let Some(next_spk) = runs.get(1).and_then(|r| r.2.clone()) {
                for w in &mut span[s..e] {
                    w.speaker = Some(next_spk.clone());
                }
            }
        }
    }
    if let Some(&(s, e, _, dur)) = runs.last() {
        if dur < 0.8 || (e - s) < 3 {
            if let Some(prev_spk) = runs
                .len()
                .checked_sub(2)
                .and_then(|idx| runs.get(idx))
                .and_then(|r| r.2.clone())
            {
                for w in &mut span[s..e] {
                    w.speaker = Some(prev_spk.clone());
                }
            }
        }
    }
}

fn strip_trailing_closers(s: &str) -> &str {
    s.trim_end().trim_end_matches(|c| {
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
    })
}

fn is_abbreviation(token: &str) -> bool {
    let low = token
        .trim_start_matches(['"', '\'', '“', '‘', '«', '‹', '(', '[', '{'])
        .to_ascii_lowercase();
    if low.len() == 2 && low.as_bytes()[0].is_ascii_alphabetic() && low.as_bytes()[1] == b'.' {
        return true;
    }
    matches!(
        low.as_str(),
        "mm."
            | "mme."
            | "mmes."
            | "mlle."
            | "mlles."
            | "mr."
            | "mrs."
            | "ms."
            | "dr."
            | "drs."
            | "prof."
            | "st."
            | "ste."
            | "sr."
            | "jr."
            | "vs."
            | "etc."
            | "fig."
            | "no."
            | "nos."
            | "vol."
            | "pp."
            | "e.g."
            | "i.e."
            | "u.s."
            | "u.k."
            | "a.m."
            | "p.m."
            | "sgt."
            | "lt."
            | "capt."
            | "col."
            | "gen."
            | "rev."
            | "hon."
            | "inc."
            | "ltd."
            | "co."
            | "corp."
            | "dept."
            | "est."
            | "jan."
            | "feb."
            | "mar."
            | "apr."
            | "aug."
            | "sep."
            | "sept."
            | "oct."
            | "nov."
            | "dec."
            | "av."
            | "bd."
            | "ch."
            | "cf."
            | "ed."
    )
}

pub(crate) fn word_ends_question(text: &str) -> bool {
    let trimmed = strip_trailing_closers(text);
    trimmed.ends_with(['?', '？', '؟', '՞'])
}

pub(crate) fn word_ends_sentence(text: &str) -> bool {
    let trimmed = strip_trailing_closers(text);
    if trimmed.is_empty() || trimmed.ends_with('…') || trimmed.ends_with("..") {
        return false;
    }
    if word_ends_question(trimmed) {
        return true;
    }
    if trimmed.ends_with([
        '!', '！', '。', '۔', '।', '॥', '።', '៕', '။', '։', '՜', '།', '༎',
    ]) {
        return true;
    }
    if trimmed.ends_with('.') {
        let last_tok = trimmed.split_whitespace().last().unwrap_or(trimmed);
        return !is_abbreviation(last_tok);
    }
    false
}

fn speaker_tag(raw: &str, speaker_map: &mut HashMap<String, usize>) -> String {
    let next_id = speaker_map.len() + 1;
    let id = *speaker_map.entry(raw.to_string()).or_insert(next_id);
    format!("[S{id}]")
}

fn is_prefix_only_line(line: &str, speaker_labels: bool) -> bool {
    if line.is_empty() || line == "- " {
        return true;
    }
    if speaker_labels && line.ends_with("] ") {
        let (tag, body) = translate::split_speaker_label(line);
        return tag.is_some() && body.is_empty();
    }
    false
}

/// Prevent overlaps and ensure short cues remain visible when there is room,
/// without ever inverting `end < start` on tight (<50 ms) gaps.
fn enforce_cue_timing(cues: &mut [(f64, f64, String)]) {
    let n = cues.len();
    for i in 0..n {
        let next = if i + 1 < n {
            cues[i + 1].0
        } else {
            cues[i].1 + 2.0
        };
        let (s, e) = (cues[i].0, cues[i].1);
        cues[i].1 = if next > s + 0.05 {
            e.max(s + 0.7).min(next - 0.05)
        } else if next > s {
            next
        } else {
            e.max(s + 0.05)
        };
    }
}

struct BuiltCue {
    start: f64,
    end: f64,
    text: String,
    words: Vec<Word>,
    is_dashed: bool,
    label_prefix: Option<String>,
}

fn join_words(words: &[Word], label_prefix: Option<&str>) -> String {
    let mut out = String::new();
    if let Some(prefix) = label_prefix {
        out.push_str(prefix);
    }
    for (idx, w) in words.iter().enumerate() {
        if idx > 0 && w.space_before {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

/// Format `words` into at most `max_lines` lines of `<= max_chars` chars, balancing line lengths
/// for 2-line cues (preferring punctuation boundaries near midpoint). Returns `None` if it cannot fit.
fn format_words_balanced(
    words: &[Word],
    label_prefix: Option<&str>,
    max_chars: usize,
    max_lines: usize,
) -> Option<String> {
    if words.is_empty() {
        return None;
    }
    let flat = join_words(words, label_prefix);
    if flat.chars().count() <= max_chars {
        return Some(flat);
    }
    if max_lines <= 1 || words.len() < 2 {
        return None;
    }
    if max_lines == 2 {
        let mut best: Option<(i64, String)> = None;
        for split_at in 1..words.len() {
            let l1 = join_words(&words[..split_at], label_prefix);
            let l2 = join_words(&words[split_at..], None);
            let n1 = l1.chars().count();
            let n2 = l2.chars().count();
            if n1 <= max_chars && n2 <= max_chars {
                let mut score = (n1 as i64 - n2 as i64).abs();
                let prev_t = strip_trailing_closers(&words[split_at - 1].text);
                if prev_t.ends_with([',', ';', ':', '.', '!', '?', '、', '。', '，', '！', '？'])
                {
                    score -= 4;
                }
                if best.as_ref().is_none_or(|(bs, _)| score < *bs) {
                    best = Some((score, format!("{l1}\n{l2}")));
                }
            }
        }
        return best.map(|(_, s)| s);
    }

    // General fallback for max_lines >= 3.
    let mut lines: Vec<String> = Vec::new();
    let mut cur = label_prefix.unwrap_or_default().to_string();
    for (idx, w) in words.iter().enumerate() {
        let sep = if idx == 0 || cur.is_empty() || !w.space_before {
            ""
        } else {
            " "
        };
        if !cur.is_empty()
            && cur != label_prefix.unwrap_or_default()
            && cur.chars().count() + sep.len() + w.text.chars().count() > max_chars
        {
            lines.push(std::mem::take(&mut cur));
            if lines.len() >= max_lines {
                return None;
            }
            cur.push_str(&w.text);
        } else {
            cur.push_str(sep);
            cur.push_str(&w.text);
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    if lines.len() <= max_lines && lines.iter().all(|l| l.chars().count() <= max_chars) {
        Some(lines.join("\n"))
    } else {
        None
    }
}

/// Absorb tiny trailing sentence-ending orphan cues (e.g. standalone `"vous."`, `"pas."`, `"moi ?"`)
/// into the preceding mid-sentence cue using balanced line wrapping + small widow tolerance, or
/// rebalance the split evenly across both cues when the full sentence is too long for one cue.
fn absorb_and_rebalance_orphan_tails(built: &mut Vec<BuiltCue>, opts: CueOptions) {
    let max_lines = opts.max_lines.max(1);
    let max_chars = opts.max_chars.max(1);
    let mut i = 0usize;
    while i + 1 < built.len() {
        let eligible = {
            let prev = &built[i];
            let next = &built[i + 1];
            if prev.is_dashed
                || next.is_dashed
                || prev.words.is_empty()
                || next.words.is_empty()
                || prev.label_prefix != next.label_prefix
            {
                false
            } else {
                let prev_last = prev.words.last().unwrap();
                let next_first = next.words.first().unwrap();
                let next_last = next.words.last().unwrap();
                let same_spk = prev_last.speaker.is_none()
                    || next_first.speaker.is_none()
                    || prev_last.speaker == next_first.speaker;
                let gap = (next.start - prev.end).max(0.0);
                let next_flat = join_words(&next.words, None);
                let spaceless = no_space_script(&next_flat);
                let next_chars = next_flat.chars().count();
                let is_orphan_tail = if spaceless {
                    next_chars <= (max_chars / 2).max(6)
                } else {
                    next.words.len() <= 2 && next_chars <= (max_chars / 2).max(16)
                };
                same_spk
                    && gap <= opts.gap
                    && !word_ends_sentence(&prev_last.text)
                    && word_ends_sentence(&next_last.text)
                    && is_orphan_tail
            }
        };

        if !eligible {
            i += 1;
            continue;
        }

        let label = built[i].label_prefix.clone();
        let mut combined_words = built[i].words.clone();
        combined_words.extend(built[i + 1].words.iter().cloned());
        let combined_dur = built[i + 1].end - built[i].start;
        let combined_flat = join_words(&combined_words, None);
        let spaceless = no_space_script(&combined_flat);
        let slack = (max_chars / 6).min(if spaceless { 3 } else { 6 });

        // 1) Try merging the orphan tail into the previous cue with balanced wrapping.
        if combined_dur <= opts.max_secs + 0.75 {
            let merged_text =
                format_words_balanced(&combined_words, label.as_deref(), max_chars, max_lines)
                    .or_else(|| {
                        format_words_balanced(
                            &combined_words,
                            label.as_deref(),
                            max_chars + slack,
                            max_lines,
                        )
                    });
            if let Some(text) = merged_text {
                built[i].end = built[i + 1].end;
                built[i].text = text;
                built[i].words = combined_words;
                built.remove(i + 1);
                i += 1;
                continue;
            }
        }

        // 2) Too long for one cue: rebalance the split point so the second cue isn't a 1-2 word orphan.
        let mut best_split: Option<(i64, usize, String, String)> = None;
        for split_at in 1..combined_words.len() {
            let left_w = &combined_words[..split_at];
            let right_w = &combined_words[split_at..];
            let left_dur = left_w.last().unwrap().end - left_w[0].start;
            let right_dur = right_w.last().unwrap().end - right_w[0].start;
            if left_dur > opts.max_secs || right_dur > opts.max_secs {
                continue;
            }
            let right_flat = join_words(right_w, None);
            let right_chars = right_flat.chars().count();
            let right_substantial = if spaceless {
                right_chars >= 6
            } else {
                right_w.len() >= 3 || right_chars >= 14
            };
            if !right_substantial {
                continue;
            }
            let (Some(lt), Some(rt)) = (
                format_words_balanced(left_w, label.as_deref(), max_chars, max_lines),
                format_words_balanced(right_w, label.as_deref(), max_chars, max_lines),
            ) else {
                continue;
            };
            let left_chars = join_words(left_w, None).chars().count();
            let mut score = (left_chars as i64 - right_chars as i64).abs();
            let prev_t = strip_trailing_closers(&left_w.last().unwrap().text);
            if prev_t.ends_with([',', ';', ':', '、', '，']) {
                score -= 8;
            }
            if best_split.as_ref().is_none_or(|(bs, _, _, _)| score < *bs) {
                best_split = Some((score, split_at, lt, rt));
            }
        }
        if let Some((_, split_at, lt, rt)) = best_split {
            let right_words = combined_words.split_off(split_at);
            let left_words = combined_words;
            built[i].end = left_words.last().unwrap().end;
            built[i].text = lt;
            built[i].words = left_words;
            built[i + 1].start = right_words[0].start;
            built[i + 1].end = right_words.last().unwrap().end;
            built[i + 1].text = rt;
            built[i + 1].words = right_words;
        }
        i += 1;
    }
}

/// The single known speaker of a cue's words, or `None` when unknown or mixed.
fn cue_speaker(words: &[Word]) -> Option<&str> {
    let mut found: Option<&str> = None;
    for w in words {
        if let Some(spk) = w.speaker.as_deref() {
            match found {
                None => found = Some(spk),
                Some(f) if f != spk => return None,
                Some(_) => {}
            }
        }
    }
    found
}

/// True when a cue's last word closes an utterance (sentence end or an interruption mark).
fn ends_utterance(words: &[Word]) -> bool {
    let Some(last) = words.last() else {
        return false;
    };
    let t = strip_trailing_closers(&last.text);
    word_ends_sentence(&last.text)
        || t.ends_with('…')
        || t.ends_with("..")
        || t.ends_with('—')
        || t.ends_with('-')
}

/// Merge a short line from one speaker and the reply from the next speaker into one dialogue
/// cue (`- line one` / `- line two`), the usual subtitle style for a quick exchange. Applies only
/// when diarization gave both cues a single, different speaker, each line is a complete utterance
/// that fits on one line, the pause between them is at most `DIALOGUE_MAX_GAP_SECS`, and the
/// combined cue stays readable in time. The first cue must not continue a sentence from before.
fn merge_dialogue_turns(built: &mut Vec<BuiltCue>, opts: CueOptions) {
    if !opts.speaker_dashes || opts.speaker_labels || opts.max_lines < 2 {
        return;
    }
    let max_chars = opts.max_chars.max(1);
    let max_span = (opts.max_secs * 1.5).min(7.0).max(opts.max_secs);
    let mut i = 0usize;
    while i + 1 < built.len() {
        let merged_text = {
            let prev = &built[i];
            let next = &built[i + 1];
            let speakers_differ = match (cue_speaker(&prev.words), cue_speaker(&next.words)) {
                (Some(a), Some(b)) => a != b,
                _ => false,
            };
            let continues_earlier = i > 0 && {
                let before = &built[i - 1];
                let same_spk = matches!(
                    (cue_speaker(&before.words), cue_speaker(&prev.words)),
                    (Some(a), Some(b)) if a == b
                );
                same_spk && prev.start - before.end <= opts.gap && !ends_utterance(&before.words)
            };
            let line1 = format!("- {}", join_words(&prev.words, None));
            let line2 = format!("- {}", join_words(&next.words, None));
            let eligible = speakers_differ
                && !prev.is_dashed
                && !next.is_dashed
                && prev.label_prefix.is_none()
                && next.label_prefix.is_none()
                && !continues_earlier
                && ends_utterance(&prev.words)
                && ends_utterance(&next.words)
                && next.start - prev.end <= DIALOGUE_MAX_GAP_SECS
                && next.end - prev.start <= max_span
                && line1.chars().count() <= max_chars
                && line2.chars().count() <= max_chars;
            eligible.then(|| format!("{line1}\n{line2}"))
        };
        if let Some(text) = merged_text {
            let next = built.remove(i + 1);
            let cur = &mut built[i];
            cur.end = next.end;
            cur.text = text;
            cur.words.extend(next.words);
            cur.is_dashed = true;
        }
        i += 1;
    }
}

/// Group words into subtitles with sentence-end, pause, and speaker-turn separation.
/// When `speaker_labels` is true, prefixes each speaker's cue with `[S1] `, `[S2] `, ...
/// using `speaker_map` so Pass 1 and Pass 2 share consistent speaker numbering.
pub fn build_cues_with_turns(
    words: &[Word],
    opts: CueOptions,
    speaker_map: &mut HashMap<String, usize>,
) -> Vec<(f64, f64, String)> {
    let max_lines = opts.max_lines.max(1);
    let max_chars = opts.max_chars.max(1);
    let mut built: Vec<BuiltCue> = Vec::new();
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    let mut cue_words: Vec<Word> = Vec::new();
    let mut cue_label_prefix: Option<String> = None;
    let mut first: Option<f64> = None;
    let mut last = 0.0f64;
    let mut prev_text = String::new();
    let mut prev_speaker: Option<String> = None;
    let mut cue_is_dashed = false;
    let mut cue_started_mid_sentence = false;

    let flush = |built: &mut Vec<BuiltCue>,
                 lines: &mut Vec<String>,
                 line: &mut String,
                 cue_words: &mut Vec<Word>,
                 cue_label_prefix: &mut Option<String>,
                 first: &mut Option<f64>,
                 last: f64,
                 cue_is_dashed: &mut bool| {
        if !line.is_empty() {
            lines.push(std::mem::take(line));
        }
        if let Some(s) = first.take() {
            let text = lines.join("\n");
            if !text.trim().is_empty() {
                built.push(BuiltCue {
                    start: s,
                    end: last,
                    text,
                    words: std::mem::take(cue_words),
                    is_dashed: *cue_is_dashed,
                    label_prefix: cue_label_prefix.take(),
                });
            }
        }
        lines.clear();
        cue_words.clear();
        *cue_label_prefix = None;
        *cue_is_dashed = false;
    };

    let init_label_prefix = |w: &Word,
                             line: &mut String,
                             cue_label_prefix: &mut Option<String>,
                             speaker_map: &mut HashMap<String, usize>| {
        if opts.speaker_labels {
            if let Some(ref spk) = w.speaker {
                if translate::split_speaker_label(&w.text).0.is_none() {
                    let tag = format!("{} ", speaker_tag(spk, speaker_map));
                    line.push_str(&tag);
                    *cue_label_prefix = Some(tag);
                }
            }
        }
    };

    for w in words {
        if let Some(s) = first {
            let pause = (w.start - last).max(0.0);
            let prev_ended_sentence = word_ends_sentence(&prev_text);
            let prev_ended_question = word_ends_question(&prev_text);
            let prev_ended_interruption = {
                let t = strip_trailing_closers(&prev_text);
                t.ends_with('…') || t.ends_with("..") || t.ends_with('—') || t.ends_with('-')
            };
            let speaker_changed =
                prev_speaker.is_some() && w.speaker.is_some() && prev_speaker != w.speaker;
            let same_known_speaker =
                prev_speaker.is_some() && w.speaker.is_some() && prev_speaker == w.speaker;
            let at_turn_boundary = prev_ended_sentence || prev_ended_interruption || pause >= 0.15;
            let valid_speaker_turn = speaker_changed && at_turn_boundary;
            let rapid_qa = prev_ended_question && !same_known_speaker;

            if pause > opts.gap
                || w.end - s > opts.max_secs
                || (prev_ended_sentence && pause >= opts.turn_gap)
                || (prev_ended_sentence && lines.len() + 1 >= max_lines)
                || (valid_speaker_turn
                    && (pause >= opts.turn_gap
                        || lines.len() + 1 >= max_lines
                        || !opts.speaker_dashes
                        || opts.speaker_labels))
            {
                flush(
                    &mut built,
                    &mut lines,
                    &mut line,
                    &mut cue_words,
                    &mut cue_label_prefix,
                    &mut first,
                    last,
                    &mut cue_is_dashed,
                );
            } else if (valid_speaker_turn || rapid_qa) && lines.len() + 1 < max_lines {
                if opts.speaker_dashes && !opts.speaker_labels && !cue_started_mid_sentence {
                    if !cue_is_dashed
                        && lines.is_empty()
                        && !line.starts_with("- ")
                        && line.chars().count() + 2 <= max_chars
                    {
                        line.insert_str(0, "- ");
                        lines.push(std::mem::take(&mut line));
                        line.push_str("- ");
                        cue_is_dashed = true;
                    } else if cue_is_dashed {
                        lines.push(std::mem::take(&mut line));
                        line.push_str("- ");
                    } else {
                        flush(
                            &mut built,
                            &mut lines,
                            &mut line,
                            &mut cue_words,
                            &mut cue_label_prefix,
                            &mut first,
                            last,
                            &mut cue_is_dashed,
                        );
                    }
                } else {
                    flush(
                        &mut built,
                        &mut lines,
                        &mut line,
                        &mut cue_words,
                        &mut cue_label_prefix,
                        &mut first,
                        last,
                        &mut cue_is_dashed,
                    );
                }
            }
        }

        if first.is_none() {
            cue_started_mid_sentence = !prev_text.is_empty()
                && !word_ends_sentence(&prev_text)
                && (w.start - last).max(0.0) <= opts.gap
                && (prev_speaker.is_none() || w.speaker.is_none() || prev_speaker == w.speaker);
            init_label_prefix(w, &mut line, &mut cue_label_prefix, speaker_map);
        }

        let prefix_only = is_prefix_only_line(&line, opts.speaker_labels);
        let sep = if prefix_only || !w.space_before {
            ""
        } else {
            " "
        };
        let cand_len = line.chars().count() + sep.len() + w.text.chars().count();
        if cand_len > max_chars && !prefix_only {
            if lines.len() + 1 >= max_lines {
                flush(
                    &mut built,
                    &mut lines,
                    &mut line,
                    &mut cue_words,
                    &mut cue_label_prefix,
                    &mut first,
                    last,
                    &mut cue_is_dashed,
                );
                cue_started_mid_sentence = !prev_text.is_empty()
                    && !word_ends_sentence(&prev_text)
                    && (w.start - last).max(0.0) <= opts.gap
                    && (prev_speaker.is_none() || w.speaker.is_none() || prev_speaker == w.speaker);
                init_label_prefix(w, &mut line, &mut cue_label_prefix, speaker_map);
            } else {
                lines.push(std::mem::take(&mut line));
            }
            line.push_str(&w.text);
        } else {
            line.push_str(sep);
            line.push_str(&w.text);
        }

        if first.is_none() {
            first = Some(w.start);
        }
        cue_words.push(w.clone());
        last = w.end;
        prev_text.clear();
        prev_text.push_str(&w.text);
        prev_speaker.clone_from(&w.speaker);
    }

    flush(
        &mut built,
        &mut lines,
        &mut line,
        &mut cue_words,
        &mut cue_label_prefix,
        &mut first,
        last,
        &mut cue_is_dashed,
    );
    absorb_and_rebalance_orphan_tails(&mut built, opts);
    merge_dialogue_turns(&mut built, opts);
    let mut cues: Vec<(f64, f64, String)> = built
        .into_iter()
        .map(|c| (c.start, c.end, c.text))
        .collect();
    enforce_cue_timing(&mut cues);
    cues
}

/// Group words into subtitles: at most `max_lines` lines of `max_chars`, split at pauses and sentence ends.
pub fn build_cues(
    words: &[Word],
    max_chars: usize,
    max_lines: usize,
    max_secs: f64,
    gap: f64,
) -> Vec<(f64, f64, String)> {
    let mut speaker_map = HashMap::new();
    build_cues_with_turns(
        words,
        CueOptions {
            max_chars,
            max_lines,
            max_secs,
            gap,
            turn_gap: 0.25,
            speaker_dashes: true,
            speaker_labels: false,
        },
        &mut speaker_map,
    )
}

/// Find leading, interior, and trailing uncovered intervals of length >= `min_gap`.
fn find_gaps(cues: &[(f64, f64, String)], total_dur: f64, min_gap: f64) -> Vec<(f64, f64)> {
    if min_gap <= 0.0 || total_dur <= 0.0 {
        return Vec::new();
    }
    if cues.is_empty() {
        return if total_dur >= 1.0 {
            vec![(0.0, total_dur)]
        } else {
            Vec::new()
        };
    }
    let mut gaps = Vec::new();
    if cues[0].0 >= min_gap {
        gaps.push((0.0, cues[0].0));
    }
    for w in cues.windows(2) {
        let gap_start = w[0].1;
        let gap_end = w[1].0;
        if gap_end - gap_start >= min_gap {
            gaps.push((gap_start, gap_end));
        }
    }
    if let Some(last) = cues.last() {
        if total_dur - last.1 >= min_gap {
            gaps.push((last.1, total_dur));
        }
    }
    gaps
}

/// Split a long gap into non-overlapping ownership windows of at most `win_secs`
/// so Whisper never drops the tail of a long silent/noisy stretch inside one call.
fn split_gap_windows(start: f64, end: f64, win_secs: f64) -> Vec<(f64, f64)> {
    let span = end - start;
    if span <= 0.0 {
        return Vec::new();
    }
    let n = (span / win_secs).ceil().max(1.0) as usize;
    let step = span / n as f64;
    (0..n)
        .map(|i| {
            let s = start + (i as f64) * step;
            let e = if i + 1 == n {
                end
            } else {
                start + ((i + 1) as f64) * step
            };
            (s, e)
        })
        .collect()
}

fn slice_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Gently lift quiet audio slices using soft `tanh` limiting to avoid harsh clipping on SFX spikes.
fn boost_slice(samples: &[f32], rms: f32, target_rms: f32, max_gain: f32) -> Vec<f32> {
    if rms <= 0.0 || rms >= target_rms {
        return samples.to_vec();
    }
    let gain = (target_rms / rms).min(max_gain);
    samples.iter().map(|&x| (x * gain).tanh()).collect()
}

/// Catch obvious non-speech music tags, known Whisper broadcast/caption-credit boilerplate,
/// or runaway single-token/word loops.
fn is_likely_hallucination(text: &str) -> bool {
    let flat: String = text.lines().map(str::trim).collect::<Vec<_>>().join(" ");
    let trimmed = flat.trim();
    if trimmed.is_empty() {
        return true;
    }
    let stripped_music = trimmed
        .chars()
        .all(|c| c.is_whitespace() || matches!(c, '♪' | '♫' | '♩' | '♬' | '.' | '…' | '-' | '—'));
    if stripped_music {
        return true;
    }
    let low = trimmed
        .to_lowercase()
        .replace(['’', '‘', '`'], "'")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if matches!(
        low.as_str(),
        "[music]"
            | "(music)"
            | "[音楽]"
            | "（音楽）"
            | "[applause]"
            | "(applause)"
            | "[拍手]"
            | "[silence]"
            | "(silence)"
            | "[laughter]"
            | "(laughter)"
            | "[笑]"
            | "sous-titrage"
            | "sous-titres"
            | "st' 501"
            | "st'501"
    ) {
        return true;
    }
    // Known Whisper music/silence caption-credit hallucinations across broadcast datasets.
    let known_credit = [
        "sous-titrage st'",
        "sous-titrage société",
        "sous-titrage radio-canada",
        "st' 501",
        "st'501",
        "société radio-canada",
        "amara.org",
        "sottotitoli creati dalla comunità",
        "untertitel der amara",
        "subtítulos realizados por la comunidad",
        "mbc 뉴스",
    ];
    if known_credit.iter().any(|pat| low.contains(pat)) {
        return true;
    }
    if (low.starts_with("subtitles by ")
        || low.starts_with("captioned by ")
        || low.starts_with("transcribed by ")
        || low.starts_with("sous-titrage "))
        && low.chars().count() <= 80
    {
        return true;
    }
    // Single repeated short substring (e.g. "ああああああああああああ" or "......")
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() >= 12 {
        for pat_len in 1..=6 {
            if chars.len() >= pat_len * 5 && chars.len().is_multiple_of(pat_len) {
                let pat = &chars[..pat_len];
                if chars.chunks(pat_len).all(|c| c == pat) {
                    return true;
                }
            }
        }
    }
    // Repeated identical word dominating a cue (e.g. "no no no no no no")
    let words: Vec<&str> = low.split_whitespace().collect();
    if words.len() >= 6 {
        let first = words[0];
        let same = words.iter().filter(|&&w| w == first).count();
        if same * 5 >= words.len() * 4 {
            return true;
        }
    }
    false
}

/// Decide whether a Whisper segment is a music/silence hallucination using text patterns,
/// Whisper's `no_speech_probability`, stretched token timing, and optional RTTM VAD overlap.
fn is_hallucinated_segment(
    text: &str,
    dur_secs: f64,
    no_speech_prob: f32,
    max_token_dur: f64,
    has_diar_overlap: Option<bool>,
) -> bool {
    if is_likely_hallucination(text) {
        return true;
    }
    // Whisper itself is >= 90% sure there is no speech (e.g., pure instrumental music).
    if no_speech_prob >= 0.90 {
        return true;
    }
    // Both RTTM neural VAD (no speech within +-1.5s) and Whisper agree this is likely non-speech.
    if has_diar_overlap == Some(false) && no_speech_prob >= 0.65 {
        return true;
    }
    let visible_chars = text.chars().filter(|c| !c.is_whitespace()).count();
    if visible_chars == 0 {
        return true;
    }
    // Language-agnostic stretched-segment check: Whisper DTW on music stretches a few tokens
    // across 10–30 seconds (e.g., 1 word lasting 8–14s, < 1.6 chars/s).
    if max_token_dur >= 8.0 && visible_chars <= 30 {
        return true;
    }
    let min_cps = if no_space_script(text) { 0.8 } else { 1.6 };
    let cps = visible_chars as f64 / dur_secs.max(0.01);
    dur_secs >= 8.0
        && cps < min_cps
        && (no_speech_prob >= 0.45 || max_token_dur >= 5.0 || has_diar_overlap == Some(false))
}

fn seg_overlaps_speech(seg_t0: f64, seg_t1: f64, speech: &[(f64, f64)]) -> bool {
    let lo = (seg_t0 - 1.5).max(0.0);
    let hi = seg_t1 + 1.5;
    speech.iter().any(|(ss, se)| *se > lo && *ss < hi)
}

fn extract_tokens_filtered(
    state: &whisper_rs::WhisperState,
    time_offset: f64,
    speech: Option<&[(f64, f64)]>,
) -> Vec<(String, i64, i64)> {
    let mut tokens = Vec::new();
    for seg in state.as_iter() {
        let seg_text = seg
            .to_str_lossy()
            .map(|s| s.into_owned())
            .unwrap_or_default();
        let seg_t0 = seg.start_timestamp().max(0) as f64 / 100.0;
        let seg_t1 = seg.end_timestamp().max(seg.start_timestamp().max(0)) as f64 / 100.0;
        let seg_dur = (seg_t1 - seg_t0).max(0.0);
        let no_speech = seg.no_speech_probability();

        let mut seg_tokens = Vec::new();
        let mut max_tok_dur = 0.0f64;
        for i in 0..seg.n_tokens() {
            if let Some(t) = seg.get_token(i) {
                let d = t.token_data();
                let txt = t.to_str_lossy().map(|s| s.into_owned()).unwrap_or_default();
                if !txt.starts_with("[_") && !txt.starts_with("<|") && !txt.trim().is_empty() {
                    let td = ((d.t1.max(d.t0) - d.t0.max(0)) as f64 / 100.0).max(0.0);
                    if td > max_tok_dur {
                        max_tok_dur = td;
                    }
                }
                seg_tokens.push((txt, d.t0, d.t1));
            }
        }

        let diar_ov = speech
            .map(|segs| seg_overlaps_speech(seg_t0 + time_offset, seg_t1 + time_offset, segs));
        if is_hallucinated_segment(&seg_text, seg_dur, no_speech, max_tok_dur, diar_ov) {
            continue;
        }
        tokens.extend(seg_tokens);
    }
    tokens
}

fn make_whisper_params<'a, 'b>(
    lang: &'a str,
    translate: bool,
    n_threads: i32,
    beam_size: i32,
    no_speech_thold: f32,
    logprob_thold: f32,
    entropy_thold: f32,
) -> FullParams<'a, 'b> {
    let strategy = if beam_size > 1 {
        SamplingStrategy::BeamSearch {
            beam_size,
            patience: -1.0,
        }
    } else {
        SamplingStrategy::Greedy { best_of: 1 }
    };
    let mut p = FullParams::new(strategy);
    p.set_language(Some(lang));
    p.set_translate(translate);
    p.set_token_timestamps(true);
    p.set_no_context(true); // avoids the repeated-line loops Whisper can fall into on long films
    p.set_n_threads(n_threads);
    p.set_temperature(0.0);
    p.set_temperature_inc(0.2);
    p.set_no_speech_thold(no_speech_thold);
    p.set_logprob_thold(logprob_thold);
    p.set_entropy_thold(entropy_thold);
    p.set_suppress_blank(true);
    p.set_print_progress(false);
    p.set_print_realtime(false);
    p.set_print_timestamps(false);
    p.set_print_special(false);
    p
}

/// Compute Pass 2 rescue windows inside `(gap_start, gap_end)`.
/// When speech intervals (RTTM diarization and/or Silero VAD) are available, restricts rescue to
/// speech regions (padded by `+-0.5s`, merged across `<= 2.0s` pauses) so Pass 2 skips pure-music
/// stretches and feeds Whisper clean speech onsets rather than 10s of leading music.
fn rescue_windows_for_gap(
    gap_start: f64,
    gap_end: f64,
    speech: Option<&[(f64, f64)]>,
) -> Vec<(f64, f64)> {
    let Some(segs) = speech.filter(|s| !s.is_empty()) else {
        return split_gap_windows(gap_start, gap_end, RESCUE_WINDOW_SECS);
    };
    let merged = merge_intervals(segs, 2.0);
    let mut windows = Vec::new();
    for (ss, se) in merged {
        let sub_s = (ss - 0.5).max(gap_start);
        let sub_e = (se + 0.5).min(gap_end);
        if sub_e - sub_s >= 0.4 {
            windows.extend(split_gap_windows(sub_s, sub_e, RESCUE_WINDOW_SECS));
        }
    }
    windows
}

/// Re-transcribe suspiciously long uncovered gaps using recall-biased beam search
/// and gentle RMS gain lift on the already-decoded PCM buffer (reuses the loaded Whisper state).
fn rescue_missing_gaps(
    state: &mut whisper_rs::WhisperState,
    audio: &[f32],
    cues: &[(f64, f64, String)],
    cfg: &RescueConfig<'_>,
    speaker_map: &mut HashMap<String, usize>,
) -> (Vec<(f64, f64, String)>, usize, usize) {
    let dur = audio.len() as f64 / SAMPLE_RATE as f64;
    let gaps = find_gaps(cues, dur, cfg.min_gap);
    if gaps.is_empty() {
        return (Vec::new(), 0, 0);
    }

    let mut rescued_cues = Vec::new();
    let mut gaps_checked = 0usize;
    for &(gap_start, gap_end) in &gaps {
        let windows = rescue_windows_for_gap(gap_start, gap_end, cfg.speech);
        let win_count = windows.len();
        if win_count == 0 {
            continue;
        }
        let mut gap_words: Vec<Word> = Vec::new();
        let mut had_sound = false;

        for (wi, (win_s, win_e)) in windows.into_iter().enumerate() {
            let pad = if cfg.speech.is_some() {
                0.25
            } else {
                RESCUE_PAD_SECS
            };
            let audio_s = (win_s - pad).max(0.0);
            let audio_e = (win_e + pad).min(dur);
            let s_idx = (audio_s * SAMPLE_RATE as f64).floor() as usize;
            let e_idx = ((audio_e * SAMPLE_RATE as f64).ceil() as usize).min(audio.len());
            if e_idx <= s_idx + (SAMPLE_RATE / 10) {
                continue;
            }
            let raw_slice = &audio[s_idx..e_idx];
            let rms = slice_rms(raw_slice);
            if rms < RESCUE_SILENCE_RMS {
                continue; // genuinely dead silence; avoid inventing subtitles
            }
            had_sound = true;
            let chunk = boost_slice(raw_slice, rms, RESCUE_TARGET_RMS, RESCUE_MAX_GAIN);
            if debug_wav_enabled() {
                let dbg_path = format!("debug_gap_{:.0}s.wav", audio_s);
                let _ = write_wav_mono(Path::new(&dbg_path), &chunk, SAMPLE_RATE as u32);
            }
            let mut p = make_whisper_params(
                cfg.lang,
                cfg.translate,
                cfg.n_threads,
                5,    // beam search for stronger recall on hard/noisy dialogue
                0.95, // aggressively avoid dropping music/SFX-backed speech
                -2.0, // accept lower-confidence utterances
                2.8,  // tolerate slightly noisier entropy before aborting
            );
            // No temperature fallback here: on boosted, music-backed audio the sampled retries
            // are where Whisper makes up words. Beam search alone gives the recall boost.
            p.set_temperature_inc(0.0);
            if state.full(p, &chunk).is_err() {
                continue;
            }
            let tokens = extract_tokens_filtered(state, audio_s, cfg.speech);
            let hi_bound = if wi + 1 == win_count {
                win_e + 0.01
            } else {
                win_e
            };
            for mut w in merge_split_numbers(tokens_to_words(&tokens)) {
                w.start += audio_s;
                w.end += audio_s;
                let mid = 0.5 * (w.start + w.end);
                if mid >= win_s && mid < hi_bound {
                    gap_words.push(w);
                }
            }
        }

        if had_sound {
            gaps_checked += 1;
        }
        if gap_words.is_empty() {
            continue;
        }
        gap_words.sort_by(|a, b| a.start.total_cmp(&b.start));
        gap_words = merge_split_numbers(gap_words);
        if let Some(speech) = cfg.speech {
            gap_words = drop_words_outside_speech(gap_words, speech).0;
            if gap_words.is_empty() {
                continue;
            }
        }
        if let Some(segs) = cfg.diar_segs {
            tighten_words_with_rttm(&mut gap_words, segs);
            assign_speakers(&mut gap_words, segs);
        } else {
            tighten_words_with_audio_rms(&mut gap_words, audio);
        }
        for (s, e, text) in build_cues_with_turns(&gap_words, cfg.cue_opts, speaker_map) {
            let cs = s.max(gap_start);
            let ce = e.min(gap_end);
            if ce > cs + 0.05 && !is_likely_hallucination(&text) {
                rescued_cues.push((cs, ce, text));
            }
        }
    }

    (rescued_cues, gaps_checked, gaps.len())
}

pub fn ts(t: f64) -> String {
    let ms = (t.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02},{:03}",
        ms / 3_600_000,
        ms / 60_000 % 60,
        ms / 1000 % 60,
        ms % 1000
    )
}

fn main() {
    let main_t0 = Instant::now();
    let launch_overhead = read_launch_overhead();
    let a = Args::parse();
    let result = if a.prepare {
        prepare(&a) // also covers `--prepare --diarize-only` (diarization setup only)
    } else if a.diarize_only {
        diarize_only(&a)
    } else {
        run(&a, launch_overhead, main_t0)
    };
    if let Err(e) = result {
        let total = launch_overhead.unwrap_or(0.0) + main_t0.elapsed().as_secs_f64();
        eprintln!("subs-rs: {e} (after {})", fmt_dur(total));
        std::process::exit(1);
    }
}

fn format_srt(cues: &[(f64, f64, String)]) -> String {
    let mut srt = String::new();
    for (i, (s, e, text)) in cues.iter().enumerate() {
        srt.push_str(&format!(
            "{}\n{} --> {}\n{}\n\n",
            i + 1,
            ts(*s),
            ts(*e),
            text
        ));
    }
    srt
}

fn default_output_path(
    media: &Path,
    whisper_translate: bool,
    target_code: Option<&str>,
) -> PathBuf {
    let parent = media.parent().unwrap_or_else(|| Path::new(""));
    let stem = media
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let base_stem = if media
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"))
    {
        match stem.rsplit_once('.') {
            Some((prefix, ext))
                if !prefix.is_empty()
                    && matches!(ext.len(), 2..=5)
                    && ext.chars().all(|c| c.is_ascii_alphabetic() || c == '-') =>
            {
                prefix
            }
            _ => stem,
        }
    } else {
        stem
    };
    let name = if let Some(code) = target_code {
        format!("{base_stem}.{code}.srt")
    } else if whisper_translate {
        format!("{base_stem}.en.srt")
    } else {
        format!("{base_stem}.srt")
    };
    if parent.as_os_str().is_empty() {
        PathBuf::from(name)
    } else {
        parent.join(name)
    }
}

fn run(a: &Args, launch_overhead: Option<f64>, main_t0: Instant) -> Result<(), String> {
    let media = a.media.as_deref().ok_or("missing <MEDIA> argument")?;
    if !media.is_file() {
        return Err(format!("not found: {}", media.display()));
    }
    let is_srt_input = media
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"));
    let target = a.to.as_deref().map(translate::parse_lang);
    let max_lines = a.max_lines.max(1);
    let max_secs = if a.max_secs.is_finite() && a.max_secs > 0.0 {
        a.max_secs
    } else {
        4.5
    };
    let cue_gap = a.cue_gap.max(0.0);
    let turn_gap = a.turn_gap.max(0.0);
    let target_max_chars = target
        .as_ref()
        .map(|(code, _)| resolve_target_max_chars(a.max_chars, code));

    if is_srt_input && target.is_none() {
        return Err(
            "input is already an .srt file; pass --to <lang> (e.g. --to ja) to translate it".into(),
        );
    }

    let range = resolve_time_range(a.start.as_deref(), a.duration.as_deref(), a.end.as_deref())?;

    // --diarize: produce <media>.rttm first (bootstrapping the Python environment on first use).
    let auto_rttm: Option<PathBuf> = if a.diarize {
        if is_srt_input {
            return Err("--diarize needs a video or audio file, not an .srt".into());
        }
        let rttm = media.with_extension("rttm");
        eprintln!(
            "Diarizing speakers ({}) -> {} ...",
            a.diarize_backend,
            rttm.display()
        );
        diarize::run(&diarize_opts(a, media, &rttm, range))?;
        Some(rttm)
    } else {
        None
    };

    // Validate external RTTM diarization file early before spending time decoding audio or loading Whisper.
    let diar_segs: Option<Vec<(f64, f64, String)>> =
        if let Some(rttm_path) = a.diarize_rttm.as_ref().or(auto_rttm.as_ref()) {
            let content = std::fs::read_to_string(rttm_path).map_err(|e| {
                format!(
                    "could not read diarization RTTM {}: {e}",
                    rttm_path.display()
                )
            })?;
            let segs = parse_rttm(&content);
            if segs.is_empty() {
                return Err(format!(
                    "diarization RTTM {} contained no valid SPEAKER segments",
                    rttm_path.display()
                ));
            }
            eprintln!(
                "Loaded {} speaker segments from {}",
                segs.len(),
                rttm_path.display()
            );
            Some(segs)
        } else {
            None
        };

    let mut steps: Vec<TimedStep> = Vec::new();
    if let Some(secs) = launch_overhead.filter(|&s| s >= 0.05) {
        steps.push(TimedStep {
            name: "Container launch",
            secs,
            detail: "GPU wake + distrobox".into(),
        });
    }

    let (mut cues, detected_lang, timing_summary) = if is_srt_input {
        let t_read = Instant::now();
        eprintln!("Reading subtitles from {} ...", media.display());
        let raw = std::fs::read_to_string(media)
            .map_err(|e| format!("could not read {}: {e}", media.display()))?;
        let parsed = translate::parse_srt(&raw)?;
        let total_cues = parsed.len();
        let cues = filter_cues_by_range(parsed, range);
        let read_secs = t_read.elapsed().as_secs_f64();
        let detail = if range.is_active() {
            eprintln!(
                "  Selected {} / {} cues in {} ({})",
                cues.len(),
                total_cues,
                fmt_dur(read_secs),
                range.fmt_window()
            );
            format!("{}/{} cues", cues.len(), total_cues)
        } else {
            eprintln!("  Loaded {} cues in {}", cues.len(), fmt_dur(read_secs));
            format!("{} cues", cues.len())
        };
        steps.push(TimedStep {
            name: "Reading SRT",
            secs: read_secs,
            detail,
        });
        let src = if a.lang != "auto" {
            Some(a.lang.clone())
        } else {
            None
        };
        (cues, src, None)
    } else {
        let ffmpeg = require_ffmpeg(a)?;
        let t_fetch = Instant::now();
        let mut fetched = models::ensure_model(Path::new(&a.model), offline(a))?;
        if !a.no_vad {
            let vad_path = a.vad_model.clone().unwrap_or_else(default_vad_model);
            match models::ensure_model(Path::new(&vad_path), offline(a)) {
                Ok(got) => fetched |= got,
                Err(e) if a.vad_model.is_some() => return Err(e),
                Err(e) => eprintln!("  Note: running without VAD speech gating: {e}"),
            }
        }
        if fetched {
            steps.push(TimedStep {
                name: "Model download",
                secs: t_fetch.elapsed().as_secs_f64(),
                detail: "first run".into(),
            });
        }
        let gpu = cfg!(any(feature = "cuda", feature = "vulkan", feature = "metal")) && !a.cpu;
        let device_label = if gpu {
            if cfg!(feature = "cuda") {
                "GPU (CUDA)"
            } else if cfg!(feature = "vulkan") {
                "GPU (Vulkan)"
            } else {
                "GPU (Metal)"
            }
        } else {
            "CPU"
        };
        let model_name = Path::new(&a.model)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();

        let t_audio = Instant::now();
        if range.is_active() {
            eprintln!("Reading audio with ffmpeg ({}) ...", range.fmt_window());
        } else {
            eprintln!("Reading audio with ffmpeg ...");
        }
        let audio = load_audio(&ffmpeg, media, a.audio_stream, a.normalize_audio, range)?;
        if debug_wav_enabled() {
            let _ = write_wav_mono(Path::new("debug_pass1.wav"), &audio, SAMPLE_RATE as u32);
        }
        let audio_secs = t_audio.elapsed().as_secs_f64();
        let dur = audio.len() as f64 / SAMPLE_RATE as f64;
        eprintln!(
            "  Decoded {:.1} min of audio in {}",
            dur / 60.0,
            fmt_dur(audio_secs)
        );
        steps.push(TimedStep {
            name: "Audio decode (ffmpeg)",
            secs: audio_secs,
            detail: format!("{:.1} min audio", dur / 60.0),
        });

        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let n_threads = resolve_threads(a.threads, gpu, avail);

        // Silero VAD (CPU, a few MB) finds where people actually speak, so words Whisper places
        // over music or silence can be dropped. Runs before Whisper takes the GPU.
        let vad_speech: Option<Vec<(f64, f64)>> = if a.no_vad {
            None
        } else {
            let explicit = a.vad_model.is_some();
            let vad_path = a.vad_model.clone().unwrap_or_else(default_vad_model);
            if Path::new(&vad_path).is_file() {
                let t_vad = Instant::now();
                eprintln!("Detecting speech with Silero VAD ...");
                let speech = detect_speech_vad(&vad_path, &audio, a.vad_threshold, n_threads)?;
                let vad_secs = t_vad.elapsed().as_secs_f64();
                let speech_secs: f64 = speech.iter().map(|(s, e)| e - s).sum();
                eprintln!(
                    "  {} speech regions ({:.1} min of speech) in {}",
                    speech.len(),
                    speech_secs / 60.0,
                    fmt_dur(vad_secs)
                );
                steps.push(TimedStep {
                    name: "Speech detection (VAD)",
                    secs: vad_secs,
                    detail: format!("{} regions", speech.len()),
                });
                Some(speech)
            } else if explicit {
                return Err(format!("VAD model not found: {vad_path}"));
            } else {
                None // already reported above (--offline or download failed)
            }
        };

        // Scope Whisper state/context so GPU VRAM is freed before llama-swap loads an LLM.
        // `_vram_guard` is declared first so Rust drops `state` and `ctx` (freeing Whisper VRAM)
        // BEFORE `_vram_guard` resumes llama-swap (if --pause-llm) and releases the GPU lock.
        let llm_api_key = translate::resolve_api_key(a.llm_key.as_deref());
        let (cues, lang, vram_step, load_secs, transcribe_secs, cues_secs, rescue_info) = {
            let (_vram_guard, vram_step) = if gpu {
                let (guard, step) = gpu::acquire_for_whisper(
                    &a.llm_url,
                    llm_api_key.as_deref(),
                    !a.no_unload_llm,
                    a.pause_llm,
                );
                (Some(guard), step)
            } else {
                (None, None)
            };
            let t_load = Instant::now();
            let mut cp = WhisperContextParameters::default();
            cp.use_gpu(gpu);
            eprintln!("Loading {model_name} on the {device_label} ...");
            let ctx = WhisperContext::new_with_params(&a.model, cp)
                .map_err(|e| format!("could not load the model: {e:?}"))?;
            let mut state = ctx
                .create_state()
                .map_err(|e| format!("could not create state: {e:?}"))?;
            let load_secs = t_load.elapsed().as_secs_f64();
            eprintln!("  Loaded in {}", fmt_dur(load_secs));

            let mut p = make_whisper_params(
                &a.lang,
                a.translate,
                n_threads,
                a.beam_size,
                a.no_speech_thold.clamp(0.0, 1.0),
                a.logprob_thold,
                2.4,
            );
            let t0 = Instant::now();
            p.set_progress_callback_safe(move |pct: i32| {
                eprint!("\r  {pct:3}%  ({})   ", fmt_dur(t0.elapsed().as_secs_f64()));
            });
            eprintln!(
                "Transcribing {:.1} min of audio ({n_threads} CPU threads, no_speech_thold={:.2}, logprob_thold={:.2}) ...",
                dur / 60.0,
                a.no_speech_thold.clamp(0.0, 1.0),
                a.logprob_thold
            );
            state
                .full(p, &audio)
                .map_err(|e| format!("transcription failed: {e:?}"))?;

            let sliced_diar: Option<Vec<(f64, f64, String)>> =
                diar_segs.as_deref().and_then(|all_segs| {
                    if range.is_active() {
                        let s = slice_rttm_segments(all_segs, range.start, dur);
                        if range.start > 0.0 && s.is_empty() {
                            eprintln!(
                                "subs-rs: warning: no RTTM speaker segments overlap {}",
                                range.fmt_window()
                            );
                        }
                        Some(s)
                    } else {
                        None
                    }
                });
            let active_diar = if range.is_active() {
                sliced_diar.as_deref()
            } else {
                diar_segs.as_deref()
            };

            let speech: Option<Vec<(f64, f64)>> = if a.no_vad {
                None
            } else {
                combine_speech(active_diar, vad_speech.as_deref())
            };
            let tokens = extract_tokens_filtered(&state, 0.0, speech.as_deref());
            let transcribe_secs = t0.elapsed().as_secs_f64();
            let rtf_now = dur / transcribe_secs.max(0.001);
            eprintln!(
                "\r  100%  ({}) — {:.1}x real time",
                fmt_dur(transcribe_secs),
                rtf_now
            );
            let lang =
                whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_string);

            let t_cues = Instant::now();
            let eff_src_lang = if a.translate {
                Some("en")
            } else if a.lang != "auto" {
                Some(a.lang.as_str())
            } else {
                lang.as_deref()
            };
            let whisper_max_chars = resolve_source_max_chars(
                a.source_max_chars,
                a.max_chars,
                target.is_some(),
                eff_src_lang,
            );
            let cue_opts = CueOptions {
                max_chars: whisper_max_chars,
                max_lines,
                max_secs,
                gap: cue_gap,
                turn_gap,
                speaker_dashes: !a.no_speaker_dashes,
                speaker_labels: a.speaker_labels && diar_segs.is_some(),
            };

            let mut speaker_map: HashMap<String, usize> = HashMap::new();
            let mut words = merge_split_numbers(tokens_to_words(&tokens));
            if let Some(sp) = speech.as_deref() {
                let (kept, dropped) = drop_words_outside_speech(words, sp);
                words = kept;
                if dropped > 0 {
                    eprintln!("  Dropped {dropped} word(s) Whisper placed outside detected speech");
                }
            }
            if let Some(segs) = active_diar {
                tighten_words_with_rttm(&mut words, segs);
                assign_speakers(&mut words, segs);
            } else {
                tighten_words_with_audio_rms(&mut words, &audio);
            }
            let mut cues = build_cues_with_turns(&words, cue_opts, &mut speaker_map);
            let cues_secs = t_cues.elapsed().as_secs_f64();

            // Pass 2: rescue uncovered gaps with relaxed thresholds + beam search + soft gain lift.
            let rescue_info = if a.min_gap > 0.0 {
                let rescue_lang = if a.lang != "auto" {
                    a.lang.as_str()
                } else {
                    lang.as_deref().unwrap_or("auto")
                };
                let rescue_cfg = RescueConfig {
                    lang: rescue_lang,
                    translate: a.translate,
                    n_threads,
                    cue_opts,
                    min_gap: a.min_gap,
                    diar_segs: active_diar,
                    speech: speech.as_deref(),
                };
                let t_rescue = Instant::now();
                let (rescued, checked, total_gaps) =
                    rescue_missing_gaps(&mut state, &audio, &cues, &rescue_cfg, &mut speaker_map);
                let rescue_secs = t_rescue.elapsed().as_secs_f64();
                let rescued_count = rescued.len();
                if rescued_count > 0 {
                    cues.extend(rescued);
                    cues.sort_by(|x, y| x.0.total_cmp(&y.0).then_with(|| x.1.total_cmp(&y.1)));
                    enforce_cue_timing(&mut cues);
                }
                if total_gaps > 0 {
                    eprintln!(
                        "  Gap rescue: +{rescued_count} cues from {checked}/{total_gaps} non-silent gaps (>= {:.1}s) in {}",
                        a.min_gap,
                        fmt_dur(rescue_secs)
                    );
                }
                Some((rescue_secs, rescued_count, checked, total_gaps))
            } else {
                None
            };

            finalize_slice_cues(&mut cues, range, dur);

            let zero_hits = find_suspicious_zero_cues(&cues);
            if !zero_hits.is_empty() {
                let shown: Vec<String> = zero_hits
                    .iter()
                    .take(10)
                    .map(|(_, start, _)| ts(*start))
                    .collect();
                let extra = if zero_hits.len() > 10 {
                    format!(" ... and {} more", zero_hits.len() - 10)
                } else {
                    String::new()
                };
                eprintln!(
                    "subs-rs: warning: {} cue(s) contain standalone \"000\" / \",000\" / \".000\" (possible split number): {}{extra}",
                    zero_hits.len(),
                    shown.join(", ")
                );
            }

            (
                cues,
                lang,
                vram_step,
                load_secs,
                transcribe_secs,
                cues_secs,
                rescue_info,
            )
        };
        if let Some(st) = vram_step {
            steps.push(st);
        }
        let rtf = dur / transcribe_secs.max(0.001);
        steps.push(TimedStep {
            name: "Whisper model load",
            secs: load_secs,
            detail: format!("{model_name} on {device_label}"),
        });
        steps.push(TimedStep {
            name: "Transcribing",
            secs: transcribe_secs,
            detail: format!("{rtf:.1}x real time"),
        });
        if let Some((secs, rescued_count, checked, total_gaps)) = rescue_info {
            if total_gaps > 0 {
                steps.push(TimedStep {
                    name: "Gap rescue (Pass 2)",
                    secs,
                    detail: format!("+{rescued_count} cues, {checked}/{total_gaps} active gaps"),
                });
            }
        }
        steps.push(TimedStep {
            name: "Building cues",
            secs: cues_secs,
            detail: format!("{} cues", cues.len()),
        });
        let summary = format!(
            "{:.1} min in {} ({rtf:.1}x real time)",
            dur / 60.0,
            fmt_dur(transcribe_secs)
        );
        (cues, lang, Some(summary))
    };

    let out = a.out.clone().unwrap_or_else(|| {
        default_output_path(media, a.translate, target.as_ref().map(|(c, _)| *c))
    });

    if let Some((tgt_code, tgt_name)) = target {
        if !is_srt_input {
            let src_out = default_output_path(media, a.translate, None);
            if src_out != out {
                let t_src = Instant::now();
                std::fs::write(&src_out, format_srt(&cues))
                    .map_err(|e| format!("could not write {}: {e}", src_out.display()))?;
                let src_secs = t_src.elapsed().as_secs_f64();
                eprintln!(
                    "Saved source subtitles -> {} ({})",
                    src_out.display(),
                    fmt_dur(src_secs)
                );
                if let Some(last) = steps.iter_mut().find(|s| s.name == "Building cues") {
                    last.secs += src_secs;
                }
            }
        }
        let llm_cfg = translate::LlmConfig {
            url: a.llm_url.clone(),
            model: a.llm_model.clone(),
            shorten_model: a.shorten_model.clone(),
            api_key: translate::resolve_api_key(a.llm_key.as_deref()),
            no_shorten: a.no_shorten,
            target_cps: a.cps,
            max_lines,
        };
        let max_chars =
            target_max_chars.unwrap_or_else(|| resolve_target_max_chars(a.max_chars, tgt_code));
        let _llm_lock = if gpu::is_local_url(&a.llm_url) {
            Some(gpu::acquire_lock_only())
        } else {
            None
        };
        let (translated, translate_steps) = translate::translate_and_shorten(
            &cues,
            detected_lang.as_deref(),
            tgt_code,
            &tgt_name,
            max_chars,
            &llm_cfg,
        )?;
        cues = translated;
        steps.extend(translate_steps);
        if a.unload_llm_after {
            if let Some(st) = gpu::unload_llama_swap(&a.llm_url, llm_cfg.api_key.as_deref()) {
                steps.push(st);
            }
        }
    }

    let t_write = Instant::now();
    std::fs::write(&out, format_srt(&cues))
        .map_err(|e| format!("could not write {}: {e}", out.display()))?;
    steps.push(TimedStep {
        name: "Writing SRT",
        secs: t_write.elapsed().as_secs_f64(),
        detail: String::new(),
    });

    let total = launch_overhead.unwrap_or(0.0) + main_t0.elapsed().as_secs_f64();
    print_timing_summary(&steps, total);

    let lang_label = detected_lang.as_deref().unwrap_or("?");
    if let Some(summary) = timing_summary {
        eprintln!(
            "\nDone: {} subtitles, source language '{lang_label}', {summary}\n-> {}",
            cues.len(),
            out.display()
        );
    } else {
        eprintln!("\nDone: {} subtitles\n-> {}", cues.len(), out.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_needs_no_media_and_offline_has_alias() {
        let a = Args::try_parse_from(["subs-rs", "--prepare", "--no-auto-download"]).unwrap();
        assert!(a.prepare && a.offline && a.media.is_none());
        assert!(Args::try_parse_from(["subs-rs"]).is_err());
        assert!(Args::try_parse_from([
            "subs-rs",
            "f.mp4",
            "--diarize",
            "--diarize-rttm",
            "f.rttm"
        ])
        .is_err());
    }

    #[test]
    fn diarize_opts_pass_range_backend_and_offline() {
        let a = Args::try_parse_from([
            "subs-rs",
            "f.mp4",
            "--diarize",
            "--diarize-backend",
            "diarizen",
            "--audio-stream",
            "1",
            "--min-speakers",
            "2",
            "--cpu",
            "--offline",
        ])
        .unwrap();
        let range = TimeRange {
            start: 60.0,
            duration: Some(30.0),
        };
        let o = diarize_opts(&a, Path::new("f.mp4"), Path::new("f.rttm"), range);
        assert_eq!(o.backend, "diarizen");
        assert_eq!(o.out, Path::new("f.rttm"));
        assert_eq!(o.audio_stream, Some(1));
        assert_eq!(o.range, range);
        assert_eq!(o.min_speakers, Some(2));
        assert_eq!(o.device, "cpu");
        assert!(o.setup.offline && o.setup.cpu);

        let only = Args::try_parse_from(["subs-rs", "f.mp4", "--diarize-only", "-o", "x.rttm"]);
        assert!(only.unwrap().diarize_only);
        assert!(Args::try_parse_from(["subs-rs", "--diarize-only", "--prepare"]).is_ok());
        assert!(Args::try_parse_from(["subs-rs", "f.mp4", "--diarize-only", "--diarize"]).is_err());
    }

    #[test]
    fn english_words_and_lines() {
        let toks: Vec<(String, i64, i64)> = "Hello| everyone|,| and| welcome| back| to| the| show|.| Today| we| are| go|ing| to| talk| about| something| very| important|."
            .split('|').enumerate().map(|(i, t)| (t.to_string(), i as i64 * 30, i as i64 * 30 + 25)).collect();
        let words = tokens_to_words(&toks);
        assert!(words.iter().any(|w| w.text == "going"), "sub-words joined");
        let cues = build_cues(&words, 42, 2, 6.0, 0.8);
        for (_, _, t) in &cues {
            assert!(
                t.lines().count() <= 2 && t.lines().all(|l| l.chars().count() <= 42),
                "{t}"
            );
        }
        for w in cues.windows(2) {
            assert!(w[0].1 <= w[1].0, "no overlap");
        }
    }

    #[test]
    fn japanese_has_no_spaces() {
        let toks: Vec<(String, i64, i64)> = ["今日", "は", "雨", "です", "。"]
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), i as i64 * 20, i as i64 * 20 + 15))
            .collect();
        let cues = build_cues(&tokens_to_words(&toks), 42, 2, 6.0, 0.8);
        assert_eq!(cues[0].2, "今日は雨です。");
    }

    #[test]
    fn timestamps() {
        assert_eq!(ts(3725.5), "01:02:05,500");
    }

    #[test]
    fn thread_selection() {
        assert_eq!(resolve_threads(Some(6), true, 16), 6);
        assert_eq!(resolve_threads(Some(0), true, 16), 1);
        assert_eq!(resolve_threads(None, true, 16), 4);
        assert_eq!(resolve_threads(None, true, 2), 2);
        assert_eq!(resolve_threads(None, false, 16), 16);
    }

    #[test]
    fn duration_formatting() {
        assert_eq!(fmt_dur(0.42), "0.42s");
        assert_eq!(fmt_dur(28.4), "28.40s");
        assert_eq!(fmt_dur(64.25), "1m 04.25s");
        assert_eq!(fmt_dur(3725.0), "1h 02m 05s");
    }

    #[test]
    fn output_paths() {
        assert_eq!(
            default_output_path(Path::new("/v/movie.mp4"), false, None),
            PathBuf::from("/v/movie.srt")
        );
        assert_eq!(
            default_output_path(Path::new("/v/movie.mp4"), true, None),
            PathBuf::from("/v/movie.en.srt")
        );
        assert_eq!(
            default_output_path(Path::new("/v/movie.2020.mp4"), true, None),
            PathBuf::from("/v/movie.2020.en.srt")
        );
        assert_eq!(
            default_output_path(Path::new("/v/movie.mp4"), false, Some("ja")),
            PathBuf::from("/v/movie.ja.srt")
        );
        assert_eq!(
            default_output_path(Path::new("/v/movie.srt"), false, Some("ja")),
            PathBuf::from("/v/movie.ja.srt")
        );
        assert_eq!(
            default_output_path(Path::new("/v/movie.en.srt"), false, Some("ja")),
            PathBuf::from("/v/movie.ja.srt")
        );
    }

    #[test]
    fn tokens_clamp_negative_and_inverted_times() {
        let toks = vec![
            (" Hello".to_string(), -50, -20),
            (" world".to_string(), 300, 150),
        ];
        let words = tokens_to_words(&toks);
        assert_eq!(words[0].start, 0.0);
        assert_eq!(words[0].end, 0.0);
        assert_eq!(words[1].start, 3.0);
        assert_eq!(words[1].end, 3.0);
    }

    #[test]
    fn tight_cues_never_invert_end_before_start() {
        let mut cues = vec![(1.0, 1.01, "A".to_string()), (1.02, 2.0, "B".to_string())];
        enforce_cue_timing(&mut cues);
        assert!(cues[0].1 >= cues[0].0 && cues[0].1 <= cues[1].0);
    }

    #[test]
    fn gaps_and_windows_cover_leading_interior_trailing() {
        let cues = vec![(10.0, 12.0, "A".to_string()), (25.0, 27.0, "B".to_string())];
        let gaps = find_gaps(&cues, 40.0, 8.0);
        assert_eq!(gaps, vec![(0.0, 10.0), (12.0, 25.0), (27.0, 40.0)]);
        assert!(find_gaps(&cues, 40.0, 0.0).is_empty());
        assert_eq!(find_gaps(&[], 15.0, 8.0), vec![(0.0, 15.0)]);

        let wins = split_gap_windows(0.0, 60.0, 25.0);
        assert_eq!(wins.len(), 3);
        assert!((wins[0].0 - 0.0).abs() < 1e-6);
        assert!((wins[2].1 - 60.0).abs() < 1e-6);
        assert!((wins[0].1 - wins[1].0).abs() < 1e-6);
    }

    #[test]
    fn rms_boost_and_hallucination_filter() {
        assert_eq!(slice_rms(&[0.0; 100]), 0.0);
        let quiet = vec![0.01f32; 1600];
        let rms = slice_rms(&quiet);
        let boosted = boost_slice(&quiet, rms, RESCUE_TARGET_RMS, RESCUE_MAX_GAIN);
        assert!(slice_rms(&boosted) > rms * 5.0);
        assert!(boosted.iter().all(|&x| x.abs() <= 1.0));

        assert!(is_likely_hallucination("♪♪♪"));
        assert!(is_likely_hallucination("[Music]"));
        assert!(is_likely_hallucination("[音楽]"));
        assert!(is_likely_hallucination("ああああああああああああ"));
        assert!(is_likely_hallucination("no no no no no no no"));
        assert!(!is_likely_hallucination("Thank you very much."));
        assert!(!is_likely_hallucination("はい、分かりました。"));
    }

    fn mk_word(
        text: &str,
        start: f64,
        end: f64,
        space_before: bool,
        speaker: Option<&str>,
    ) -> Word {
        Word {
            text: text.to_string(),
            start,
            end,
            space_before,
            speaker: speaker.map(str::to_string),
        }
    }

    #[test]
    fn decoupled_source_and_target_line_widths() {
        // Without --to: source uses --source-max-chars, else --max-chars, else 22 CJK / 36 other.
        assert_eq!(resolve_source_max_chars(None, None, false, Some("en")), 36);
        assert_eq!(resolve_source_max_chars(None, None, false, Some("ja")), 22);
        assert_eq!(resolve_source_max_chars(None, None, false, Some("zh")), 22);
        assert_eq!(
            resolve_source_max_chars(None, Some(30), false, Some("en")),
            30
        );
        assert_eq!(
            resolve_source_max_chars(Some(28), Some(30), false, Some("en")),
            28
        );
        // With --to: --max-chars applies only to target; source uses --source-max-chars or default.
        assert_eq!(
            resolve_source_max_chars(None, Some(18), true, Some("fr")),
            36
        );
        assert_eq!(
            resolve_source_max_chars(None, Some(18), true, Some("ja")),
            22
        );
        assert_eq!(
            resolve_source_max_chars(Some(32), Some(18), true, Some("fr")),
            32
        );
        assert_eq!(resolve_target_max_chars(None, "ja"), 18);
        assert_eq!(resolve_target_max_chars(None, "zh-TW"), 18);
        assert_eq!(resolve_target_max_chars(None, "en"), 36);
        assert_eq!(resolve_target_max_chars(Some(20), "ja"), 20);
    }

    #[test]
    fn merge_split_numbers_and_suspicious_zero_detection() {
        let toks = vec![
            (" 1".to_string(), 0, 20),
            ("\u{202F}000".to_string(), 20, 40),
            (" francs".to_string(), 40, 70),
        ];
        let words = merge_split_numbers(tokens_to_words(&toks));
        assert_eq!(words[0].text, "1000");
        assert_eq!(words[1].text, "francs");

        let comma_words = merge_split_numbers(vec![
            mk_word("1,", 0.0, 0.2, true, None),
            mk_word("000", 0.2, 0.4, true, None),
            mk_word("000", 0.4, 0.6, true, None),
        ]);
        assert_eq!(comma_words.len(), 1);
        assert_eq!(comma_words[0].text, "1,000000");

        let year_words = merge_split_numbers(vec![
            mk_word("1980.", 0.0, 0.4, true, None),
            mk_word("000", 0.5, 0.8, true, None),
        ]);
        assert_eq!(year_words.len(), 2);
        assert_eq!(year_words[0].text, "1980.");

        let standalone_year = merge_split_numbers(vec![
            mk_word("1980", 0.0, 0.4, true, None),
            mk_word("500", 0.5, 0.8, true, None),
        ]);
        assert_eq!(standalone_year.len(), 2);

        let cues = vec![
            (0.0, 1.0, "Pay 1,000 francs.".to_string()),
            (1.5, 2.5, "Pay 1 000 francs.".to_string()),
            (3.0, 4.0, "Pay 1 ,000 francs.".to_string()),
            (4.5, 5.5, "Pay 1 .000 francs.".to_string()),
            (6.0, 7.0, "Pay 1000 francs.".to_string()),
            (7.5, 8.5, "Rate is 0.000 today.".to_string()),
        ];
        let hits = find_suspicious_zero_cues(&cues);
        let idxs: Vec<usize> = hits.into_iter().map(|(i, _, _)| i).collect();
        assert_eq!(idxs, vec![2, 3, 4]);
    }

    #[test]
    fn sentence_end_ignores_ellipses_and_abbreviations() {
        assert!(!word_ends_sentence("..."));
        assert!(!word_ends_sentence("Wait…"));
        assert!(!word_ends_sentence("M."));
        assert!(!word_ends_sentence("Mme."));
        assert!(!word_ends_sentence("Dr."));
        assert!(!word_ends_sentence("Mr."));
        assert!(word_ends_sentence("1980."));
        assert!(word_ends_sentence("Hello."));
        assert!(word_ends_sentence("Really?"));
        assert!(word_ends_sentence("そうです。"));
        assert!(word_ends_question("Vraiment ?"));
        assert!(word_ends_question("本当？"));
    }

    #[test]
    fn parse_rttm_valid_unsorted_and_skips_invalid() {
        let content = r#"
# comment line
; another comment

SPEAKER movie 1 5.000 2.500 <NA> <NA> spk_b <NA> <NA>
SPEAKER movie 1 1.000 1.500 <NA> <NA> spk_a <NA> <NA>
LEXEME movie 1 2.000 0.500 <NA> <NA> word <NA> <NA>
SPEAKER movie 1 3.000 0.000 <NA> <NA> spk_zero <NA> <NA>
SPEAKER movie 1 3.000 -1.000 <NA> <NA> spk_neg <NA> <NA>
SPEAKER movie 1 4.000 1.000 <NA> <NA> <NA> <NA> <NA>
SPEAKER movie 1 bad 1.000 <NA> <NA> spk_bad <NA> <NA>
SPEAKER too short
"#;
        let segs = parse_rttm(content);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].2, "spk_a");
        assert!((segs[0].0 - 1.0).abs() < 1e-6);
        assert!((segs[0].1 - 2.5).abs() < 1e-6);
        assert_eq!(segs[1].2, "spk_b");
        assert!((segs[1].0 - 5.0).abs() < 1e-6);
        assert!((segs[1].1 - 7.5).abs() < 1e-6);
    }

    #[test]
    fn assign_speakers_overlap_fallback_and_flicker_smoothing() {
        // Fragmented same-speaker overlap summing: A has 0.12 + 0.13 = 0.25 > B's 0.20.
        let segs = vec![
            (0.0, 0.12, "A".to_string()),
            (0.12, 0.32, "B".to_string()),
            (0.32, 0.45, "A".to_string()),
            // Drift gap: word at [1.0, 1.3] midpoint 1.15 is 0.25s from segment [1.4, 2.0] (<= 0.5s).
            (1.4, 2.0, "C".to_string()),
        ];
        let mut words = vec![
            mk_word("hello", 0.0, 0.45, false, None),
            mk_word("drift", 1.0, 1.3, true, None),
            // Far past 0.5s from any segment -> inherits last_spk ("C").
            mk_word("far", 5.0, 5.2, true, None),
        ];
        assign_speakers(&mut words, &segs);
        assert_eq!(words[0].speaker.as_deref(), Some("A"));
        assert_eq!(words[1].speaker.as_deref(), Some("C"));
        assert_eq!(words[2].speaker.as_deref(), Some("C"));

        // Single-word flicker smoothing: short word (< 0.35s) with close neighbors (< 0.3s) of same speaker.
        let flicker_segs = vec![
            (0.0, 1.0, "S1".to_string()),
            (1.05, 1.25, "S2".to_string()),
            (1.3, 2.5, "S1".to_string()),
        ];
        let mut fwords = vec![
            mk_word("I", 0.2, 0.9, false, None),
            mk_word("uh", 1.05, 1.25, true, None),
            mk_word("agree", 1.3, 2.0, true, None),
        ];
        assign_speakers(&mut fwords, &flicker_segs);
        assert_eq!(fwords[0].speaker.as_deref(), Some("S1"));
        assert_eq!(fwords[1].speaker.as_deref(), Some("S1"));
        assert_eq!(fwords[2].speaker.as_deref(), Some("S1"));
    }

    #[test]
    fn build_cues_with_turns_dashes_flush_and_labels() {
        let base_opts = CueOptions {
            max_chars: 36,
            max_lines: 2,
            max_secs: 4.5,
            gap: 0.45,
            turn_gap: 0.25,
            speaker_dashes: true,
            speaker_labels: false,
        };

        // Rapid speaker change (pause < turn_gap) -> two dashed lines in one cue.
        let rapid = vec![
            mk_word("Qui", 0.0, 0.3, false, Some("spk_x")),
            mk_word("est", 0.3, 0.5, true, Some("spk_x")),
            mk_word("là?", 0.5, 0.8, true, Some("spk_x")),
            mk_word("Moi.", 0.9, 1.3, true, Some("spk_y")),
        ];
        let mut map = HashMap::new();
        let cues = build_cues_with_turns(&rapid, base_opts, &mut map);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].2, "- Qui est là?\n- Moi.");

        // Pause >= turn_gap between two short complete lines -> merged into one dialogue cue.
        let spaced = vec![
            mk_word("Bonjour.", 0.0, 0.6, false, Some("spk_x")),
            mk_word("Salut.", 0.9, 1.4, true, Some("spk_y")),
        ];
        let cues_spaced = build_cues_with_turns(&spaced, base_opts, &mut map);
        assert_eq!(cues_spaced.len(), 1);
        assert_eq!(cues_spaced[0].2, "- Bonjour.\n- Salut.");

        // Pause > DIALOGUE_MAX_GAP_SECS -> separate cues.
        let far = vec![
            mk_word("Bonjour.", 0.0, 0.6, false, Some("spk_x")),
            mk_word("Salut.", 2.0, 2.5, true, Some("spk_y")),
        ];
        let cues_far = build_cues_with_turns(&far, base_opts, &mut map);
        assert_eq!(cues_far.len(), 2);
        assert_eq!(cues_far[0].2, "Bonjour.");
        assert_eq!(cues_far[1].2, "Salut.");

        // max_lines = 1 flushes even on rapid speaker change.
        let one_line_opts = CueOptions {
            max_lines: 1,
            ..base_opts
        };
        let cues_one = build_cues_with_turns(&rapid, one_line_opts, &mut map);
        assert_eq!(cues_one.len(), 2);
        assert_eq!(cues_one[0].2, "Qui est là?");
        assert_eq!(cues_one[1].2, "Moi.");

        // --no-speaker-dashes flushes even on rapid speaker change.
        let no_dash_opts = CueOptions {
            speaker_dashes: false,
            ..base_opts
        };
        let cues_no_dash = build_cues_with_turns(&rapid, no_dash_opts, &mut map);
        assert_eq!(cues_no_dash.len(), 2);

        // --speaker-labels numbers consistently across Pass 1 and Pass 2 using one shared map.
        let label_opts = CueOptions {
            speaker_labels: true,
            ..base_opts
        };
        let mut shared_map = HashMap::new();
        let pass1_cues = build_cues_with_turns(&rapid, label_opts, &mut shared_map);
        assert_eq!(pass1_cues.len(), 2);
        assert_eq!(pass1_cues[0].2, "[S1] Qui est là?");
        assert_eq!(pass1_cues[1].2, "[S2] Moi.");

        let pass2_words = vec![
            mk_word("Encore?", 10.0, 10.5, false, Some("spk_y")),
            mk_word("Oui.", 10.6, 11.0, true, Some("spk_z")),
        ];
        let pass2_cues = build_cues_with_turns(&pass2_words, label_opts, &mut shared_map);
        assert_eq!(pass2_cues.len(), 2);
        assert_eq!(pass2_cues[0].2, "[S2] Encore?");
        assert_eq!(pass2_cues[1].2, "[S3] Oui.");

        // Prefix length accounted against max_chars.
        let tight_opts = CueOptions {
            max_chars: 12,
            max_lines: 1,
            speaker_labels: true,
            ..base_opts
        };
        let tight_words = vec![
            mk_word("Hello", 0.0, 0.3, false, Some("spk_x")),
            mk_word("world", 0.3, 0.6, true, Some("spk_x")),
        ];
        let mut tight_map = HashMap::new();
        let tight_cues = build_cues_with_turns(&tight_words, tight_opts, &mut tight_map);
        // "[S1] Hello" = 10 chars <= 12; "[S1] Hello world" = 16 > 12 -> splits.
        assert_eq!(tight_cues.len(), 2);
        assert_eq!(tight_cues[0].2, "[S1] Hello");
        assert_eq!(tight_cues[1].2, "[S1] world");
    }

    #[test]
    fn parse_time_spec_formats_and_errors() {
        let approx = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} != {b}");

        approx(parse_time_spec("600").unwrap(), 600.0);
        approx(parse_time_spec("12.5").unwrap(), 12.5);
        approx(parse_time_spec("0").unwrap(), 0.0);
        approx(parse_time_spec("10:00").unwrap(), 600.0);
        approx(parse_time_spec("90:00").unwrap(), 5400.0);
        approx(parse_time_spec("02:15.250").unwrap(), 135.25);
        approx(parse_time_spec("02:15,500").unwrap(), 135.5);
        approx(parse_time_spec("01:15:30").unwrap(), 4530.0);
        approx(parse_time_spec("01:02:03.500").unwrap(), 3723.5);
        approx(parse_time_spec("10m").unwrap(), 600.0);
        approx(parse_time_spec("10min").unwrap(), 600.0);
        approx(parse_time_spec("1.5h").unwrap(), 5400.0);
        approx(parse_time_spec("1h30m").unwrap(), 5400.0);
        approx(parse_time_spec("1h 2m 3.5s").unwrap(), 3723.5);
        approx(parse_time_spec("500ms").unwrap(), 0.5);
        approx(parse_time_spec("  10M 30S  ").unwrap(), 630.0);

        for bad in [
            "", "   ", "-5", "-10m", "NaN", "inf", "infinity", "10:60", "01:60:00", "1:2:3:4",
            "10x", "1h30", "10m 5m", "abc",
        ] {
            assert!(parse_time_spec(bad).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn resolve_time_range_combinations() {
        let inactive = resolve_time_range(None, None, None).unwrap();
        assert!(!inactive.is_active());
        assert_eq!(inactive.start, 0.0);
        assert_eq!(inactive.duration, None);
        assert_eq!(inactive.end(), None);

        let first_10 = resolve_time_range(None, Some("10m"), None).unwrap();
        assert!(first_10.is_active());
        assert_eq!(first_10.start, 0.0);
        assert_eq!(first_10.duration, Some(600.0));
        assert_eq!(first_10.end(), Some(600.0));
        assert_eq!(first_10.fmt_window(), "00:00:00,000 .. 00:10:00,000");

        let end_only = resolve_time_range(None, None, Some("10:00")).unwrap();
        assert_eq!(end_only.start, 0.0);
        assert_eq!(end_only.duration, Some(600.0));

        let mid_dur = resolve_time_range(Some("25:00"), Some("10m"), None).unwrap();
        assert_eq!(mid_dur.start, 1500.0);
        assert_eq!(mid_dur.duration, Some(600.0));
        assert_eq!(mid_dur.end(), Some(2100.0));

        let mid_end = resolve_time_range(Some("00:25:00"), None, Some("00:35:00")).unwrap();
        assert_eq!(mid_end.start, 1500.0);
        assert_eq!(mid_end.duration, Some(600.0));

        let from_only = resolve_time_range(Some("01:15:00"), None, None).unwrap();
        assert!(from_only.is_active());
        assert_eq!(from_only.start, 4500.0);
        assert_eq!(from_only.duration, None);
        assert_eq!(from_only.fmt_window(), "01:15:00,000 .. end");

        assert!(resolve_time_range(None, Some("0"), None).is_err());
        assert!(resolve_time_range(Some("10:00"), None, Some("10:00")).is_err());
        assert!(resolve_time_range(Some("10:00"), None, Some("05:00")).is_err());
        assert!(resolve_time_range(None, Some("5m"), Some("10m")).is_err());
    }

    #[test]
    fn finalize_slice_cues_offsets_and_clamps() {
        let range = TimeRange {
            start: 600.0,
            duration: Some(30.0),
        };
        let mut cues = vec![
            (1.0, 3.0, "First".to_string()),
            // End spilled past slice_dur=30.0 due to enforce_cue_timing min display extension.
            (29.8, 30.5, "Trailing".to_string()),
            // Very close to end: must clamp to slice_dur without inverting end < start.
            (29.98, 30.68, "Edge".to_string()),
            // Starts at/after slice_dur -> dropped.
            (30.0, 31.0, "Out".to_string()),
        ];
        finalize_slice_cues(&mut cues, range, 30.0);
        assert_eq!(cues.len(), 3);
        assert!((cues[0].0 - 601.0).abs() < 1e-6);
        assert!((cues[0].1 - 603.0).abs() < 1e-6);
        assert!((cues[1].0 - 629.8).abs() < 1e-6);
        assert!((cues[1].1 - 630.0).abs() < 1e-6);
        assert!((cues[2].0 - 629.98).abs() < 1e-6);
        assert!((cues[2].1 - 630.0).abs() < 1e-6);
        assert!(cues[2].1 >= cues[2].0);
    }

    #[test]
    fn slice_rttm_segments_aligns_mid_movie_window() {
        let full_segs = vec![
            (0.0, 50.0, "SPK_EARLY".to_string()),
            (599.6, 605.0, "SPK_A".to_string()),
            (605.2, 612.0, "SPK_B".to_string()),
            (650.0, 660.0, "SPK_LATE".to_string()),
        ];
        let sliced = slice_rttm_segments(&full_segs, 600.0, 20.0);
        assert_eq!(sliced.len(), 2);
        assert_eq!(sliced[0].2, "SPK_A");
        assert!((sliced[0].0 - (-0.4)).abs() < 1e-6);
        assert!((sliced[0].1 - 5.0).abs() < 1e-6);
        assert_eq!(sliced[1].2, "SPK_B");
        assert!((sliced[1].0 - 5.2).abs() < 1e-6);
        assert!((sliced[1].1 - 12.0).abs() < 1e-6);

        let mut words = vec![
            mk_word("Bonjour", 1.0, 1.8, false, None),
            mk_word("Salut", 6.0, 6.6, true, None),
        ];
        assign_speakers(&mut words, &sliced);
        assert_eq!(words[0].speaker.as_deref(), Some("SPK_A"));
        assert_eq!(words[1].speaker.as_deref(), Some("SPK_B"));
    }

    #[test]
    fn filter_cues_by_range_srt_window() {
        let cues = vec![
            // Ends before range start.
            (5.0, 8.0, "Before".to_string()),
            // Spills only 0.15s past start (padding) -> dropped.
            (8.0, 10.15, "TinySpill".to_string()),
            // Straddles start by 0.50s -> kept and clamped to start.
            (9.0, 10.50, "StraddleStart".to_string()),
            // Fully inside window.
            (12.0, 14.0, "Inside".to_string()),
            // Straddles end -> kept and clamped to end.
            (19.0, 22.0, "StraddleEnd".to_string()),
            // Starts at/after end -> dropped.
            (20.0, 23.0, "After".to_string()),
        ];
        let range = TimeRange {
            start: 10.0,
            duration: Some(10.0),
        };
        let filtered = filter_cues_by_range(cues, range);
        assert_eq!(filtered.len(), 3);
        assert_eq!(filtered[0].2, "StraddleStart");
        assert!((filtered[0].0 - 10.0).abs() < 1e-6);
        assert!((filtered[0].1 - 10.5).abs() < 1e-6);
        assert_eq!(filtered[1].2, "Inside");
        assert!((filtered[1].0 - 12.0).abs() < 1e-6);
        assert!((filtered[1].1 - 14.0).abs() < 1e-6);
        assert_eq!(filtered[2].2, "StraddleEnd");
        assert!((filtered[2].0 - 19.0).abs() < 1e-6);
        assert!((filtered[2].1 - 20.0).abs() < 1e-6);
    }

    #[test]
    fn tokens_to_words_attaches_french_and_cjk_punctuation() {
        let toks = vec![
            (" pour".to_string(), 100, 130),
            (" moi".to_string(), 130, 170),
            (" ?".to_string(), 170, 180),
            (" Hélas".to_string(), 185, 220),
            (" !".to_string(), 220, 225),
        ];
        let words = tokens_to_words(&toks);
        assert_eq!(words.len(), 3);
        assert_eq!(words[0].text, "pour");
        assert_eq!(words[1].text, "moi ?");
        assert!((words[1].end - 1.80).abs() < 1e-6);
        assert_eq!(words[2].text, "Hélas !");
        assert!(word_ends_question(&words[1].text));
        assert!(word_ends_sentence(&words[2].text));
    }

    #[test]
    fn assign_speakers_snaps_rttm_boundary_lag_and_avoids_rhetorical_dashes() {
        // Exact reproduction of RTTM boundary drift across a speaker turn:
        // SPEAKER_07 trails slightly into SPEAKER_05's opening words "Et que".
        let segs = vec![
            (132.35, 134.59, "SPEAKER_07".to_string()),
            (135.11, 138.05, "SPEAKER_05".to_string()),
            (138.22, 139.50, "SPEAKER_07".to_string()),
        ];
        let mut words = vec![
            mk_word("devrais.", 134.00, 134.45, false, None),
            mk_word("Et", 134.50, 134.65, true, None),
            mk_word("que", 134.65, 134.85, true, None),
            mk_word("pouvez-vous", 135.10, 135.60, true, None),
            mk_word("craindre,", 135.60, 136.10, true, None),
            mk_word("Élise,", 136.10, 136.60, true, None),
            mk_word("pour", 137.40, 137.75, true, None),
            mk_word("moi ?", 137.75, 138.19, true, None),
            mk_word("Hélas.", 138.24, 139.00, true, None),
        ];
        assign_speakers(&mut words, &segs);
        assert_eq!(words[0].speaker.as_deref(), Some("SPEAKER_07"));
        for w in &words[1..8] {
            assert_eq!(
                w.speaker.as_deref(),
                Some("SPEAKER_05"),
                "word '{}' should snap to SPEAKER_05",
                w.text
            );
        }
        assert_eq!(words[8].speaker.as_deref(), Some("SPEAKER_07"));

        let opts = CueOptions {
            max_chars: 36,
            max_lines: 2,
            max_secs: 4.5,
            gap: 0.45,
            turn_gap: 0.25,
            speaker_dashes: true,
            speaker_labels: false,
        };
        let mut map = HashMap::new();
        let cues = build_cues_with_turns(&words[1..8], opts, &mut map);
        assert!(
            cues.iter().all(|(_, _, t)| !t.contains("- ")),
            "single-speaker sentence should not have dashes: {cues:?}"
        );

        // Single-speaker rhetorical question must not trigger two-speaker dashes when RTTM agrees.
        let rhetorical = vec![
            mk_word("Pourquoi ?", 1.0, 1.5, false, Some("SPEAKER_05")),
            mk_word("Parce", 1.6, 1.9, true, Some("SPEAKER_05")),
            mk_word("que.", 1.9, 2.2, true, Some("SPEAKER_05")),
        ];
        let rcues = build_cues_with_turns(&rhetorical, opts, &mut map);
        assert!(
            rcues.iter().all(|(_, _, t)| !t.contains("- ")),
            "same-speaker rhetorical question should not get dashes: {rcues:?}"
        );

        // Trailing continuation word wrapped onto a new cue must flush instead of getting `- `
        // when the next speaker immediately replies (keeps sentence grouping intact for --to).
        let wrap_turn = vec![
            mk_word("Long", 1.0, 1.3, false, Some("SPEAKER_05")),
            mk_word("opening", 1.3, 1.6, true, Some("SPEAKER_05")),
            mk_word("clause", 1.6, 1.9, true, Some("SPEAKER_05")),
            mk_word("for", 1.9, 2.2, true, Some("SPEAKER_05")),
            mk_word("me ?", 2.2, 2.5, true, Some("SPEAKER_05")),
            mk_word("Yes.", 2.6, 2.9, true, Some("SPEAKER_07")),
        ];
        let narrow_opts = CueOptions {
            max_chars: 12,
            max_lines: 2,
            ..opts
        };
        let wcues = build_cues_with_turns(&wrap_turn, narrow_opts, &mut map);
        assert_eq!(wcues.len(), 3, "unexpected cues: {wcues:?}");
        assert!(
            wcues.iter().all(|(_, _, t)| !t.contains("- ")),
            "wrapped continuation must not trigger dashes: {wcues:?}"
        );
        assert!(wcues[1].2.ends_with("for me ?"), "got {:?}", wcues[1].2);
        assert_eq!(wcues[2].2, "Yes.");
    }

    #[test]
    fn hallucination_segment_filters_music_credits_and_stretched_tokens() {
        // Classic French Whisper music hallucinations.
        assert!(is_likely_hallucination(
            "Sous-titrage ST' 501 Société Radio-Canada"
        ));
        assert!(is_likely_hallucination("Sous-titrage ST’ 501"));
        assert!(is_likely_hallucination("Sous-titrage"));
        assert!(is_likely_hallucination(
            "Subtitles by the Amara.org community"
        ));

        // High no_speech_probability (even with normal text) -> dropped.
        assert!(is_hallucinated_segment("Bonjour.", 2.0, 0.92, 0.5, None));
        // RTTM says no speech + Whisper no_speech >= 0.65 -> dropped.
        assert!(is_hallucinated_segment(
            "Merci beaucoup.",
            2.0,
            0.70,
            0.5,
            Some(false)
        ));
        // Stretched single-token music hallucination (13.9s for one word) -> dropped.
        assert!(is_hallucinated_segment(
            "Something random",
            28.9,
            0.30,
            13.9,
            None
        ));
        // Normal speech -> kept.
        assert!(!is_hallucinated_segment(
            "Non, Valère, je ne puis pas me repentir.",
            2.8,
            0.12,
            0.4,
            Some(true)
        ));
        // Real quiet speech missed by RTTM but confident in Whisper -> kept.
        assert!(!is_hallucinated_segment(
            "Je vous aime.",
            1.4,
            0.25,
            0.4,
            Some(false)
        ));
    }

    #[test]
    fn tighten_words_with_rttm_fixes_early_onsets_and_prevents_fake_dashes() {
        // Case 1: Opening words stretched 9s early into opening music before RTTM onset at 104.825s.
        let rttm = vec![
            (104.825, 110.731, "SPEAKER_02".to_string()),
            (178.113, 180.594, "SPEAKER_00".to_string()),
            (183.530, 187.597, "SPEAKER_02".to_string()),
        ];
        let mut opening = vec![
            mk_word("quoi,", 95.87, 98.43, false, None),
            mk_word("charmante", 98.48, 102.35, true, None),
            mk_word("Élise,", 102.40, 105.00, true, None),
            mk_word("vous", 105.00, 105.70, true, None),
            mk_word("devenez", 105.70, 106.39, true, None),
            mk_word("mélancolique.", 106.40, 107.40, true, None),
        ];
        tighten_words_with_rttm(&mut opening, &rttm);
        assert!(
            opening[0].start >= 104.82,
            "opening should start at RTTM onset, got {}",
            opening[0].start
        );
        for w in opening.windows(2) {
            assert!(w[0].end <= w[1].start + 1e-6);
        }

        // Case 2: New sentence grazing tail of previous speaker (180.594s) before 3s silence to 183.530s.
        let mut cue30 = vec![
            mk_word("différents.", 179.50, 180.44, false, None),
            mk_word("Puisque", 180.53, 181.50, true, None),
            mk_word("les", 181.50, 182.50, true, None),
            mk_word("seules", 182.50, 183.50, true, None),
            mk_word("actions", 183.50, 184.20, true, None),
            mk_word("font", 184.20, 184.60, true, None),
            mk_word("connaître.", 184.60, 185.40, true, None),
        ];
        tighten_words_with_rttm(&mut cue30, &rttm);
        assert!(
            cue30[1].start >= 183.52,
            "Puisque should snap to 183.53s, got {}",
            cue30[1].start
        );
        assign_speakers(&mut cue30, &rttm);
        assert_eq!(cue30[0].speaker.as_deref(), Some("SPEAKER_00"));
        for w in &cue30[1..] {
            assert_eq!(w.speaker.as_deref(), Some("SPEAKER_02"));
        }

        // Defense-in-depth: even if speaker_changed occurs mid-clause with 0 pause and no punctuation,
        // build_cues_with_turns must not insert mid-sentence `- ` dashes.
        let mid_clause = vec![
            mk_word("Puisque", 1.0, 1.3, false, Some("SPEAKER_00")),
            mk_word("les", 1.3, 1.5, true, Some("SPEAKER_00")),
            mk_word("seules", 1.5, 1.8, true, Some("SPEAKER_00")),
            mk_word("actions", 1.82, 2.2, true, Some("SPEAKER_02")),
            mk_word("parlent.", 2.2, 2.6, true, Some("SPEAKER_02")),
        ];
        let opts = CueOptions {
            max_chars: 36,
            max_lines: 2,
            max_secs: 4.5,
            gap: 0.45,
            turn_gap: 0.25,
            speaker_dashes: true,
            speaker_labels: false,
        };
        let mut map = HashMap::new();
        let mc_cues = build_cues_with_turns(&mid_clause, opts, &mut map);
        assert!(
            mc_cues.iter().all(|(_, _, t)| !t.contains("- ")),
            "mid-clause speaker glitch must not emit dashes: {mc_cues:?}"
        );
    }

    #[test]
    fn tighten_words_with_audio_rms_and_rttm_rescue_windows() {
        // 2.0s dead silence followed by 1.5s audible speech.
        let mut audio = vec![0.0005f32; SAMPLE_RATE * 2];
        audio.extend(vec![0.05f32; SAMPLE_RATE * 3 / 2]);
        let mut words = vec![
            mk_word("Mais", 0.2, 1.5, false, None),
            mk_word("plus", 1.5, 2.5, true, None),
            mk_word("que", 2.5, 3.0, true, None),
            mk_word("tout.", 3.0, 3.4, true, None),
        ];
        tighten_words_with_audio_rms(&mut words, &audio);
        assert!(
            words[0].start >= 1.85 && words[0].start <= 2.05,
            "expected onset near 1.92s, got {}",
            words[0].start
        );

        // RTTM-guided Pass 2 rescue skips pure music 0..104.3s and targets only speech 104.3..120s.
        let rttm = vec![
            (104.825, 110.731, "SPEAKER_02".to_string()),
            (111.457, 113.819, "SPEAKER_02".to_string()),
            (114.562, 119.894, "SPEAKER_02".to_string()),
        ];
        let speech = combine_speech(Some(&rttm), None).unwrap();
        let wins = rescue_windows_for_gap(0.0, 120.0, Some(&speech));
        assert_eq!(wins.len(), 1);
        assert!((wins[0].0 - 104.325).abs() < 1e-3);
        assert!((wins[0].1 - 120.0).abs() < 1e-3);
    }

    #[test]
    fn build_cues_absorbs_and_rebalances_orphan_sentence_tails() {
        let mk_seq = |sentence: &str, start: f64, step: f64| -> Vec<Word> {
            sentence
                .split(' ')
                .enumerate()
                .map(|(i, tok)| {
                    mk_word(
                        tok,
                        start + i as f64 * step,
                        start + (i as f64 + 0.9) * step,
                        i > 0,
                        Some("SPK_A"),
                    )
                })
                .collect()
        };
        let opts = CueOptions {
            max_chars: 36,
            max_lines: 2,
            max_secs: 4.5,
            gap: 0.45,
            turn_gap: 0.25,
            speaker_dashes: true,
            speaker_labels: false,
        };
        let mut map = HashMap::new();

        // Exact user example 1: "vous." must stay in the same cue after "pour".
        let s1 = mk_seq(
            "Non, Valère, je ne puis pas me repentir de tout ce que je fais pour vous.",
            120.0,
            0.20,
        );
        let c1 = build_cues_with_turns(&s1, opts, &mut map);
        assert_eq!(c1.len(), 1, "expected 1 merged cue, got: {c1:?}");
        assert!(c1[0].2.contains("pour vous."));
        assert!(c1[0].2.lines().count() <= 2);
        assert!(c1[0].2.lines().all(|l| l.chars().count() <= 42));

        // Exact user example 2: "pas." must stay in the same cue after "fussent".
        let s2 = mk_seq(
            "Et je n'ai même pas la force de souhaiter que les choses ne fussent pas.",
            126.0,
            0.20,
        );
        let c2 = build_cues_with_turns(&s2, opts, &mut map);
        assert_eq!(c2.len(), 1, "expected 1 merged cue, got: {c2:?}");
        assert!(c2[0].2.contains("fussent pas."));
        assert!(c2[0].2.lines().all(|l| l.chars().count() <= 42));

        // Very long sentence (> 84 chars) that must split into 2 cues rebalances so the
        // second cue isn't a 1-word orphan.
        let s3 = mk_seq(
            "Et cette froideur criminelle dont ceux de votre sexe payent le plus souvent les témoignages trop ardents d'une amour.",
            150.0,
            0.18,
        );
        let c3 = build_cues_with_turns(&s3, opts, &mut map);
        assert_eq!(c3.len(), 2, "expected 2 balanced cues, got: {c3:?}");
        assert!(
            c3[1].2.split_whitespace().count() >= 3,
            "second cue should be balanced, not an orphan: {:?}",
            c3[1].2
        );
    }

    #[test]
    fn speech_gating_drops_words_over_music_and_keeps_drifted_speech() {
        let speech = merge_intervals(&[(10.0, 12.0), (1.0, 3.0), (2.9, 4.0)], 0.15);
        assert_eq!(speech, vec![(1.0, 4.0), (10.0, 12.0)]);

        let words = vec![
            // Whisper drift: starts 0.2s before speech onset -> kept.
            mk_word("Hello", 0.8, 1.2, false, Some("A")),
            mk_word("there.", 1.2, 1.6, true, Some("A")),
            // Invented over music between 5s and 9s -> dropped.
            mk_word("Thank", 6.0, 6.4, true, Some("A")),
            mk_word("you.", 6.4, 7.0, true, Some("A")),
            // Long stretched word only grazing padded speech (< 25%) -> dropped.
            mk_word("so", 4.1, 8.0, true, Some("A")),
            // Zero-length token inside the 0.3s pad -> kept.
            mk_word("Yes.", 9.8, 9.8, true, Some("B")),
            mk_word("Fine.", 10.5, 11.0, true, Some("B")),
        ];
        let (kept, dropped) = drop_words_outside_speech(words.clone(), &speech);
        let texts: Vec<&str> = kept.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, vec!["Hello", "there.", "Yes.", "Fine."]);
        assert_eq!(dropped, 3);

        // No detected speech at all keeps Whisper's output untouched.
        let (all, none) = drop_words_outside_speech(words.clone(), &[]);
        assert_eq!(all.len(), words.len());
        assert_eq!(none, 0);

        // Union of RTTM and VAD speech: a word heard by either detector survives.
        let rttm = vec![(20.0, 21.0, "A".to_string())];
        let vad = vec![(1.0, 2.0)];
        let both = combine_speech(Some(&rttm), Some(&vad)).unwrap();
        assert_eq!(both, vec![(1.0, 2.0), (20.0, 21.0)]);
        assert!(combine_speech(None, None).is_none());
    }

    #[test]
    fn dialogue_turns_merge_only_complete_short_exchanges() {
        let opts = CueOptions {
            max_chars: 36,
            max_lines: 2,
            max_secs: 4.5,
            gap: 0.45,
            turn_gap: 0.25,
            speaker_dashes: true,
            speaker_labels: false,
        };
        let mut map = HashMap::new();

        // Question / answer 0.7s apart -> one dialogue cue.
        let qa = vec![
            mk_word("Where", 0.0, 0.3, false, Some("A")),
            mk_word("are", 0.3, 0.5, true, Some("A")),
            mk_word("you", 0.5, 0.7, true, Some("A")),
            mk_word("going?", 0.7, 1.1, true, Some("A")),
            mk_word("Home.", 1.8, 2.3, true, Some("B")),
        ];
        let cues = build_cues_with_turns(&qa, opts, &mut map);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].2, "- Where are you going?\n- Home.");
        assert!((cues[0].0 - 0.0).abs() < 1e-9);

        // Same speaker twice -> stays as two plain cues.
        let same = vec![
            mk_word("Wait.", 0.0, 0.5, false, Some("A")),
            mk_word("Listen.", 1.0, 1.5, true, Some("A")),
        ];
        let cues_same = build_cues_with_turns(&same, opts, &mut map);
        assert_eq!(cues_same.len(), 2);
        assert!(cues_same.iter().all(|c| !c.2.starts_with("- ")));

        // No diarization -> no dialogue dashes.
        let unknown = vec![
            mk_word("Wait.", 0.0, 0.5, false, None),
            mk_word("Why?", 1.0, 1.5, true, None),
        ];
        let cues_unknown = build_cues_with_turns(&unknown, opts, &mut map);
        assert!(cues_unknown.iter().all(|c| !c.2.contains("- ")));

        // A line that does not fit on one dialogue line -> separate cues.
        let long = vec![
            mk_word("I", 0.0, 0.2, false, Some("A")),
            mk_word("never", 0.2, 0.5, true, Some("A")),
            mk_word("thought", 0.5, 0.8, true, Some("A")),
            mk_word("we", 0.8, 0.9, true, Some("A")),
            mk_word("would", 0.9, 1.1, true, Some("A")),
            mk_word("get", 1.1, 1.3, true, Some("A")),
            mk_word("this", 1.3, 1.5, true, Some("A")),
            mk_word("far", 1.5, 1.7, true, Some("A")),
            mk_word("together.", 1.7, 2.3, true, Some("A")),
            mk_word("Me", 2.9, 3.1, true, Some("B")),
            mk_word("neither.", 3.1, 3.6, true, Some("B")),
        ];
        let cues_long = build_cues_with_turns(&long, opts, &mut map);
        assert_eq!(cues_long.len(), 2);
        assert!(cues_long.iter().all(|c| !c.2.starts_with("- ")));

        // Unfinished first line (no sentence end) -> no merge.
        let unfinished = vec![
            mk_word("And", 0.0, 0.3, false, Some("A")),
            mk_word("then", 0.3, 0.6, true, Some("A")),
            mk_word("Stop.", 1.2, 1.6, true, Some("B")),
        ];
        let cues_unf = build_cues_with_turns(&unfinished, opts, &mut map);
        assert!(cues_unf.iter().all(|c| !c.2.starts_with("- ")));

        // `--speaker-labels` keeps `[S1]` tags instead of dashes.
        let labels = CueOptions {
            speaker_labels: true,
            ..opts
        };
        let cues_lab = build_cues_with_turns(&qa, labels, &mut HashMap::new());
        assert_eq!(cues_lab.len(), 2);
        assert!(cues_lab[0].2.starts_with("[S1] "));

        // Spaceless script (Japanese).
        let ja = vec![
            mk_word("どこへ", 0.0, 0.5, false, Some("A")),
            mk_word("行くの？", 0.5, 1.0, false, Some("A")),
            mk_word("家へ。", 1.6, 2.0, false, Some("B")),
        ];
        let ja_opts = CueOptions {
            max_chars: 22,
            ..opts
        };
        let cues_ja = build_cues_with_turns(&ja, ja_opts, &mut HashMap::new());
        assert_eq!(cues_ja.len(), 1);
        assert_eq!(cues_ja[0].2, "- どこへ行くの？\n- 家へ。");

        // The written SRT puts each speaker on their own line.
        let srt = format_srt(&cues);
        assert!(
            srt.contains("\n- Where are you going?\n- Home.\n\n"),
            "dialogue must be two SRT lines: {srt:?}"
        );
    }

    /// Runs Silero VAD on a real file when `SUBS_RS_TEST_VAD_MODEL` and `SUBS_RS_TEST_VAD_AUDIO`
    /// are set (skipped otherwise, since the model is not part of the repository).
    #[test]
    fn silero_vad_detects_speech_regions_when_model_available() {
        let (Ok(model), Ok(audio_path)) = (
            std::env::var("SUBS_RS_TEST_VAD_MODEL"),
            std::env::var("SUBS_RS_TEST_VAD_AUDIO"),
        ) else {
            return;
        };
        let audio = load_audio(
            Path::new("ffmpeg"),
            Path::new(&audio_path),
            None,
            false,
            TimeRange::default(),
        )
        .unwrap();
        let speech = detect_speech_vad(&model, &audio, 0.35, 2).unwrap();
        eprintln!("VAD speech: {speech:?}");
        assert!(!speech.is_empty());
        let dur = audio.len() as f64 / SAMPLE_RATE as f64;
        assert!(speech
            .iter()
            .all(|&(s, e)| s >= 0.0 && e > s && e <= dur + 0.5));
    }
}
