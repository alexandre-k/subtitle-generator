use crate::srt::{pair_cues, parse_srt, PairedCue};
use crate::system::whisper_cache_dir;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::sync::{broadcast, watch, Mutex};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineRequest {
    pub media_path: String,
    #[serde(default)]
    pub audio_stream: Option<usize>,
    #[serde(default = "default_range_mode")]
    pub range_mode: String,
    #[serde(default)]
    pub start: Option<String>,
    #[serde(default = "default_range_end_mode")]
    pub range_end_mode: String,
    #[serde(default)]
    pub duration: Option<String>,
    #[serde(default)]
    pub end: Option<String>,
    #[serde(default = "default_lang")]
    pub lang: String,
    #[serde(default = "default_whisper_model")]
    pub whisper_model: String,
    #[serde(default)]
    pub cpu: bool,
    #[serde(default)]
    pub whisper_translate: bool,
    #[serde(default)]
    pub normalize_audio: bool,
    #[serde(default = "default_true")]
    pub pass2_rescue: bool,
    #[serde(default = "default_min_gap")]
    pub min_gap: f64,
    #[serde(default = "default_beam_size")]
    pub beam_size: i32,
    #[serde(default = "default_no_speech_thold")]
    pub no_speech_thold: f32,
    #[serde(default = "default_logprob_thold")]
    pub logprob_thold: f32,
    #[serde(default)]
    pub source_max_chars: Option<usize>,
    #[serde(default)]
    pub max_chars: Option<usize>,
    #[serde(default = "default_max_lines")]
    pub max_lines: usize,
    #[serde(default = "default_max_secs")]
    pub max_secs: f64,
    #[serde(default = "default_cue_gap")]
    pub cue_gap: f64,
    #[serde(default = "default_turn_gap")]
    pub turn_gap: f64,
    #[serde(default)]
    pub threads: Option<usize>,
    #[serde(default = "default_true")]
    pub diarize_enabled: bool,
    #[serde(default)]
    pub rttm_path: Option<String>,
    #[serde(default = "default_diarize_backend")]
    pub diarize_backend: String,
    #[serde(default = "default_diarize_device")]
    pub diarize_device: String,
    #[serde(default)]
    pub min_speakers: Option<usize>,
    #[serde(default)]
    pub max_speakers: Option<usize>,
    #[serde(default = "default_speaker_style")]
    pub speaker_style: String,
    #[serde(default)]
    pub hf_token: Option<String>,
    #[serde(default)]
    pub translate_enabled: bool,
    #[serde(default = "default_target_lang")]
    pub target_lang: String,
    #[serde(default = "crate::system::default_llm_url")]
    pub llm_url: String,
    #[serde(default)]
    pub llm_key: Option<String>,
    #[serde(default)]
    pub llm_model: Option<String>,
    #[serde(default)]
    pub shorten_model: Option<String>,
    #[serde(default)]
    pub cps: Option<f64>,
    #[serde(default)]
    pub no_shorten: bool,
    #[serde(default)]
    pub no_unload_llm: bool,
    #[serde(default)]
    pub pause_llm: bool,
    #[serde(default)]
    pub unload_llm_after: bool,
}

fn default_range_mode() -> String {
    "full".into()
}
fn default_range_end_mode() -> String {
    "duration".into()
}
fn default_lang() -> String {
    "auto".into()
}
fn default_whisper_model() -> String {
    "ggml-large-v3-turbo-q5_0.bin".into()
}
fn default_true() -> bool {
    true
}
fn default_min_gap() -> f64 {
    8.0
}
fn default_beam_size() -> i32 {
    1
}
fn default_no_speech_thold() -> f32 {
    0.8
}
fn default_logprob_thold() -> f32 {
    -1.5
}
fn default_max_lines() -> usize {
    2
}
fn default_max_secs() -> f64 {
    4.5
}
fn default_cue_gap() -> f64 {
    0.45
}
fn default_turn_gap() -> f64 {
    0.25
}
fn default_diarize_backend() -> String {
    "nemotron".into()
}
fn default_diarize_device() -> String {
    "auto".into()
}
fn default_speaker_style() -> String {
    "dashes".into()
}
fn default_target_lang() -> String {
    "ja".into()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepStatus {
    Pending,
    Active,
    Done,
    Skipped,
    Error,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineStep {
    pub id: String,
    pub label: String,
    pub status: StepStatus,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PipelineState {
    pub status: String,
    pub progress_pct: f64,
    pub elapsed_secs: f64,
    pub vram_handoff: String,
    pub command_preview: String,
    pub steps: Vec<PipelineStep>,
    pub logs: Vec<String>,
    pub source_srt_path: Option<String>,
    pub output_srt_path: Option<String>,
    pub error: Option<String>,
}

impl Default for PipelineState {
    fn default() -> Self {
        Self {
            status: "idle".into(),
            progress_pct: 0.0,
            elapsed_secs: 0.0,
            vram_handoff: "VRAM Free".into(),
            command_preview: String::new(),
            steps: default_steps(),
            logs: Vec::new(),
            source_srt_path: None,
            output_srt_path: None,
            error: None,
        }
    }
}

fn default_steps() -> Vec<PipelineStep> {
    vec![
        PipelineStep {
            id: "audio_decode".into(),
            label: "1. Audio Decode".into(),
            status: StepStatus::Pending,
            detail: "—".into(),
        },
        PipelineStep {
            id: "diarize".into(),
            label: "2. Diarize".into(),
            status: StepStatus::Pending,
            detail: "—".into(),
        },
        PipelineStep {
            id: "whisper_pass1".into(),
            label: "3. Whisper Pass 1".into(),
            status: StepStatus::Pending,
            detail: "—".into(),
        },
        PipelineStep {
            id: "gap_rescue".into(),
            label: "4. Gap Rescue".into(),
            status: StepStatus::Pending,
            detail: "—".into(),
        },
        PipelineStep {
            id: "translate".into(),
            label: "5. Translate".into(),
            status: StepStatus::Pending,
            detail: "—".into(),
        },
        PipelineStep {
            id: "shorten".into(),
            label: "6. Shorten".into(),
            status: StepStatus::Pending,
            detail: "—".into(),
        },
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerEvent {
    PipelineState {
        state: PipelineState,
    },
    PipelineLog {
        line: String,
    },
    SubtitlesReady {
        cues: Vec<PairedCue>,
        source_srt_path: Option<String>,
        output_srt_path: Option<String>,
    },
    DownloadProgress {
        model_id: String,
        bytes: u64,
        total_bytes: Option<u64>,
        pct: f64,
        done: bool,
        error: Option<String>,
    },
}

pub fn is_srt_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"))
}

pub fn resolve_whisper_model_path(model: &str) -> String {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return whisper_cache_dir()
            .join("ggml-large-v3-turbo-q5_0.bin")
            .to_string_lossy()
            .into_owned();
    }
    let p = Path::new(trimmed);
    if p.is_absolute() || trimmed.contains('/') {
        trimmed.to_string()
    } else {
        whisper_cache_dir()
            .join(trimmed)
            .to_string_lossy()
            .into_owned()
    }
}

pub fn expected_output_paths(req: &PipelineRequest) -> (Option<PathBuf>, PathBuf) {
    let media = Path::new(&req.media_path);
    let parent = media.parent().unwrap_or_else(|| Path::new(""));
    let stem = media
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let srt_input = is_srt_path(&req.media_path);
    let base_stem = if srt_input {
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

    let src_name = if req.whisper_translate {
        format!("{base_stem}.en.srt")
    } else {
        format!("{base_stem}.srt")
    };
    let src_path = if srt_input {
        media.to_path_buf()
    } else if parent.as_os_str().is_empty() {
        PathBuf::from(&src_name)
    } else {
        parent.join(&src_name)
    };

    let out_name = if req.translate_enabled && !req.target_lang.trim().is_empty() {
        format!("{base_stem}.{}.srt", req.target_lang.trim())
    } else {
        src_name
    };
    let out_path = if parent.as_os_str().is_empty() {
        PathBuf::from(out_name)
    } else {
        parent.join(out_name)
    };

    (Some(src_path), out_path)
}

pub fn build_diarize_args(req: &PipelineRequest, out_rttm: &Path) -> Vec<String> {
    let mut args = vec![
        req.media_path.clone(),
        "-o".into(),
        out_rttm.to_string_lossy().into_owned(),
        "--backend".into(),
        req.diarize_backend.clone(),
        "--device".into(),
        req.diarize_device.clone(),
    ];
    if let Some(stream) = req.audio_stream {
        args.push("--audio-stream".into());
        args.push(stream.to_string());
    }
    if req.range_mode == "partial" {
        if let Some(start) = req
            .start
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "00:00:00" && *s != "0")
        {
            args.push("--start".into());
            args.push(start.to_string());
        }
        if req.range_end_mode == "end" {
            if let Some(end) = req.end.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                args.push("--end".into());
                args.push(end.to_string());
            }
        } else if let Some(dur) = req
            .duration
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--duration".into());
            args.push(dur.to_string());
        }
    }
    if let Some(min_s) = req.min_speakers {
        args.push("--min-speakers".into());
        args.push(min_s.to_string());
    }
    if let Some(max_s) = req.max_speakers {
        args.push("--max-speakers".into());
        args.push(max_s.to_string());
    }
    if !req.llm_url.trim().is_empty() {
        args.push("--llm-url".into());
        args.push(req.llm_url.trim().to_string());
    }
    if req.no_unload_llm {
        args.push("--no-unload-llm".into());
    }
    args
}

/// The diarization command: `subs-rs` with the arguments translated by `to_subs_rs_diarize_args`,
/// or `bash <script> ARGS` when the GUI was started with `--diarize-script`.
fn diarize_command(subs_bin: &Path, script: Option<&Path>, script_args: Vec<String>) -> Command {
    match script {
        Some(script) => {
            let mut cmd = Command::new("bash");
            cmd.arg(script).args(script_args);
            cmd
        }
        None => {
            let mut cmd = Command::new(subs_bin);
            cmd.args(to_subs_rs_diarize_args(&script_args));
            cmd
        }
    }
}

/// Translate `diarize_rttm.sh` arguments into `subs-rs --diarize-only` (or, with `--setup-only`,
/// `subs-rs --prepare --diarize-only`) arguments.
pub fn to_subs_rs_diarize_args(script_args: &[String]) -> Vec<String> {
    let mut out = vec!["--diarize-only".to_string()];
    let mut it = script_args.iter();
    while let Some(a) = it.next() {
        let renamed = match a.as_str() {
            "-o" => Some("--out"),
            "--backend" => Some("--diarize-backend"),
            "--device" => Some("--diarize-device"),
            "--model" => Some("--diarize-model"),
            "--batch-size" => Some("--diarize-batch-size"),
            _ => None,
        };
        match (renamed, a.as_str()) {
            (Some(flag), _) => {
                out.push(flag.into());
                out.extend(it.next().cloned());
            }
            (None, "--setup-only") => out.push("--prepare".into()),
            (None, "--no-setup") => out.push("--offline".into()),
            _ => out.push(a.clone()),
        }
    }
    out
}

/// Arguments for `diarize_rttm.sh --setup-only`: install the request's backend if it is missing.
pub fn build_diarize_setup_args(req: &PipelineRequest) -> Vec<String> {
    let mut args = vec![
        "--setup-only".to_string(),
        "--backend".into(),
        req.diarize_backend.clone(),
    ];
    if req.diarize_device.eq_ignore_ascii_case("cpu") {
        args.extend(["--device".into(), "cpu".into()]);
    }
    args
}

/// Add a status line of the GUI's own to the job log and push it to the browser.
async fn push_status_line(
    state_arc: &Arc<Mutex<PipelineState>>,
    events_tx: &broadcast::Sender<ServerEvent>,
    line: &str,
) {
    let snapshot = {
        let mut st = state_arc.lock().await;
        parse_cli_line(&mut st, line);
        st.clone()
    };
    let _ = events_tx.send(ServerEvent::PipelineLog {
        line: line.to_string(),
    });
    let _ = events_tx.send(ServerEvent::PipelineState { state: snapshot });
}

pub fn build_subs_rs_args(req: &PipelineRequest, rttm_path: Option<&Path>) -> Vec<String> {
    let srt_input = is_srt_path(&req.media_path);
    let mut args = vec![req.media_path.clone()];

    if req.range_mode == "partial" {
        if let Some(start) = req
            .start
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "00:00:00" && *s != "0")
        {
            args.push("--start".into());
            args.push(start.to_string());
        }
        if req.range_end_mode == "end" {
            if let Some(end) = req.end.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                args.push("--end".into());
                args.push(end.to_string());
            }
        } else if let Some(dur) = req
            .duration
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--duration".into());
            args.push(dur.to_string());
        }
    }

    if !srt_input {
        if !req.whisper_model.trim().is_empty() {
            args.push("--model".into());
            args.push(resolve_whisper_model_path(&req.whisper_model));
        }
        if !req.lang.trim().is_empty() {
            args.push("--lang".into());
            args.push(req.lang.trim().to_string());
        }
        if req.whisper_translate {
            args.push("--translate".into());
        }
        if let Some(stream) = req.audio_stream {
            args.push("--audio-stream".into());
            args.push(stream.to_string());
        }
        if req.normalize_audio {
            args.push("--normalize-audio".into());
        }
        if req.cpu {
            args.push("--cpu".into());
        }
        if let Some(t) = req.threads {
            args.push("--threads".into());
            args.push(t.max(1).to_string());
        }
        args.push("--beam-size".into());
        args.push(req.beam_size.max(1).to_string());
        args.push("--no-speech-thold".into());
        args.push(format!("{:.2}", req.no_speech_thold.clamp(0.0, 1.0)));
        args.push(format!("--logprob-thold={:.2}", req.logprob_thold));
        args.push("--min-gap".into());
        if req.pass2_rescue {
            args.push(format!("{:.1}", req.min_gap.max(0.0)));
        } else {
            args.push("0".into());
        }
        if let Some(src_w) = req.source_max_chars {
            args.push("--source-max-chars".into());
            args.push(src_w.max(1).to_string());
        }
        args.push("--max-secs".into());
        args.push(format!("{:.2}", req.max_secs.max(0.5)));
        args.push("--cue-gap".into());
        args.push(format!("{:.2}", req.cue_gap.max(0.0)));
        args.push("--turn-gap".into());
        args.push(format!("{:.2}", req.turn_gap.max(0.0)));
        if let Some(rttm) = rttm_path {
            args.push("--diarize-rttm".into());
            args.push(rttm.to_string_lossy().into_owned());
        }
        match req.speaker_style.as_str() {
            "labels" => args.push("--speaker-labels".into()),
            "separate" => args.push("--no-speaker-dashes".into()),
            _ => {}
        }
        if req.no_unload_llm {
            args.push("--no-unload-llm".into());
        }
        if req.pause_llm {
            args.push("--pause-llm".into());
        }
    }

    args.push("--max-lines".into());
    args.push(req.max_lines.max(1).to_string());

    if let Some(mc) = req.max_chars {
        args.push("--max-chars".into());
        args.push(mc.max(1).to_string());
    }

    if req.translate_enabled && !req.target_lang.trim().is_empty() {
        args.push("--to".into());
        args.push(req.target_lang.trim().to_string());
        if !req.llm_url.trim().is_empty() {
            args.push("--llm-url".into());
            args.push(req.llm_url.trim().to_string());
        }
        if let Some(key) = req
            .llm_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            args.push("--llm-key".into());
            args.push(key.to_string());
        }
        if let Some(m) = req
            .llm_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "auto")
        {
            args.push("--llm-model".into());
            args.push(m.to_string());
        }
        if let Some(sm) = req
            .shorten_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "auto")
        {
            args.push("--shorten-model".into());
            args.push(sm.to_string());
        }
        if let Some(cps) = req.cps {
            args.push("--cps".into());
            args.push(format!("{cps:.1}"));
        }
        if req.no_shorten {
            args.push("--no-shorten".into());
        }
        if req.unload_llm_after {
            args.push("--unload-llm-after".into());
        }
    }

    args
}

fn set_step(state: &mut PipelineState, id: &str, status: StepStatus, detail: impl Into<String>) {
    if let Some(step) = state.steps.iter_mut().find(|s| s.id == id) {
        step.status = status;
        step.detail = detail.into();
    }
}

/// Percent of a `Download  45%  (... MB)` progress line from `subs-rs --prepare`.
fn extract_download_pct(line: &str) -> Option<u32> {
    let rest = line.trim().strip_prefix("Download ")?;
    let idx = rest.find('%')?;
    rest[..idx].trim().parse::<u32>().ok()
}

fn extract_leading_pct(line: &str) -> Option<f64> {
    let trimmed = line.trim();
    let idx = trimmed.find('%')?;
    trimmed[..idx].trim().parse::<f64>().ok()
}

fn extract_ratio_pct(line: &str, prefix: &str) -> Option<(usize, usize, f64)> {
    let rest = line.trim().strip_prefix(prefix)?;
    let token = rest.split_whitespace().next()?;
    let (a, b) = token.split_once('/')?;
    let cur: usize = a.parse().ok()?;
    let total: usize = b.parse().ok()?;
    let pct = if total > 0 {
        (cur as f64 / total as f64) * 100.0
    } else {
        0.0
    };
    Some((cur, total, pct))
}

fn extract_in_duration(line: &str) -> Option<String> {
    let (_, after) = line.rsplit_once(" in ")?;
    let dur = after
        .split('(')
        .next()
        .unwrap_or(after)
        .trim()
        .trim_end_matches('.')
        .to_string();
    if dur.is_empty() {
        None
    } else {
        Some(dur)
    }
}

pub fn parse_cli_line(state: &mut PipelineState, line: &str) {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return;
    }

    // Store normal lines, overwriting trailing progress lines so logs stay compact.
    let is_download_tick = trimmed.starts_with("Download ");
    if is_download_tick {
        if let Some(last) = state.logs.last_mut().filter(|l| l.starts_with("Download ")) {
            *last = trimmed.to_string();
        } else {
            state.logs.push(trimmed.to_string());
        }
        let detail = extract_download_pct(trimmed)
            .map(|p| format!("model download {p}%"))
            .unwrap_or_else(|| "model download".into());
        set_step(state, "audio_decode", StepStatus::Active, detail);
        state.vram_handoff = "First run: downloading models".into();
        return;
    }
    if trimmed.starts_with("Downloading ") {
        set_step(state, "audio_decode", StepStatus::Active, "model download");
        state.vram_handoff = "First run: downloading models".into();
    } else if trimmed.starts_with("==> Setting up the ") {
        set_step(state, "diarize", StepStatus::Active, "first-run setup");
        state.vram_handoff = "First run: installing diarization".into();
    } else if trimmed.starts_with("Models ready") {
        set_step(state, "audio_decode", StepStatus::Pending, "");
    }

    let is_progress_tick = (trimmed.ends_with(')') && trimmed.contains('%') && trimmed.len() < 32)
        || (trimmed.starts_with("Translated ") && !trimmed.contains(" in "))
        || (trimmed.starts_with("Shortened ") && !trimmed.contains(" in "));

    if is_progress_tick {
        if let Some(last) = state.logs.last_mut() {
            if last.starts_with("Translated ")
                || last.starts_with("Shortened ")
                || (last.contains('%') && last.len() < 32)
            {
                *last = trimmed.to_string();
            } else {
                state.logs.push(trimmed.to_string());
            }
        } else {
            state.logs.push(trimmed.to_string());
        }
    } else {
        state.logs.push(trimmed.to_string());
        if state.logs.len() > 250 {
            let drain = state.logs.len() - 250;
            state.logs.drain(0..drain);
        }
    }

    if trimmed.starts_with("==> Extracting 16 kHz mono WAV") {
        set_step(state, "audio_decode", StepStatus::Active, "diarize WAV");
        state.progress_pct = state.progress_pct.max(3.0);
    } else if trimmed.starts_with("==> Running pyannote.audio")
        || trimmed.starts_with("==> Running sherpa-onnx")
        || trimmed.starts_with("==> Running DiariZen")
        || trimmed.starts_with("==> Running Nemotron")
    {
        set_step(state, "diarize", StepStatus::Active, "running");
        state.vram_handoff = "Diarizer active on GPU".into();
        state.progress_pct = state.progress_pct.max(8.0);
    } else if let Some(p) = trimmed.strip_prefix("==> Wrote RTTM:") {
        set_step(
            state,
            "diarize",
            StepStatus::Done,
            p.trim().split('/').next_back().unwrap_or("done"),
        );
        state.progress_pct = state.progress_pct.max(15.0);
    } else if trimmed.starts_with("Loaded ") && trimmed.contains("speaker segments") {
        let count = trimmed
            .strip_prefix("Loaded ")
            .and_then(|s| s.split_whitespace().next())
            .unwrap_or("ok");
        set_step(state, "diarize", StepStatus::Done, format!("{count} segs"));
    } else if trimmed.starts_with("Reading audio with ffmpeg") {
        set_step(state, "audio_decode", StepStatus::Active, "decoding");
        state.progress_pct = state.progress_pct.max(16.0);
    } else if trimmed.starts_with("Decoded ") && trimmed.contains(" of audio in ") {
        let dur = extract_in_duration(trimmed).unwrap_or_else(|| "done".into());
        set_step(state, "audio_decode", StepStatus::Done, dur);
        state.progress_pct = state.progress_pct.max(22.0);
    } else if trimmed.starts_with("Reading subtitles from ") {
        set_step(state, "audio_decode", StepStatus::Skipped, "SRT input");
        set_step(state, "diarize", StepStatus::Skipped, "SRT input");
        set_step(state, "whisper_pass1", StepStatus::Skipped, "SRT input");
        set_step(state, "gap_rescue", StepStatus::Skipped, "SRT input");
    } else if trimmed.starts_with("Unloading local llama-swap model(s) to free GPU VRAM") {
        state.vram_handoff = "Unloading llama-swap -> Whisper".into();
    } else if trimmed.starts_with("Loading ") && trimmed.contains(" on the ") {
        set_step(state, "whisper_pass1", StepStatus::Active, "loading model");
        if trimmed.contains("GPU") {
            state.vram_handoff = "Whisper active on GPU".into();
        } else {
            state.vram_handoff = "Whisper active on CPU".into();
        }
        state.progress_pct = state.progress_pct.max(26.0);
    } else if trimmed.starts_with("Transcribing ") {
        set_step(state, "whisper_pass1", StepStatus::Active, "0%");
    } else if let Some(pct) = extract_leading_pct(trimmed) {
        if trimmed.contains("real time") {
            let dur = trimmed
                .split('(')
                .nth(1)
                .and_then(|s| s.split(')').next())
                .unwrap_or("done");
            let rtf = trimmed
                .split('—')
                .nth(1)
                .map(|s| s.trim().replace("real time", "RT"))
                .unwrap_or_default();
            let detail = if rtf.is_empty() {
                dur.to_string()
            } else {
                format!("{dur} · {rtf}")
            };
            set_step(state, "whisper_pass1", StepStatus::Done, detail);
            state.progress_pct = state.progress_pct.max(58.0);
        } else if (0.0..=100.0).contains(&pct) {
            set_step(
                state,
                "whisper_pass1",
                StepStatus::Active,
                format!("{pct:.0}%"),
            );
            state.progress_pct = state.progress_pct.max(26.0 + (pct / 100.0) * 32.0);
        }
    } else if trimmed.starts_with("Gap rescue:") {
        let dur = extract_in_duration(trimmed).unwrap_or_else(|| "done".into());
        let plus = trimmed
            .split('+')
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
            .map(|n| format!("+{n}"))
            .unwrap_or_default();
        let detail = if plus.is_empty() {
            dur
        } else {
            format!("{dur} · {plus}")
        };
        set_step(state, "gap_rescue", StepStatus::Done, detail);
        state.progress_pct = state.progress_pct.max(65.0);
    } else if let Some(path) = trimmed.strip_prefix("Saved source subtitles -> ") {
        let cleaned = path.split(" (").next().unwrap_or(path).trim();
        state.source_srt_path = Some(cleaned.to_string());
        state.vram_handoff = "Whisper unloaded -> LLM active".into();
        state.progress_pct = state.progress_pct.max(68.0);
    } else if trimmed.starts_with("Translating ") && trimmed.contains(" sentence groups") {
        let model_tag = trimmed
            .split(" with ")
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
            .map(|m| m.split('-').next().unwrap_or(m).to_string())
            .unwrap_or_else(|| "LLM".into());
        set_step(
            state,
            "translate",
            StepStatus::Active,
            format!("{model_tag} · 0%"),
        );
        state.vram_handoff = "Whisper unloaded -> LLM active".into();
        state.progress_pct = state.progress_pct.max(70.0);
    } else if let Some((cur, total, pct)) = extract_ratio_pct(trimmed, "Translated ") {
        if let Some(dur) = extract_in_duration(trimmed) {
            set_step(state, "translate", StepStatus::Done, dur);
            state.progress_pct = state.progress_pct.max(88.0);
        } else {
            set_step(
                state,
                "translate",
                StepStatus::Active,
                format!("{cur}/{total}"),
            );
            state.progress_pct = state.progress_pct.max(70.0 + (pct / 100.0) * 18.0);
        }
    } else if trimmed.starts_with("Shortening ") && trimmed.contains("over-budget") {
        set_step(state, "shorten", StepStatus::Active, "starting");
        state.progress_pct = state.progress_pct.max(89.0);
    } else if let Some((cur, total, pct)) = extract_ratio_pct(trimmed, "Shortened ") {
        if let Some(dur) = extract_in_duration(trimmed) {
            set_step(state, "shorten", StepStatus::Done, dur);
            state.progress_pct = state.progress_pct.max(98.0);
        } else {
            set_step(
                state,
                "shorten",
                StepStatus::Active,
                format!("{cur}/{total}"),
            );
            state.progress_pct = state.progress_pct.max(89.0 + (pct / 100.0) * 9.0);
        }
    } else if trimmed.starts_with("Unloading local llama-swap model(s):") {
        state.vram_handoff = "LLM unloaded -> VRAM Free".into();
    } else if let Some(path) = trimmed.strip_prefix("-> ") {
        state.output_srt_path = Some(path.trim().to_string());
    }
}

pub type CompleteCallback =
    Arc<dyn Fn(Vec<PairedCue>, Option<String>, Option<String>) + Send + Sync>;

pub struct PipelineManager {
    state: Arc<Mutex<PipelineState>>,
    cancel_tx: Arc<Mutex<Option<watch::Sender<bool>>>>,
    events_tx: broadcast::Sender<ServerEvent>,
    setup: Arc<Mutex<SetupState>>,
}

/// What the one-time first-run setup has already made ready in this GUI session. Held behind a
/// mutex so two jobs never download the same model or install the same Python venv at once.
#[derive(Debug, Default)]
pub struct SetupState {
    /// Whisper model paths whose files (and the VAD model) are confirmed present.
    models_ready: Vec<String>,
    /// Diarization backends whose Python environment is confirmed installed.
    diarize_ready: Vec<String>,
}

impl PipelineManager {
    pub fn new(events_tx: broadcast::Sender<ServerEvent>) -> Self {
        Self {
            state: Arc::new(Mutex::new(PipelineState::default())),
            cancel_tx: Arc::new(Mutex::new(None)),
            events_tx,
            setup: Arc::new(Mutex::new(SetupState::default())),
        }
    }

    pub async fn snapshot(&self) -> PipelineState {
        self.state.lock().await.clone()
    }

    pub async fn cancel(&self) -> bool {
        if let Some(tx) = self.cancel_tx.lock().await.take() {
            let _ = tx.send(true);
            return true;
        }
        false
    }

    pub async fn start(
        &self,
        req: PipelineRequest,
        subs_bin: PathBuf,
        diarize_script: Option<PathBuf>,
        on_complete: CompleteCallback,
    ) -> Result<PipelineState, String> {
        {
            let guard = self.state.lock().await;
            if guard.status == "running" {
                return Err("A pipeline job is already running".into());
            }
        }
        if !Path::new(&req.media_path).is_file() {
            return Err(format!("Input file not found: {}", req.media_path));
        }

        let srt_input = is_srt_path(&req.media_path);
        let run_diarize = !srt_input
            && req.diarize_enabled
            && req
                .rttm_path
                .as_deref()
                .map(str::trim)
                .is_none_or(str::is_empty);
        let initial_rttm = req
            .rttm_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let preview_args = build_subs_rs_args(&req, initial_rttm.as_deref());
        let command_preview = format!("{} {}", subs_bin.display(), preview_args.join(" "));

        let mut init_state = PipelineState {
            status: "running".into(),
            progress_pct: 1.0,
            elapsed_secs: 0.0,
            vram_handoff: if srt_input {
                "SRT input -> LLM".into()
            } else {
                "Preparing GPU...".into()
            },
            command_preview,
            steps: default_steps(),
            logs: Vec::new(),
            source_srt_path: None,
            output_srt_path: None,
            error: None,
        };
        if srt_input {
            set_step(&mut init_state, "audio_decode", StepStatus::Skipped, "SRT");
            set_step(&mut init_state, "diarize", StepStatus::Skipped, "SRT");
            set_step(&mut init_state, "whisper_pass1", StepStatus::Skipped, "SRT");
            set_step(&mut init_state, "gap_rescue", StepStatus::Skipped, "SRT");
        } else {
            if !run_diarize && initial_rttm.is_none() {
                set_step(&mut init_state, "diarize", StepStatus::Skipped, "off");
            } else if initial_rttm.is_some() {
                set_step(&mut init_state, "diarize", StepStatus::Done, "attached");
            }
            if !req.pass2_rescue {
                set_step(&mut init_state, "gap_rescue", StepStatus::Skipped, "off");
            }
        }
        if !req.translate_enabled {
            set_step(&mut init_state, "translate", StepStatus::Skipped, "off");
            set_step(&mut init_state, "shorten", StepStatus::Skipped, "off");
        } else if req.no_shorten {
            set_step(&mut init_state, "shorten", StepStatus::Skipped, "skipped");
        }

        let (cancel_tx, mut cancel_rx) = watch::channel(false);
        *self.cancel_tx.lock().await = Some(cancel_tx);
        *self.state.lock().await = init_state.clone();
        let _ = self.events_tx.send(ServerEvent::PipelineState {
            state: init_state.clone(),
        });

        let state_arc = Arc::clone(&self.state);
        let cancel_arc = Arc::clone(&self.cancel_tx);
        let setup_arc = Arc::clone(&self.setup);
        let events_tx = self.events_tx.clone();

        tokio::spawn(async move {
            let t0 = Instant::now();
            let mut active_rttm = initial_rttm;

            let mut run_error: Option<String> = None;
            let mut cancelled = false;

            // First-run setup, at most once per model/backend and never twice at the same time:
            // download missing Whisper/VAD models (`subs-rs --prepare`) and install the
            // diarization backend's Python environment (`diarize_rttm.sh --setup-only`), streaming
            // their progress into the job log. The server keeps serving requests meanwhile.
            {
                let mut setup = setup_arc.lock().await;
                let model_path = resolve_whisper_model_path(&req.whisper_model);
                if !srt_input && !setup.models_ready.contains(&model_path) {
                    push_status_line(
                        &state_arc,
                        &events_tx,
                        "Checking ffmpeg and the Whisper/VAD models (missing ones download once) ...",
                    )
                    .await;
                    let mut cmd = Command::new(&subs_bin);
                    cmd.args(["--prepare", "--model", model_path.as_str()])
                        .stdout(Stdio::piped())
                        .stderr(Stdio::piped());
                    let preview = log_preview(&cmd);
                    match run_streaming_command(
                        cmd,
                        "setup",
                        &preview,
                        t0,
                        &state_arc,
                        &events_tx,
                        &mut cancel_rx,
                    )
                    .await
                    {
                        CommandOutcome::Success => setup.models_ready.push(model_path),
                        CommandOutcome::Cancelled => cancelled = true,
                        CommandOutcome::Failed(msg) => {
                            run_error = Some(format!("Model setup failed: {msg}"));
                            let mut st = state_arc.lock().await;
                            set_step(&mut st, "audio_decode", StepStatus::Error, "model setup");
                        }
                    }
                }
                let backend = req.diarize_backend.trim().to_string();
                if run_diarize
                    && !cancelled
                    && run_error.is_none()
                    && !setup.diarize_ready.contains(&backend)
                {
                    let mut cmd = diarize_command(
                        &subs_bin,
                        diarize_script.as_deref(),
                        build_diarize_setup_args(&req),
                    );
                    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
                    let preview = log_preview(&cmd);
                    match run_streaming_command(
                        cmd,
                        "diarize-setup",
                        &preview,
                        t0,
                        &state_arc,
                        &events_tx,
                        &mut cancel_rx,
                    )
                    .await
                    {
                        CommandOutcome::Success => setup.diarize_ready.push(backend),
                        CommandOutcome::Cancelled => cancelled = true,
                        CommandOutcome::Failed(msg) => {
                            run_error = Some(format!("Diarization setup failed: {msg}"));
                            let mut st = state_arc.lock().await;
                            set_step(&mut st, "diarize", StepStatus::Error, "setup failed");
                        }
                    }
                }
            }

            // Optional Step 0: Run scripts/diarize_rttm.sh when enabled and no RTTM is attached.
            if run_diarize && !cancelled && run_error.is_none() {
                let media_p = Path::new(&req.media_path);
                let out_rttm = media_p.with_extension("rttm");
                let mut cmd = diarize_command(
                    &subs_bin,
                    diarize_script.as_deref(),
                    build_diarize_args(&req, &out_rttm),
                );
                cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
                if let Some(tok) = req
                    .hf_token
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    cmd.env("HF_TOKEN", tok);
                }

                // Log the command that actually runs: `subs-rs --diarize-only ...`, or
                // `bash <script> ...` with --diarize-script.
                let diar_preview = log_preview(&cmd);

                match run_streaming_command(
                    cmd,
                    "diarize",
                    &diar_preview,
                    t0,
                    &state_arc,
                    &events_tx,
                    &mut cancel_rx,
                )
                .await
                {
                    CommandOutcome::Success => {
                        active_rttm = Some(out_rttm);
                    }
                    CommandOutcome::Cancelled => {
                        cancelled = true;
                    }
                    CommandOutcome::Failed(msg) => {
                        run_error = Some(format!("Diarization failed: {msg}"));
                        let mut st = state_arc.lock().await;
                        set_step(&mut st, "diarize", StepStatus::Error, "failed");
                    }
                }
            }

            if !cancelled && run_error.is_none() {
                let args = build_subs_rs_args(&req, active_rttm.as_deref());
                let mut cmd = Command::new(&subs_bin);
                cmd.args(&args)
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());

                let subs_bin_str = subs_bin.to_string_lossy().into_owned();
                let subs_preview = format_command_for_log(&subs_bin_str, &args);

                match run_streaming_command(
                    cmd,
                    "subs-rs",
                    &subs_preview,
                    t0,
                    &state_arc,
                    &events_tx,
                    &mut cancel_rx,
                )
                .await
                {
                    CommandOutcome::Success => {}
                    CommandOutcome::Cancelled => {
                        cancelled = true;
                    }
                    CommandOutcome::Failed(msg) => {
                        run_error = Some(msg);
                    }
                }
            }

            *cancel_arc.lock().await = None;
            let (expected_src, expected_out) = expected_output_paths(&req);

            let (final_state, loaded_cues, src_p, out_p) = {
                let mut st = state_arc.lock().await;
                st.elapsed_secs = t0.elapsed().as_secs_f64();
                if cancelled {
                    st.status = "cancelled".into();
                    st.error = Some("Cancelled by user".into());
                    (st.clone(), Vec::new(), None, None)
                } else if let Some(err) = run_error {
                    st.status = "error".into();
                    st.error = Some(err);
                    (st.clone(), Vec::new(), None, None)
                } else {
                    st.status = "done".into();
                    st.progress_pct = 100.0;
                    if req.unload_llm_after || !req.translate_enabled {
                        st.vram_handoff = "VRAM Free".into();
                    }
                    for s in &mut st.steps {
                        if s.status == StepStatus::Active {
                            s.status = StepStatus::Done;
                        }
                    }

                    let src_path = st
                        .source_srt_path
                        .as_ref()
                        .map(PathBuf::from)
                        .or(expected_src)
                        .filter(|p| p.is_file());
                    let out_path = st
                        .output_srt_path
                        .as_ref()
                        .map(PathBuf::from)
                        .unwrap_or(expected_out);

                    let src_cues = src_path
                        .as_ref()
                        .and_then(|p| std::fs::read_to_string(p).ok())
                        .and_then(|raw| parse_srt(&raw).ok())
                        .unwrap_or_default();
                    let tgt_cues = if req.translate_enabled && out_path.is_file() {
                        std::fs::read_to_string(&out_path)
                            .ok()
                            .and_then(|raw| parse_srt(&raw).ok())
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };

                    let cps = req
                        .cps
                        .unwrap_or_else(|| crate::srt::default_cps_for_lang(&req.target_lang));
                    let paired = pair_cues(&src_cues, &tgt_cues, cps);
                    let sp = src_path.map(|p| p.to_string_lossy().into_owned());
                    let op = out_path
                        .is_file()
                        .then(|| out_path.to_string_lossy().into_owned());
                    st.source_srt_path = sp.clone();
                    st.output_srt_path = op.clone();
                    (st.clone(), paired, sp, op)
                }
            };

            let _ = events_tx.send(ServerEvent::PipelineState { state: final_state });
            if !loaded_cues.is_empty() {
                on_complete(loaded_cues.clone(), src_p.clone(), out_p.clone());
                let _ = events_tx.send(ServerEvent::SubtitlesReady {
                    cues: loaded_cues,
                    source_srt_path: src_p,
                    output_srt_path: out_p,
                });
            }
        });

        Ok(init_state)
    }
}

enum CommandOutcome {
    Success,
    Cancelled,
    Failed(String),
}

/// `format_command_for_log` for a command that is ready to run (its program and arguments).
fn log_preview(cmd: &Command) -> String {
    let std_cmd = cmd.as_std();
    let program = std_cmd.get_program().to_string_lossy().into_owned();
    let args: Vec<String> = std_cmd
        .get_args()
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    format_command_for_log(&program, &args)
}

fn format_command_for_log(program: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(program);
    let mut redact_next = false;
    for arg in args {
        if redact_next {
            parts.push("***");
            redact_next = false;
        } else if arg == "--llm-key" {
            parts.push(arg.as_str());
            redact_next = true;
        } else if arg.starts_with("--llm-key=") {
            parts.push("--llm-key=***");
        } else {
            parts.push(arg.as_str());
        }
    }
    parts.join(" ")
}

fn extract_failure_summary(logs: &[String], status_desc: &str) -> String {
    const KEYWORDS: &[&str] = &[
        "subs-rs:",
        "error",
        "failed",
        "exception",
        "not found",
        "missing",
        "hf_token",
        "permission denied",
        "no such file",
    ];
    let is_content_line = |l: &&String| {
        let t = l.trim();
        !t.is_empty() && !t.starts_with("$ ")
    };
    if let Some(matched) = logs.iter().rev().filter(is_content_line).find(|l| {
        let lower = l.to_ascii_lowercase();
        KEYWORDS.iter().any(|kw| lower.contains(kw))
    }) {
        return matched.clone();
    }
    logs.iter()
        .rev()
        .find(is_content_line)
        .cloned()
        .unwrap_or_else(|| format!("exited with {status_desc}"))
}

async fn read_stream_chunks<R: AsyncRead + Unpin>(
    mut reader: R,
    is_stderr: bool,
    tx: tokio::sync::mpsc::UnboundedSender<(bool, String)>,
) {
    let mut buf = [0u8; 2048];
    let mut pending = Vec::new();
    loop {
        match reader.read(&mut buf).await {
            Ok(0) => break,
            Ok(n) => {
                for &b in &buf[..n] {
                    if b == b'\n' || b == b'\r' {
                        if !pending.is_empty() {
                            let line = String::from_utf8_lossy(&pending).into_owned();
                            pending.clear();
                            let _ = tx.send((is_stderr, line));
                        }
                    } else {
                        pending.push(b);
                    }
                }
            }
            Err(_) => break,
        }
    }
    if !pending.is_empty() {
        let line = String::from_utf8_lossy(&pending).into_owned();
        let _ = tx.send((is_stderr, line));
    }
}

async fn run_streaming_command(
    mut cmd: Command,
    tag: &str,
    cmd_preview: &str,
    t0: Instant,
    state_arc: &Arc<Mutex<PipelineState>>,
    events_tx: &broadcast::Sender<ServerEvent>,
    cancel_rx: &mut watch::Receiver<bool>,
) -> CommandOutcome {
    eprintln!("[{tag}] $ {cmd_preview}");
    let cmd_log_line = format!("$ {cmd_preview}");
    {
        let mut st = state_arc.lock().await;
        st.logs.push(cmd_log_line.clone());
        if st.logs.len() > 250 {
            let drain = st.logs.len() - 250;
            st.logs.drain(0..drain);
        }
    }
    let _ = events_tx.send(ServerEvent::PipelineLog { line: cmd_log_line });

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[{tag}] could not spawn process: {e}");
            return CommandOutcome::Failed(format!("could not spawn process: {e}"));
        }
    };

    let (line_tx, mut line_rx) = tokio::sync::mpsc::unbounded_channel();
    if let Some(stdout) = child.stdout.take() {
        let tx = line_tx.clone();
        tokio::spawn(async move { read_stream_chunks(stdout, false, tx).await });
    }
    if let Some(stderr) = child.stderr.take() {
        let tx = line_tx.clone();
        tokio::spawn(async move { read_stream_chunks(stderr, true, tx).await });
    }
    drop(line_tx);

    loop {
        tokio::select! {
            _ = cancel_rx.changed() => {
                if *cancel_rx.borrow() {
                    let _ = child.kill().await;
                    return CommandOutcome::Cancelled;
                }
            }
            maybe_line = line_rx.recv() => {
                match maybe_line {
                    Some((is_stderr, line)) => {
                        if is_stderr {
                            eprintln!("[{tag}] {line}");
                        } else {
                            println!("[{tag}] {line}");
                        }
                        let snapshot = {
                            let mut st = state_arc.lock().await;
                            st.elapsed_secs = t0.elapsed().as_secs_f64();
                            parse_cli_line(&mut st, &line);
                            st.clone()
                        };
                        let _ = events_tx.send(ServerEvent::PipelineLog { line });
                        let _ = events_tx.send(ServerEvent::PipelineState { state: snapshot });
                    }
                    None => break,
                }
            }
        }
    }

    match child.wait().await {
        Ok(status) if status.success() => CommandOutcome::Success,
        Ok(status) => {
            eprintln!("[{tag}] exited with {status}");
            let st = state_arc.lock().await;
            let last_err = extract_failure_summary(&st.logs, &status.to_string());
            CommandOutcome::Failed(last_err)
        }
        Err(e) => CommandOutcome::Failed(format!("wait failed: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_req() -> PipelineRequest {
        PipelineRequest {
            media_path: "/movies/The.Miser.1980.mp4".into(),
            audio_stream: Some(0),
            range_mode: "partial".into(),
            start: Some("00:00:00".into()),
            range_end_mode: "duration".into(),
            duration: Some("10m".into()),
            end: None,
            lang: "fr".into(),
            whisper_model: "ggml-large-v3-turbo-q5_0.bin".into(),
            cpu: false,
            whisper_translate: false,
            normalize_audio: true,
            pass2_rescue: true,
            min_gap: 8.0,
            beam_size: 1,
            no_speech_thold: 0.8,
            logprob_thold: -1.5,
            source_max_chars: Some(36),
            max_chars: Some(18),
            max_lines: 2,
            max_secs: 4.5,
            cue_gap: 0.45,
            turn_gap: 0.25,
            threads: Some(4),
            diarize_enabled: true,
            rttm_path: None,
            diarize_backend: "pyannote".into(),
            diarize_device: "auto".into(),
            min_speakers: Some(2),
            max_speakers: Some(10),
            speaker_style: "dashes".into(),
            hf_token: None,
            translate_enabled: true,
            target_lang: "ja".into(),
            llm_url: "http://127.0.0.1:9931/v1".into(),
            llm_key: None,
            llm_model: Some("hy-mt2-1.8b-q4_k_m".into()),
            shorten_model: Some("qwen3.5-4b-q4_k_m".into()),
            cps: Some(6.0),
            no_shorten: false,
            no_unload_llm: false,
            pause_llm: true,
            unload_llm_after: true,
        }
    }

    #[test]
    fn build_subs_rs_args_maps_all_flags() {
        let req = sample_req();
        let args = build_subs_rs_args(&req, Some(Path::new("/movies/The.Miser.1980.rttm")));
        assert!(args.contains(&"--duration".to_string()));
        assert!(args.contains(&"10m".to_string()));
        assert!(args.contains(&"--normalize-audio".to_string()));
        assert!(args.contains(&"--logprob-thold=-1.50".to_string()));
        assert!(args.contains(&"--diarize-rttm".to_string()));
        assert!(args.contains(&"--pause-llm".to_string()));
        assert!(args.contains(&"--unload-llm-after".to_string()));
        assert!(args.contains(&"--to".to_string()));
        assert!(args.contains(&"ja".to_string()));
        assert!(args.contains(&"--llm-model".to_string()));
        assert!(args.contains(&"hy-mt2-1.8b-q4_k_m".to_string()));
        assert!(args.contains(&"--shorten-model".to_string()));
        assert!(args.contains(&"qwen3.5-4b-q4_k_m".to_string()));
        assert!(!args.contains(&"--speaker-labels".to_string()));
    }

    #[test]
    fn build_subs_rs_args_for_srt_skips_whisper_flags() {
        let mut req = sample_req();
        req.media_path = "/movies/film.fr.srt".into();
        let args = build_subs_rs_args(&req, None);
        assert!(!args.contains(&"--beam-size".to_string()));
        assert!(!args.contains(&"--normalize-audio".to_string()));
        assert!(args.contains(&"--to".to_string()));

        let (src, out) = expected_output_paths(&req);
        assert_eq!(src.unwrap(), PathBuf::from("/movies/film.fr.srt"));
        assert_eq!(out, PathBuf::from("/movies/film.ja.srt"));
    }

    #[test]
    fn first_run_download_and_setup_lines_update_steps_compactly() {
        let mut st = PipelineState::default();
        parse_cli_line(
            &mut st,
            "Downloading ggml-large-v3-turbo-q5_0.bin (574 MB) from https://x ...",
        );
        parse_cli_line(&mut st, "  Download   5%  (28.7 MB / 574.0 MB)");
        parse_cli_line(&mut st, "  Download  10%  (57.4 MB / 574.0 MB)");
        assert_eq!(
            st.logs.len(),
            2,
            "progress lines replace each other: {:?}",
            st.logs
        );
        let step = st.steps.iter().find(|s| s.id == "audio_decode").unwrap();
        assert_eq!(step.status, StepStatus::Active);
        assert_eq!(step.detail, "model download 10%");
        // Not mistaken for Whisper's own `NN%` transcription progress.
        let w = st.steps.iter().find(|s| s.id == "whisper_pass1").unwrap();
        assert_eq!(w.status, StepStatus::Pending);

        parse_cli_line(
            &mut st,
            "==> Setting up the nemotron diarization environment (one-time ...)",
        );
        let d = st.steps.iter().find(|s| s.id == "diarize").unwrap();
        assert_eq!(d.status, StepStatus::Active);
    }

    #[test]
    fn diarize_runs_through_subs_rs_without_bash() {
        let req: PipelineRequest = serde_json::from_str(
            r#"{"media_path":"/m/film.mp4","audio_stream":1,"min_speakers":2,"diarize_device":"cpu"}"#,
        )
        .unwrap();
        let args = to_subs_rs_diarize_args(&build_diarize_args(&req, Path::new("/m/film.rttm")));
        assert_eq!(args[0], "--diarize-only");
        let at = |flag: &str| {
            args.iter()
                .position(|x| x == flag)
                .map(|i| args[i + 1].as_str())
        };
        assert_eq!(args[1], "/m/film.mp4");
        assert_eq!(at("--out"), Some("/m/film.rttm"));
        assert_eq!(at("--diarize-backend"), Some("nemotron"));
        assert_eq!(at("--diarize-device"), Some("cpu"));
        assert_eq!(at("--audio-stream"), Some("1"));
        assert_eq!(at("--min-speakers"), Some("2"));
        assert!(!args
            .iter()
            .any(|a| a == "--backend" || a == "-o" || a == "--device"));

        let setup = to_subs_rs_diarize_args(&build_diarize_setup_args(&req));
        assert_eq!(
            setup,
            [
                "--diarize-only",
                "--prepare",
                "--diarize-backend",
                "nemotron",
                "--diarize-device",
                "cpu"
            ]
        );
        let cmd = diarize_command(Path::new("/bin/subs-rs"), None, vec!["--setup-only".into()]);
        assert_eq!(cmd.as_std().get_program(), "/bin/subs-rs");
        let cmd = diarize_command(Path::new("/bin/subs-rs"), Some(Path::new("d.sh")), vec![]);
        assert_eq!(cmd.as_std().get_program(), "bash");
    }

    #[test]
    fn diarize_setup_args_name_backend_and_cpu() {
        let mut req: PipelineRequest =
            serde_json::from_str(r#"{"media_path":"/m/film.mp4"}"#).unwrap();
        assert_eq!(
            build_diarize_setup_args(&req),
            ["--setup-only", "--backend", "nemotron"]
        );
        req.diarize_device = "cpu".into();
        assert!(build_diarize_setup_args(&req).ends_with(&["--device".into(), "cpu".into()]));
    }

    #[test]
    fn diarize_defaults_to_token_free_nemotron_backend() {
        let req: PipelineRequest = serde_json::from_str(r#"{"media_path":"/m/film.mp4"}"#).unwrap();
        assert_eq!(req.diarize_backend, "nemotron");
        let args = build_diarize_args(&req, Path::new("/m/film.rttm"));
        let pos = args.iter().position(|a| a == "--backend").unwrap();
        assert_eq!(args[pos + 1], "nemotron");

        let mut st = PipelineState::default();
        parse_cli_line(
            &mut st,
            "==> Running Nemotron 3 Diarization (nvidia/Nemotron-3-Diarization) -> /m/film.rttm ...",
        );
        let step = st.steps.iter().find(|s| s.id == "diarize").unwrap();
        assert_eq!(step.status, StepStatus::Active);
    }

    #[test]
    fn build_diarize_args_includes_stream_range_and_speakers() {
        let req = sample_req();
        let args = build_diarize_args(&req, Path::new("/movies/out.rttm"));
        assert!(args.contains(&"--audio-stream".to_string()));
        assert!(args.contains(&"--duration".to_string()));
        assert!(args.contains(&"--min-speakers".to_string()));
        assert!(args.contains(&"--max-speakers".to_string()));
        assert!(args.contains(&"--llm-url".to_string()));
    }

    #[test]
    fn parse_cli_line_tracks_full_pipeline_lifecycle() {
        let mut st = PipelineState::default();
        parse_cli_line(&mut st, "Reading audio with ffmpeg (00:00-10:00) ...");
        assert_eq!(st.steps[0].status, StepStatus::Active);

        parse_cli_line(&mut st, "  Decoded 10.0 min of audio in 0.80s");
        assert_eq!(st.steps[0].status, StepStatus::Done);
        assert_eq!(st.steps[0].detail, "0.80s");

        parse_cli_line(
            &mut st,
            "Unloading local llama-swap model(s) to free GPU VRAM: hy-mt2-1.8b-q4_k_m ...",
        );
        assert!(st.vram_handoff.contains("Unloading"));

        parse_cli_line(
            &mut st,
            "Loading ggml-large-v3-turbo-q5_0.bin on the GPU (CUDA) ...",
        );
        assert_eq!(st.steps[2].status, StepStatus::Active);
        assert!(st.vram_handoff.contains("Whisper active"));

        parse_cli_line(&mut st, "  45%  (6.20s)");
        assert_eq!(st.steps[2].detail, "45%");

        parse_cli_line(&mut st, "  100%  (14.20s) — 42.0x real time");
        assert_eq!(st.steps[2].status, StepStatus::Done);
        assert!(st.steps[2].detail.contains("42.0x RT"));

        parse_cli_line(
            &mut st,
            "  Gap rescue: +4 cues from 2/3 non-silent gaps (>= 8.0s) in 3.10s",
        );
        assert_eq!(st.steps[3].status, StepStatus::Done);
        assert!(st.steps[3].detail.contains("3.10s"));

        parse_cli_line(&mut st, "Saved source subtitles -> /movies/a.srt (0.01s)");
        assert_eq!(st.source_srt_path.as_deref(), Some("/movies/a.srt"));

        parse_cli_line(
            &mut st,
            "Translating 24 sentence groups (48 cues) -> Japanese with hy-mt2-1.8b-q4_k_m (Hy-MT2, stage 1/2) ...",
        );
        assert_eq!(st.steps[4].status, StepStatus::Active);

        parse_cli_line(&mut st, "  Translated 24/24 groups (48 cues) in 18.40s");
        assert_eq!(st.steps[4].status, StepStatus::Done);

        parse_cli_line(
            &mut st,
            "Shortening 6/48 over-budget cues for movie reading speed with qwen3.5-4b-q4_k_m ...",
        );
        assert_eq!(st.steps[5].status, StepStatus::Active);

        parse_cli_line(&mut st, "  Shortened 6/6 in 6.20s (5 updated)");
        assert_eq!(st.steps[5].status, StepStatus::Done);

        parse_cli_line(&mut st, "-> /movies/a.ja.srt");
        assert_eq!(st.output_srt_path.as_deref(), Some("/movies/a.ja.srt"));
    }

    #[test]
    fn log_preview_shows_the_real_diarize_command() {
        let req: PipelineRequest = serde_json::from_str(r#"{"media_path":"/m/film.mp4"}"#).unwrap();
        let args = build_diarize_args(&req, Path::new("/m/film.rttm"));
        let cmd = diarize_command(Path::new("/bin/subs-rs"), None, args.clone());
        assert!(log_preview(&cmd).starts_with("/bin/subs-rs --diarize-only /m/film.mp4"));
        let cmd = diarize_command(Path::new("/bin/subs-rs"), Some(Path::new("d.sh")), args);
        assert!(log_preview(&cmd).starts_with("bash d.sh /m/film.mp4 -o /m/film.rttm"));
        let mut cmd = Command::new("subs-rs");
        cmd.args(["--llm-key", "sk-secret"]);
        assert_eq!(log_preview(&cmd), "subs-rs --llm-key ***");
    }

    #[test]
    fn format_command_for_log_redacts_llm_key() {
        let args = vec![
            "movie.mp4".into(),
            "--to".into(),
            "ja".into(),
            "--llm-key".into(),
            "sk-secret-value".into(),
            "--llm-key=sk-inline-secret".into(),
        ];
        let formatted = format_command_for_log("subs-rs", &args);
        assert!(formatted.contains("--llm-key ***"));
        assert!(formatted.contains("--llm-key=***"));
        assert!(!formatted.contains("sk-secret-value"));
        assert!(!formatted.contains("sk-inline-secret"));
    }

    #[test]
    fn extract_failure_summary_finds_case_insensitive_errors_and_falls_back() {
        let logs = vec![
            "$ bash scripts/diarize_rttm.sh movie.mp4".into(),
            "==> Extracting 16 kHz mono WAV".into(),
            "HF_TOKEN is required for pyannote.audio".into(),
            "done cleaning up".into(),
        ];
        assert_eq!(
            extract_failure_summary(&logs, "exit status: 1"),
            "HF_TOKEN is required for pyannote.audio"
        );

        let generic = vec![
            "$ bash scripts/diarize_rttm.sh movie.mp4".into(),
            "unexpected state 42".into(),
        ];
        assert_eq!(
            extract_failure_summary(&generic, "exit status: 1"),
            "unexpected state 42"
        );

        let cmd_only = vec!["$ bash scripts/diarize_rttm.sh movie.mp4".into()];
        assert_eq!(
            extract_failure_summary(&cmd_only, "exit status: 1"),
            "exited with exit status: 1"
        );
    }
}
