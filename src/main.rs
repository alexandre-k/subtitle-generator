//! subs-rs: speech -> .srt subtitles with whisper.cpp, on the GPU when built with `--features cuda`.
//! Optional LLM translation & movie-subtitle shortening via OpenAI-compatible server (e.g. llama-swap).
//!
//!   subs-rs movie.mkv                         -> movie.srt (language detected)
//!   subs-rs movie.mkv --lang ja --max-chars 22
//!   subs-rs movie.mkv --translate             -> movie.en.srt (English from any language)
//!   subs-rs movie.mkv --to ja                 -> movie.srt + movie.ja.srt (via llama-swap)
//!   subs-rs movie.srt --to ja --llm-model plamo3-8b

mod translate;

use clap::Parser;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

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
    media: PathBuf,
    /// Whisper model file (ggml .bin)
    #[arg(short, long, default_value_t = default_model())]
    model: String,
    /// Spoken language code (ja, en, es, th, ...); default: detect
    #[arg(long, default_value = "auto")]
    lang: String,
    /// English subtitles via Whisper, whatever the spoken language
    #[arg(long)]
    translate: bool,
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
    /// Characters per line, max 2 lines (default: 22 for ja/zh, 42 otherwise)
    #[arg(long)]
    max_chars: Option<usize>,
    /// Output .srt (default: next to the input)
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Run Whisper on the CPU even if a GPU build
    #[arg(long)]
    cpu: bool,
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
    let home = std::env::var("HOME").unwrap_or_default();
    format!("{home}/.cache/whisper-cpp/ggml-large-v3-turbo-q5_0.bin")
}

#[derive(Clone, Debug)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub space_before: bool,
}

/// Decode any media to 16 kHz mono f32 samples with ffmpeg (what Whisper expects).
fn load_audio(path: &Path) -> Result<Vec<f32>, String> {
    let mut child = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run ffmpeg ({e}); install it in this container"))?;
    let mut bytes = Vec::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() || bytes.is_empty() {
        return Err(format!(
            "ffmpeg could not read the audio of {}",
            path.display()
        ));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

/// Scripts written without spaces between words: every token is its own unit and is joined without a space.
pub(crate) fn no_space_script(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(c as u32,
        0x3040..=0x30FF | 0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | // Japanese, Chinese
        0x0E00..=0x0E7F | 0x1780..=0x17FF | 0x0E80..=0x0EFF | 0x1000..=0x109F)
    }) // Thai, Khmer, Lao, Burmese
}

/// Whisper tokens (sub-words with times in 10 ms units) -> words.
pub fn tokens_to_words(tokens: &[(String, i64, i64)]) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    for (text, t0, t1) in tokens {
        if text.starts_with("[_") || text.starts_with("<|") || text.is_empty() {
            continue; // special tokens (timestamps, language tags)
        }
        let (start, end) = (*t0 as f64 / 100.0, *t1 as f64 / 100.0);
        let leading_space = text.starts_with(' ');
        let cjk = no_space_script(text);
        match words.last_mut() {
            Some(w) if !leading_space && !cjk && !no_space_script(&w.text) => {
                w.text.push_str(text); // continuation of the same word
                w.end = end;
            }
            _ => words.push(Word {
                text: text.trim().to_string(),
                start,
                end,
                space_before: leading_space,
            }),
        }
    }
    words.retain(|w| !w.text.is_empty());
    words
}

/// Group words into subtitles: at most `max_lines` lines of `max_chars`, split at pauses and sentence ends.
pub fn build_cues(
    words: &[Word],
    max_chars: usize,
    max_lines: usize,
    max_secs: f64,
    gap: f64,
) -> Vec<(f64, f64, String)> {
    let mut cues = Vec::new();
    let (mut lines, mut line, mut first, mut last): (Vec<String>, String, Option<f64>, f64) =
        (vec![], String::new(), None, 0.0);
    let flush = |cues: &mut Vec<(f64, f64, String)>,
                 lines: &mut Vec<String>,
                 line: &mut String,
                 first: &mut Option<f64>,
                 last: f64| {
        if !line.is_empty() {
            lines.push(std::mem::take(line));
        }
        if let Some(s) = first.take() {
            cues.push((s, last, lines.join("\n")));
        }
        lines.clear();
    };
    for w in words {
        if let Some(s) = first {
            if w.start - last > gap || w.end - s > max_secs {
                flush(&mut cues, &mut lines, &mut line, &mut first, last);
            }
        }
        let sep = if line.is_empty() || !w.space_before {
            ""
        } else {
            " "
        };
        let cand_len = line.chars().count() + sep.len() + w.text.chars().count();
        if cand_len > max_chars && !line.is_empty() {
            if lines.len() + 1 >= max_lines {
                flush(&mut cues, &mut lines, &mut line, &mut first, last);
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
        last = w.end;
        let ends_sentence = w.text.ends_with(['.', '?', '!', '。', '？', '！']);
        if ends_sentence && lines.len() + 1 >= max_lines {
            flush(&mut cues, &mut lines, &mut line, &mut first, last);
        }
    }
    flush(&mut cues, &mut lines, &mut line, &mut first, last);
    // no overlaps; every subtitle visible for at least 0.7 s when there is room
    let n = cues.len();
    for i in 0..n {
        let next = if i + 1 < n {
            cues[i + 1].0
        } else {
            cues[i].1 + 2.0
        };
        let (s, e) = (cues[i].0, cues[i].1);
        cues[i].1 = if next > s {
            e.max(s + 0.7).min(next - 0.05)
        } else {
            e
        };
    }
    cues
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
    if let Err(e) = run(&a, launch_overhead, main_t0) {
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
    if !a.media.is_file() {
        return Err(format!("not found: {}", a.media.display()));
    }
    let is_srt_input = a
        .media
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("srt"));
    let target = a.to.as_deref().map(translate::parse_lang);
    let max_chars = a.max_chars.unwrap_or_else(|| {
        if target
            .as_ref()
            .is_some_and(|(code, _)| translate::is_cjk_code(code))
        {
            22
        } else {
            42
        }
    });
    let whisper_max_chars = a.max_chars.unwrap_or(42);

    if is_srt_input && target.is_none() {
        return Err(
            "input is already an .srt file; pass --to <lang> (e.g. --to ja) to translate it".into(),
        );
    }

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
        eprintln!("Reading subtitles from {} ...", a.media.display());
        let raw = std::fs::read_to_string(&a.media)
            .map_err(|e| format!("could not read {}: {e}", a.media.display()))?;
        let cues = translate::parse_srt(&raw)?;
        let read_secs = t_read.elapsed().as_secs_f64();
        eprintln!("  Loaded {} cues in {}", cues.len(), fmt_dur(read_secs));
        steps.push(TimedStep {
            name: "Reading SRT",
            secs: read_secs,
            detail: format!("{} cues", cues.len()),
        });
        let src = if a.lang != "auto" {
            Some(a.lang.clone())
        } else {
            None
        };
        (cues, src, None)
    } else {
        if !Path::new(&a.model).is_file() {
            return Err(format!(
                "model not found: {} (download it with the setup script, or pass --model)",
                a.model
            ));
        }
        let gpu = cfg!(any(feature = "cuda", feature = "vulkan")) && !a.cpu;
        let device_label = if gpu {
            if cfg!(feature = "cuda") {
                "GPU (CUDA)"
            } else {
                "GPU (Vulkan)"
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
        eprintln!("Reading audio with ffmpeg ...");
        let audio = load_audio(&a.media)?;
        let audio_secs = t_audio.elapsed().as_secs_f64();
        let dur = audio.len() as f64 / 16000.0;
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

        // Scope Whisper state/context so GPU VRAM is freed before llama-swap loads an LLM.
        let (tokens, lang, load_secs, transcribe_secs) = {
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

            let mut p = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
            p.set_language(Some(&a.lang));
            p.set_translate(a.translate);
            p.set_token_timestamps(true);
            p.set_no_context(true); // avoids the repeated-line loops Whisper can fall into on long films
            let avail = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let n_threads = resolve_threads(a.threads, gpu, avail);
            p.set_n_threads(n_threads);
            p.set_print_progress(false);
            p.set_print_realtime(false);
            p.set_print_timestamps(false);
            p.set_print_special(false);
            let t0 = Instant::now();
            p.set_progress_callback_safe(move |pct: i32| {
                eprint!("\r  {pct:3}%  ({})   ", fmt_dur(t0.elapsed().as_secs_f64()));
            });
            eprintln!(
                "Transcribing {:.1} min of audio ({n_threads} CPU threads) ...",
                dur / 60.0
            );
            state
                .full(p, &audio)
                .map_err(|e| format!("transcription failed: {e:?}"))?;

            let mut tokens = Vec::new();
            for seg in state.as_iter() {
                for i in 0..seg.n_tokens() {
                    if let Some(t) = seg.get_token(i) {
                        let d = t.token_data();
                        tokens.push((
                            t.to_str_lossy().map(|s| s.into_owned()).unwrap_or_default(),
                            d.t0,
                            d.t1,
                        ));
                    }
                }
            }
            let transcribe_secs = t0.elapsed().as_secs_f64();
            let lang =
                whisper_rs::get_lang_str(state.full_lang_id_from_state()).map(str::to_string);
            (tokens, lang, load_secs, transcribe_secs)
        };
        let rtf = dur / transcribe_secs.max(0.001);
        eprintln!(
            "\r  100%  ({}) — {:.1}x real time",
            fmt_dur(transcribe_secs),
            rtf
        );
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

        let t_cues = Instant::now();
        let words = tokens_to_words(&tokens);
        let cues = build_cues(&words, whisper_max_chars, 2, 6.0, 0.8);
        let cues_secs = t_cues.elapsed().as_secs_f64();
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
        default_output_path(&a.media, a.translate, target.as_ref().map(|(c, _)| *c))
    });

    if let Some((tgt_code, tgt_name)) = target {
        if !is_srt_input {
            let src_out = default_output_path(&a.media, a.translate, None);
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
}
