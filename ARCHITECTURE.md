# ARCHITECTURE

Compact technical specification for `subs-rs` (keep `ARCHITECTURE.md` + `STATUS.md` < 200 lines total).

## Repository Layout
- `Cargo.toml` (20 lines): `subs-rs` v0.1.0, Rust 2021. Deps: `whisper-rs = "0.16"` (`whisper-rs-sys 0.15.0`), `clap = "4"` (`derive`), `serde_json = "1"`, `reqwest = "0.12"` (`blocking`, `json`, `rustls-tls`). Features: `default = []`, `cuda`, `vulkan`, `metal`. Release: `lto = "thin"`.
- `src/main.rs`: CLI, `ffmpeg` audio loader, time-range slicing, Whisper Pass 1 + Pass 2 gap rescue (scoped with `GpuVramGuard`), segment hallucination filtering, `merge_split_numbers`, RTTM onset tightening & diarization (`parse_rttm`, `tighten_words_with_rttm`, `assign_speakers`), balanced orphan-free cue builder (`build_cues_with_turns`), SRT writer, `TimedStep` + `fmt_dur`, unit tests.
- `src/models.rs`: Whisper/VAD model folder (`dirs::cache_dir()/whisper-cpp`, legacy `~/.cache/whisper-cpp` if the model is there), known Hugging Face URLs, `ensure_model` (offline error or download), `download_file` (`<file>.lock` `flock`, `.part` + rename, size check, full-line progress every 5% / 25 MB), unit tests with a local HTTP server.
- `src/deps.rs`: `ffmpeg -decoders` check (missing vs. no `eac3`) with install hints for Fedora Atomic (`rpm-ostree`), Fedora (`dnf` + RPM Fusion), Debian/Ubuntu, Arch, macOS (`brew`), Windows (`winget`), unit tests.
- `src/gpu.rs`: Cross-process advisory GPU lock (`$SUBS_RS_GPU_LOCK` / `$HOME/.cache/subs-rs/gpu-vram.lock`) and synchronous local `llama-swap` unload/pause/resume guard (`GpuVramGuard`, `acquire_for_whisper`, `acquire_lock_only`, `unload_llama_swap`), unit tests.
- `src/translate.rs`: OpenAI-compatible (`llama-swap`) HTTP client via `reqwest::blocking::Client`, SRT parser, model discovery/alias resolution, `HyMt`/`PlamoTranslate`/`Chat` pipelines, sentence-group merging/re-splitting, dialogue & `[S<n>]` label preservation, tightened reading-speed budgets, script-aware wrapping, unit tests.
- `scripts/diarize_rttm.sh`: Helper extracting matching 16 kHz mono WAV (with optional `--start`/`--duration`/`--end`), acquiring the shared GPU lock and unloading local `llama-swap`, and generating RTTM via Nemotron 3 Diarization (default, token-free, Transformers offline mode, bf16 on Ampere+, 60 s log-mel blocks to cap RAM, OOM -> CPU, `< 0.3s` gap merge / `< 0.15s` blip drop), DiariZen (token-free, `--batch-size 8`, OOM -> smaller batch -> CPU), `sherpa-onnx` Python API (CPU, models from GitHub releases), or legacy `pyannote.audio` 3.1 (`HF_TOKEN`).
- `diarize_rttm.sh` bootstrap: `ensure_backend` import-checks the backend's venv and, if missing, runs `setup_diarize.sh --backend X` under `flock ~/.cache/subs-rs/diarize-setup.lock` (re-checked after the lock); `--setup-only` stops there, `--no-setup` / `SUBS_RS_OFFLINE` errors instead; checks `ffmpeg` before extracting.
- `scripts/setup_diarize.sh`: One-time venv per backend: `nemotron` (default, `~/.venvs/nemotron`, Python 3.12 via `uv`, current torch from the index matching `nvidia-smi`'s CUDA version: 13.x -> PyPI, 12.x -> cu128, `--cpu`, `--torch-index`; `transformers>=5.27.1`) `diarizen` (`~/.venvs/diarizen`, Python 3.10, torch 2.1.1 cu121, pinned commit) or `sherpa-onnx` (`~/.venvs/sherpa-onnx`, CPU); model prefetch.
- `setup.sh` (154 lines): Host-preflighted Distrobox `cuda-dev` provisioning, readiness log streaming, host Cargo-config isolation, CUDA build of the CLI plus the GUI build (no model downloads), `~/.local/bin/subs-rs-gui` launcher, toolbox-safe `~/.local/bin/subs-rs` wrapper (with `SUBS_RS_LAUNCH_NS` and `flatpak-spawn --host`/`distrobox-host-exec` fallback), host `ffmpeg` `eac3` warning, and stage/total timing.

## Data Pipeline
```text
Video/Audio -> load_audio() (ffmpeg f32le 16kHz mono, -map, optional dynaudnorm)
            -> WhisperContext/State: Pass 1 + Pass 2 gap rescue [dropped here for VRAM]
            -> tokens_to_words() -> merge_split_numbers() -> drop_words_outside_speech(VAD ∪ RTTM)
            -> [assign_speakers(RTTM)] -> build_cues_with_turns() (+ merge_dialogue_turns)
            -> suspicious-zero warn -> (save <stem>.srt if --to)
  OR  .srt  -> translate::parse_srt()
  [if --to] -> translate_and_shorten() (group_into_sentences -> llama-swap /v1 -> split_translated_group -> shorten)
            -> wrap_cue_text(max_lines) -> format_srt() -> write <stem>.<lang>.srt
```

## Module Map
### `src/main.rs`
- `Args`: `<MEDIA>`, `-m/--model`, `--lang` (`"auto"`), `--translate`, `--audio-stream`, `--start`/`--from`, `--duration`, `--end`, `--normalize-audio`, `--no-speech-thold` (`0.8`), `--logprob-thold` (`-1.5`), `--beam-size` (`1`), `--min-gap` (`8.0`), `--to`, `--llm-url`, `--llm-model`, `--shorten-model`, `--llm-key`, `--no-shorten`, `--max-chars` (with `--to`: `18` CJK / `36` other; else source width), `--source-max-chars` (`22` CJK / `36` other), `--max-secs` (`4.5`), `--max-lines` (`2`), `--cps`, `--cue-gap` (`0.45`), `--turn-gap` (`0.25`), `--no-speaker-dashes`, `--diarize-rttm`, `--speaker-labels`, `-o/--out`, `--cpu`, `--no-unload-llm`, `--pause-llm`, `--unload-llm-after`, `-t/--threads`.
- `TimeRange` / `parse_time_spec` / `resolve_time_range` / `slice_rttm_segments` / `finalize_slice_cues` / `filter_cues_by_range`: Parses `MM:SS`, `HH:MM:SS`, seconds, and unit suffixes (`10m`, `1h30m`, `500ms`); seeks/trims `ffmpeg`, slices/shifts RTTM segments (`±0.5s` pad), clamps trailing cue ends and shifts cues back to media timestamps, and filters `.srt` inputs (`>= 0.25s` straddle threshold).
- `resolve_source_max_chars` / `resolve_target_max_chars`: Decouples source/target widths; when `--lang auto` and `--source-max-chars` is omitted, resolves source width from Whisper's `detected_lang` right before building cues.
- `load_audio(path, audio_stream, normalize_audio, range)`: `ffmpeg -nostdin -loglevel error [-ss <s.ms>] -i <path> [-map 0:a:<idx>] [-t <d.ms>] -vn -ac 1 -ar 16000 [-af dynaudnorm=f=150:g=15:m=10] -f f32le -`.
- `no_space_script(s)` (`pub(crate)`): Matches Ja/Zh (`0x3040..=0x30FF`, `0x4E00..=0x9FFF`, `0x3400..=0x4DBF`, `0xF900..=0xFAFF`) and Th/Km/Lo/My (`0x0E00..=0x0E7F`, `0x1780..=0x17FF`, `0x0E80..=0x0EFF`, `0x1000..=0x109F`). Hangul excluded (uses spaces).
- `tokens_to_words` / `merge_split_numbers` / `find_suspicious_zero_cues`: Tracks `char::is_whitespace` (incl. `\u{202F}`), merges split thousands groups (`"1" + "\u{202F}000" -> "1000"`, `"1," + "000" -> "1,000"`) without touching sentence-ending years (`"1980."`), and warns on standalone `"000"` / `",000"` / `".000"` (up to 10 timestamps).
- `parse_rttm` / `assign_speakers`: Validates `--diarize-rttm` before Whisper; parses sorted `(start, end, speaker)` rows; assigns words by max summed overlap, `<= 0.5s` midpoint drift fallback, `last_spk` continuity, and single-word flicker smoothing (`< 0.35s`, neighbor gaps `< 0.3s`).
- `detect_speech_vad` / `combine_speech` / `drop_words_outside_speech`: Silero VAD via `WhisperVadContext` (CPU; threshold `0.35`, min speech `150ms`, min silence `300ms`, pad `200ms`) unioned with RTTM speech; words keep if `>= 25%` (any overlap for `< 0.25s` words) touches speech padded `0.3s`. Same intervals gate segments (`seg_overlaps_speech`) and Pass 2 windows; Pass 2 uses `temperature_inc = 0`. `--no-vad` disables; debug WAVs only with `SUBS_RS_DEBUG_WAV=1`.
- `merge_dialogue_turns`: After orphan absorption, merges two adjacent single-speaker cues from different speakers into `- a\n- b` when both end an utterance, each fits `max_chars`, gap `<= 1.2s`, span `<= min(1.5 * max_secs, 7s)`, the first does not continue an earlier sentence, and `--speaker-labels`/`--no-speaker-dashes`/`--max-lines 1` are off.
- `build_cues_with_turns` / `rescue_missing_gaps` / `enforce_cue_timing`: Flushes on `pause > cue_gap`, `dur > max_secs`, sentence end (ignoring ellipses & abbreviations) on `pause >= turn_gap` or last line, and speaker changes (`pause >= turn_gap`, last line, `--no-speaker-dashes`, `--speaker-labels`, or `--max-lines 1`); else inserts `- ` turns when fitting `max_chars`. Shares one `speaker_map` (`[S1]`, `[S2]`, ...) across Pass 1 and Pass 2.
- `default_output_path`: Strips trailing lang suffix only on `.srt` inputs (`movie.en.srt` + `--to ja` -> `movie.ja.srt`); preserves dots in media stems (`movie.2020.mp4` -> `movie.2020.en.srt`).
- `run` / `TimedStep` / `fmt_dur`: Declares `GpuVramGuard` before `WhisperContext`/`WhisperState` so Whisper VRAM frees before resuming `llama-swap` and releasing `gpu-vram.lock`; acquires GPU lock during local `--to` translation (with optional `--unload-llm-after`); records per-step durations and prints a final `Timing:` + `Total` breakdown.

### `src/gpu.rs`
- `gpu_lock_path` / `llama_swap_root_url` / `is_local_url` / `parse_running_models`: Resolves `$SUBS_RS_GPU_LOCK` (default `$HOME/.cache/subs-rs/gpu-vram.lock`, shared across host and `cuda-dev`), strips `/v1` from `--llm-url`, and guards unload calls to local hosts only (`127.0.0.1`, `localhost`, `[::1]`, `0.0.0.0`).
- `GpuVramGuard` / `acquire_for_whisper` / `acquire_lock_only` / `unload_llama_swap`: Uses stdlib `File::lock()` (`flock`), probes `GET /running`, unloads via `POST /api/models/unload` (fallback `GET /unload`), polls until empty + `200ms` CUDA settle, and optionally calls `POST /api/models/pause` + `Drop` `POST /api/models/resume`. See [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md).

### `src/translate.rs`
- `LlmConfig` (`target_cps: Option<f64>`, `max_lines: usize`) / `default_llm_url` / `normalize_base_url` / `resolve_api_key`: Key lookup order: `--llm-key` -> `$OPENAI_API_KEY` -> `$LLM_HOME/api-key` (unless `LLM_NO_KEY` or `no-key`).
- `parse_lang` / `is_cjk_code` (case-insensitive) / `parse_srt`: Supports BOM, `\r\n`, comma or dot ms separators.
- `ModelKind { HyMt, PlamoTranslate, Chat }`, `classify_model`, `resolve_model_name`: Maps aliases (`plamo3-*` -> `plamo-3-translate-*`, `gemma4-*` -> `gemma-4-*`) + prefix match against `/v1/models`.
- `auto_pick_translation_model` / `auto_pick_shorten_model`: Excludes `embedding`/`reranker`/`glm-ocr`. For `ja`, prefers `plamo-3-translate-8b`/`2b`, then `hy-mt2-7b`/`1.8b`, then chat models. Shortener picks only `Chat` (`qwen3.5-4b`, `gemma-4-e2b`, `qwen3.5-2b`, ...).
- `LlmClient` (`reqwest::blocking::Client`): Persistent keep-alive HTTP client with `rustls-tls`. For Qwen3.5/3.6/4 without `:`, tries `<model>:fast`, falling back on HTTP 400/404 to `chat_template_kwargs.enable_thinking = false`.
- `translate_and_shorten`:
  - `Chat`: Batches of `10` cues + `2` prior pairs, combined translate+condense prompt; per-cue fallback on missing `[i]`; safety-net shorten pass on same model.
  - `HyMt`: Tencent contextual user-only prompt with `2` prior `src -> tgt` pairs.
  - `PlamoTranslate`: Multi-turn `(user, assistant)` context + `chat_template_kwargs.target_lang` (and `source_lang` when known).
  - Stage 2 (MT only): Shortens cues where `visible_chars > budget`, retrying once with `budget.saturating_sub(3).max(8)` whenever `candidate > budget`; keeps previous text if result is empty or not strictly shorter.
- `group_into_sentences` / `split_translated_group`: Keeps dashed dialogue cues (`- ...\n- ...`) and differing `[S<n>] ` labels isolated; strips labels before LLM calls and re-attaches verbatim. `split_translated_group` splits unless `total_chars + label_len <= max_chars && span <= 4.0s`.
- `cue_char_limit` / `group_char_limit` / `wrap_cue_text`: Budget = `clamp(ceil(dur * cps), floor, max_chars * max_lines)` (`cps`: `6.0` CJK / `15.0` other, override via `--cps`; `floor`: `10` / `18`). Group budget uses group span instead of summing floored cues. `wrap_cue_text` flattens to 1 line when `max_lines == 1`, preserves dashed turns and `[S<n>] ` prefixes, avoids breaking numbers (`is_inside_number`), and applies script-aware punctuation + Japanese kinsoku rules.

## Hardcoded Constants & Container Boundary
- Audio: `16000` Hz, mono, `f32le`. Whisper Pass 1: tunable (`no_speech_thold=0.8`, `logprob_thold=-1.5`, `beam_size=1`), `no_context = true`; Pass 2 gap rescue: `BeamSearch(5)`, `no_speech=0.95`, `logprob=-2.0`, `entropy=2.8`, `25s` windows + `1s` pad, silence RMS `< 0.002`, soft `tanh` boost toward `0.08` (max `8x`).
- Cues: `max_lines = 2`, `max_secs = 4.5`, `cue_gap = 0.45`, `turn_gap = 0.25`, min display `0.7s`, pad `0.05s`.
- Translation: `BATCH_SIZE = 10`, `CONTEXT_CUES = 2`, `MAX_SENTENCE_GAP_SECS = 0.8`, `MAX_GROUP_CUES = 5`, `temperature = 0.2`, `reqwest` connect timeout `10s` / request timeout `600s`.
- `setup.sh`: Run from the host (checks for `podman`/`docker`/`lilipod`). Provisions Distrobox `cuda-dev` (`nvidia/cuda:*-devel-ubuntu24.04`), waits for `container_setup_done` with live `podman logs`, exports `CMAKE_CUDA_ARCHITECTURES=86`, overrides host `~/.cargo/config.toml` (`sccache`/`mold`), and warns if host `ffmpeg` lacks `eac3`. The generated `~/.local/bin/subs-rs` wrapper delegates via `flatpak-spawn --host` (or `distrobox-host-exec`) when run inside a toolbox/container and falls back to `$HOME/.local/bin/distrobox` when `PATH` is minimal. Distrobox shares host network so `127.0.0.1:9931` reaches `llama-swap`.
