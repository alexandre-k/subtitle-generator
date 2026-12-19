# ARCHITECTURE

Compact technical specification for `subs-rs` (keep `ARCHITECTURE.md` + `STATUS.md` < 200 lines total).

## Repository Layout
- `Cargo.toml` (18 lines): `subs-rs` v0.1.0, Rust 2021. Deps: `whisper-rs = "0.16"` (`whisper-rs-sys 0.15.0`), `clap = "4"` (`derive`), `serde_json = "1"`. Features: `default = []`, `cuda`, `vulkan`. Release: `lto = "thin"`.
- `src/main.rs` (517 lines): CLI, `ffmpeg` audio loader, Whisper inference (scoped for VRAM release), token-to-cue pipeline, SRT writer, output path resolver, end-to-end/per-step `TimedStep` + `fmt_dur` reporter, unit tests.
- `src/translate.rs` (975 lines): OpenAI-compatible (`llama-swap`) HTTP client via `curl`, SRT parser, model discovery/alias resolution, `HyMt`/`PlamoTranslate`/`Chat` pipelines, movie reading-speed budgets, kinsoku 2-line wrapper, per-stage timing, unit tests.
- `setup.sh` (118 lines): Distrobox `cuda-dev` provisioning, readiness log streaming, host Cargo-config isolation, CUDA build, model download, `~/.local/bin/subs-rs` wrapper (with `SUBS_RS_LAUNCH_NS`), and stage/total timing.

## Data Pipeline
```text
Video/Audio -> load_audio() (ffmpeg f32le 16kHz mono) -> WhisperContext/State [dropped here]
            -> tokens_to_words() -> build_cues() -> (save <stem>.srt if --to)
  OR  .srt  -> translate::parse_srt()
  [if --to] -> translate_and_shorten() (llama-swap /v1: Chat 1-pass OR MT stage 1 + Chat shorten stage 2)
            -> wrap_cue_text() -> format_srt() -> write <stem>.<lang>.srt
```

## Module Map
### `src/main.rs`
- `Args`: `<MEDIA>`, `-m/--model`, `--lang` (`"auto"`), `--translate`, `--to`, `--llm-url` (`$LLM_URL` or `http://127.0.0.1:${LLM_PORT:-9931}/v1`), `--llm-model`, `--shorten-model`, `--llm-key`, `--no-shorten`, `--max-chars` (default `22` for `ja`/`zh`/`ko`, `42` otherwise), `-o/--out`, `--cpu`, `-t/--threads` (default `4` on GPU, all cores on `--cpu`).
- `load_audio(path)`: `ffmpeg -nostdin -loglevel error -i <path> -vn -ac 1 -ar 16000 -f f32le -` piped into `Vec<f32>`.
- `no_space_script(s)` (`pub(crate)`): Matches Ja/Zh (`0x3040..=0x30FF`, `0x4E00..=0x9FFF`, `0x3400..=0x4DBF`, `0xF900..=0xFAFF`) and Th/Km/Lo/My (`0x0E00..=0x0E7F`, `0x1780..=0x17FF`, `0x0E80..=0x0EFF`, `0x1000..=0x109F`). Hangul excluded (uses spaces).
- `tokens_to_words` / `build_cues` / `ts`: Drops `[_`/`<|` tokens; `t0`/`t1` centiseconds -> seconds; groups into `<= 2` lines, splits on pause `> 0.8s`, duration `> 6.0s`, or sentence end on last line; clamps min `0.7s` visibility and `next_start - 0.05s` non-overlap.
- `default_output_path`: Strips trailing lang suffix only on `.srt` inputs (`movie.en.srt` + `--to ja` -> `movie.ja.srt`); preserves dots in media stems (`movie.2020.mp4` -> `movie.2020.en.srt`).
- `run` / `TimedStep` / `fmt_dur`: Scopes `WhisperContext`/`WhisperState` so GPU VRAM frees before calling `llama-swap`; saves source `<stem>.srt` before translating; records per-step durations (including optional `SUBS_RS_LAUNCH_NS` launcher overhead) and prints a final `Timing:` + `Total` breakdown (and elapsed time on error).

### `src/translate.rs`
- `LlmConfig` / `default_llm_url` / `normalize_base_url` / `resolve_api_key`: Key lookup order: `--llm-key` -> `$OPENAI_API_KEY` -> `$LLM_HOME/api-key` (unless `LLM_NO_KEY` or `no-key`).
- `parse_lang` / `is_cjk_code` / `parse_srt`: Supports BOM, `\r\n`, comma or dot ms separators.
- `ModelKind { HyMt, PlamoTranslate, Chat }`, `classify_model`, `resolve_model_name`: Maps aliases (`plamo3-*` -> `plamo-3-translate-*`, `gemma4-*` -> `gemma-4-*`) + prefix match against `/v1/models`.
- `auto_pick_translation_model` / `auto_pick_shorten_model`: Excludes `embedding`/`reranker`/`glm-ocr`. For `ja`, prefers `plamo-3-translate-8b`/`2b`, then `hy-mt2-7b`/`1.8b`, then chat models. Shortener picks only `Chat` (`qwen3.5-4b`, `gemma-4-e2b`, `qwen3.5-2b`, ...).
- `LlmClient` (`curl` via `Command`): For Qwen3.5/3.6/4 without `:`, tries `<model>:fast`, falling back on HTTP 400/404 to `chat_template_kwargs.enable_thinking = false`.
- `translate_and_shorten`:
  - `Chat`: Batches of `10` cues + `2` prior pairs, combined translate+condense prompt; per-cue fallback on missing `[i]`; safety-net shorten pass on same model.
  - `HyMt`: Tencent contextual user-only prompt with `2` prior `src -> tgt` pairs.
  - `PlamoTranslate`: Multi-turn `(user, assistant)` context + `chat_template_kwargs.target_lang` (and `source_lang` when known).
  - Stage 2 (MT only): Shortens only cues where `visible_chars > budget`, retrying once if `> max_chars * 2`; keeps Stage 1 text if shorter result is empty or longer.
- `cue_char_limit` / `wrap_cue_text`: Budget = `clamp(ceil(dur * cps), floor, max_chars*2)` (`cps`: `8.0` CJK / `18.0` other; `floor`: `12` / `22`). Balanced 2-line wrap with Japanese kinsoku avoidance.

## Hardcoded Constants & Container Boundary
- Audio: `16000` Hz, mono, `f32le`. Whisper: `Greedy { best_of: 1 }`, `token_timestamps = true`, `no_context = true`, `n_threads = --threads` (default `avail.clamp(1, 4)` on GPU, `avail` on `--cpu`).
- Cues: `max_lines = 2`, `max_secs = 6.0`, `gap = 0.8`, min display `0.7s`, pad `0.05s`.
- Translation: `BATCH_SIZE = 10`, `CONTEXT_CUES = 2`, `temperature = 0.2`, `curl` connect timeout `10s` / max time `600s`.
- `setup.sh`: Distrobox `cuda-dev` (`nvidia/cuda:*-devel-ubuntu24.04`), waits for `container_setup_done` with live `podman logs`, exports `CMAKE_CUDA_ARCHITECTURES=86` and overrides host `~/.cargo/config.toml` (`sccache`/`mold`). Distrobox shares host network so `127.0.0.1:9931` reaches `llama-swap`.
