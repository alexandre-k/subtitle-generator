# STATUS

LLM handoff snapshot for `subs-rs` (keep `ARCHITECTURE.md` + `STATUS.md` < 200 lines total).

## Snapshot
- **Version:** `0.1.0` — working CUDA release binary (`target/release/subs-rs`, `~/.local/bin/subs-rs`) + `llama-swap` translation & shortening.
- **Workspace state:** Not a Git repository (no `.git`). Release build & unit tests verified inside `cuda-dev` (0 warnings, 10/10 tests pass).
- **Dependencies:** `whisper-rs 0.16.0`, `clap 4`, `serde_json 1` (locked in `Cargo.lock`).

## Implemented & Working
- Video/audio -> `.srt` CLI via `ffmpeg` stdout piping and `whisper.cpp` (`cuda`, `vulkan`, or `--cpu`).
- Loop-free long-form Whisper inference (`no_context = true`, greedy decoding, token timestamps, progress callback).
- Script-aware BPE sub-word joining and non-overlapping 2-line cue segmentation (`0.7s` min display, `0.05s` pad).
- `.srt` input mode (`subs-rs movie.srt --to ja`) skipping Whisper.
- `llama-swap` OpenAI-compatible translation (`--to <lang>`) with model auto-pick, short aliases (`plamo3-2b`, `plamo3-8b`, `hy-mt2-7b`, ...), `HyMt` / `PlamoTranslate` / `Chat` prompt routing, and Qwen `:fast` thinking suppression.
- Movie reading-speed shortening: combined 1-pass for chat models (`qwen3.5*`, `gemma-4*`); synchronous Stage 2 chat pass for MT-only models (`hy-mt2*`, `plamo3*`), plus Japanese kinsoku-aware 2-line wrapping.
- VRAM handoff: Whisper context/state drop before calling `llama-swap`, and source `<stem>.srt` is saved first.
- End-to-end & per-step timing (`TimedStep`, `fmt_dur`, `SUBS_RS_LAUNCH_NS` launcher hook, and `setup.sh` `$SECONDS` breakdown) across all CLI and setup commands.
- `setup.sh`: live `podman pull` progress, waits for `container_setup_done` with live logs, isolates container Cargo from host `~/.cargo/config.toml` (`sccache`/`mold`), prints per-stage and total timing.
- Unit tests (`10/10` pass): `english_words_and_lines`, `japanese_has_no_spaces`, `timestamps`, `duration_formatting`, `output_paths`, `parse_srt_handles_crlf_and_multiline`, `model_resolution_and_classification`, `clean_output_strips_thinking_and_added_quotes`, `numbered_batch_parsing_and_fallback_detection`, `cue_budget_and_japanese_kinsoku_wrapping`.

## Known Limitations & Watchouts
- **End-to-end live `llama-swap` smoke test not yet run:** All translation/shortening logic is unit-tested and compiled cleanly, but not yet exercised against a live running `llama-swap` instance + real `.mp4`/`.srt`.
- **Multi-byte UTF-8 split across BPE tokens:** `run()` uses `t.to_str_lossy()` per Whisper token; split multi-byte chars (rare, mainly CJK) become `U+FFFD`. Fix: accumulate raw bytes before UTF-8 decoding.
- **Full-audio RAM buffering:** `load_audio()` loads the full decoded track into `Vec<f32>` (~220 MiB/hour).
- **Hardcoded GPU arch:** `setup.sh` sets `CMAKE_CUDA_ARCHITECTURES=86` (RTX 3050 Ti).
- **`setup.sh` calls `~/avatar.sh gpu-on`:** That may prompt for `sudo` in non-interactive shells; rebuild directly via `distrobox enter cuda-dev -- ... cargo build --release --offline --features cuda` when the GPU is already on.
- **Batch shortening/translation on small chat models:** If a 2B model ignores `[N]` markers, `subs-rs` falls back cue-by-cue automatically (slower but alignment-safe).
- **PLaMo-3 template note:** `plamo-3-translate-*` relies on `chat_template_kwargs.target_lang` and `llama-server --jinja` (which `llm.sh` enables). Not yet tested with a downloaded PLaMo-3 GGUF on disk.

## Build & Verification Commands
- Unit tests + release CUDA build (no sudo prompt):
  `distrobox enter cuda-dev -- bash -lc 'set -e; . "$HOME/.cargo/env"; cd /home/alex/Documents/subs-rs; export CMAKE_CUDA_ARCHITECTURES=86 CUDA_PATH=/usr/local/cuda CARGO_BUILD_RUSTC_WRAPPER="" RUSTC_WRAPPER="" RUSTFLAGS="" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=cc; cargo test --offline && cargo build --release --offline --features cuda'`
- Full setup (container + model + launcher): `./setup.sh` (or `./setup.sh --rebuild`).
- Live translation test: `subs-rs sample.srt --to ja --llm-model hy-mt2-1.8b-q4_k_m`

## Next Steps
1. Run `git init` and add `.gitignore` (`/target`).
2. Smoke-test `subs-rs movie.srt --to ja` against live `llama-swap` with `hy-mt2-1.8b-q4_k_m`, `qwen3.5-4b-q4_k_m`, and `gemma-4-e2b-it-q4_k_m`; tune prompts/CPS budgets if needed.
3. Verify `plamo-3-translate-*` `chat_template_kwargs` once downloaded into `~/.cache/llama/`.
4. Fix byte-level BPE UTF-8 decoding in `src/main.rs` (`to_bytes()` instead of per-token `to_str_lossy()`).
5. Auto-detect GPU compute capability in `setup.sh` via `nvidia-smi --query-gpu=compute_cap`.
