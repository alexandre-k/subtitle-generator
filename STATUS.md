# STATUS

LLM handoff snapshot for `subs-rs` (keep `ARCHITECTURE.md` + `STATUS.md` < 200 lines total).

## Snapshot
- **Version:** `0.1.0` — working CUDA release binary (`target/release/subs-rs`, `~/.local/bin/subs-rs`) + `llama-swap` translation & shortening.
- **Workspace state:** Git repository (`master`). `Cargo.toml` and `rustfmt.toml` unchanged (no Python/ONNX linked into Rust binary).
- **Dependencies:** `whisper-rs 0.16.0`, `clap 4`, `serde_json 1`, `reqwest 0.12` (locked in `Cargo.lock`).

## Implemented & Working
- Video/audio -> `.srt` CLI via `ffmpeg` stdout piping (`-map 0:a:<idx>`, optional `dynaudnorm`) and `whisper.cpp` (`cuda`, `vulkan`, `metal`, or `--cpu`).
- Two-pass Whisper inference: Pass 1 (`--no-speech-thold`, `--logprob-thold`, `--beam-size`, `no_context = true`) + Pass 2 gap rescue (`--min-gap`, `BeamSearch(5)`, soft `tanh` boost, hallucination filter).
- Decoupled source/target widths (`--source-max-chars`, `--max-chars`, auto-detected CJK width `22`, target `18` CJK / `36` other), `--max-secs 4.5`, `--max-lines` (`>= 1`), and `--cps`.
- v2 number/turn baseline in `src/main.rs`: `char::is_whitespace` (`\u{202F}`), `merge_split_numbers`, `find_suspicious_zero_cues` warning, abbreviation/ellipsis-aware sentence detection, `--cue-gap 0.45`, `--turn-gap 0.25`, `--no-speaker-dashes`.
- Multilingual RTTM diarization (`--diarize-rttm`, `--speaker-labels`, `parse_rttm`, `tighten_words_with_rttm`, `assign_speakers`, `build_cues_with_turns`) shared across Pass 1 and Pass 2, with segment hallucination filtering, punctuation attachment, balanced orphan-tail absorption, and `scripts/diarize_rttm.sh` (`--start`/`--duration`/`--end`, `pyannote.audio`, `sherpa-onnx`).
- `.srt` input mode (`subs-rs movie.srt --to ja`) skipping Whisper.
- Partial time-range selection (`--start`/`--from`, `--duration`, `--end`) across media, RTTM diarization, and `.srt` translation, keeping `.srt` timestamps synced to the original media timeline.
- Automated GPU VRAM handoff (`src/gpu.rs` + `scripts/diarize_rttm.sh`): cross-process `flock` (`$HOME/.cache/subs-rs/gpu-vram.lock`) and synchronous local `llama-swap` unload before Whisper / `pyannote` CUDA (`--no-unload-llm`, `--pause-llm`, `--unload-llm-after`); Whisper context/state drop before calling `llama-swap`. See [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md).
- End-to-end & per-step timing (`TimedStep`, `fmt_dur`, `SUBS_RS_LAUNCH_NS`, `setup.sh`).
- `llama-swap` OpenAI-compatible translation (`--to <lang>`) with model auto-pick, aliases, `HyMt`/`PlamoTranslate`/`Chat` routing, Qwen `:fast` thinking suppression, span-based `group_budgets`, tightened `split_translated_group` (orphan-fragment guard), retry whenever `candidate > budget`, and preserved dashed turns + `[S<n>]` labels.

## Known Limitations & Watchouts
- **Live end-to-end diarization + `llama-swap` test pending:** Unit tests cover RTTM parsing/alignment, turn cues, budgets, and label preservation; `sherpa-onnx` CLI flags in `scripts/diarize_rttm.sh` are marked placeholders because `sherpa-onnx` is not installed locally.
- **Acoustic voice cluster drift:** Long films (whispering, shouting, phone calls) can split/merge speaker clusters; default `- ` dashes + separate cues are recommended for movies while `--speaker-labels` fits interviews/debugging.
- **Multi-byte UTF-8 split across BPE tokens:** `run()` uses `t.to_str_lossy()` per Whisper token; split multi-byte chars (rare, mainly CJK) become `U+FFFD`. Fix: accumulate raw bytes before UTF-8 decoding.
- **Full-audio RAM buffering:** `load_audio()` loads the full decoded track into `Vec<f32>` (~220 MiB/hour).
- **Hardcoded GPU arch:** `setup.sh` sets `CMAKE_CUDA_ARCHITECTURES=86` (RTX 3050 Ti).
- **Batch shortening/translation on small chat models:** If a 2B model ignores `[N]` markers, `subs-rs` falls back cue-by-cue automatically (slower but alignment-safe).
- **PLaMo-3 template note:** `plamo-3-translate-*` relies on `chat_template_kwargs.target_lang` and `llama-server --jinja` (which `llm.sh` enables). Not yet tested with a downloaded PLaMo-3 GGUF on disk.

## Build & Verification Commands
- Unit tests + release CUDA build (no sudo prompt):
  `distrobox enter cuda-dev -- bash -lc 'set -e; . "$HOME/.cargo/env"; cd /home/alex/Documents/subs-rs; export CMAKE_CUDA_ARCHITECTURES=86 CUDA_PATH=/usr/local/cuda CARGO_BUILD_RUSTC_WRAPPER="" RUSTC_WRAPPER="" RUSTFLAGS="" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=cc; cargo test --offline && cargo build --release --offline --features cuda'`
- Full setup (container + model + launcher): `./setup.sh` (or `./setup.sh --rebuild`).
- Live translation test: `subs-rs sample.srt --to ja --llm-model hy-mt2-1.8b-q4_k_m`

## Next Steps
1. Run `cargo fmt --all -- --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`, and `./setup.sh`.
2. Smoke-test `subs-rs` with `scripts/diarize_rttm.sh` + `--lang fr --to ja` on a short clip with live `llama-swap` (`hy-mt2-1.8b-q4_k_m`, `qwen3.5-4b-q4_k_m`, `gemma-4-e2b-it-q4_k_m`).
3. Verify `sherpa-onnx` CLI flags once installed locally.
4. Fix byte-level BPE UTF-8 decoding in `src/main.rs` (`to_bytes()` instead of per-token `to_str_lossy()`).
5. Auto-detect GPU compute capability in `setup.sh` via `nvidia-smi --query-gpu=compute_cap`.
