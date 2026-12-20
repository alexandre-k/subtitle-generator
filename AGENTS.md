# AGENTS.md

Guidelines for coding agents and contributors working on **subs-rs**.

## Project Overview

`subs-rs` is a Rust CLI tool that transcribes media to `.srt` subtitles using `whisper.cpp` (with optional CUDA/Vulkan GPU acceleration) and optionally translates and shortens subtitles via an OpenAI-compatible LLM server (e.g., `llama-swap`).

### Key Files
- `src/main.rs`: CLI argument parsing (`clap`), `ffmpeg` audio decoding, Whisper transcription, token-to-word conversion (`tokens_to_words`), cue building (`build_cues`), and `.srt` formatting.
- `src/translate.rs`: `.srt` parsing, OpenAI-compatible HTTP client (via `reqwest`), model classification/auto-selection, sentence-group merging/re-splitting, reading-speed shortening, and universal script-aware line/cue wrapping.
- `rustfmt.toml`: Repository formatting rules. **Do not modify this file to bypass formatting checks.**

## Required Checks Before Finishing

Before completing any code change or opening a PR, run all of the following commands and ensure they pass with zero warnings or errors:

```bash
cargo fmt --all
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
```

If you are editing a single file without a full Cargo environment available, keep changes consistent with standard `rustfmt` style (4-space indentation, `max_width = 100`, Unix newlines).

## Coding & Domain Conventions

### 1. Universal Multi-Language Support
- This tool must handle **any language and script worldwide**, not just English or Japanese.
- Do not introduce language-specific assumptions into shared line-breaking, cue-splitting, or sentence-detection logic without guarding them (e.g., `has_japanese_kana` for Japanese particles).
- Keep `is_no_line_start`, `is_break_after_punct`, and `ends_sentence` script-agnostic using Unicode punctuation, closing delimiters, and combining marks.

### 2. Subtitle Translation & Sentence Continuity
- Consecutive cues that belong to the same sentence (no terminal punctuation, gap `<= MAX_SENTENCE_GAP_SECS`, up to `MAX_GROUP_CUES`) **must** be grouped before translation so mid-sentence timestamp cuts are not translated as isolated fragments.
- After translation, re-split `SentenceGroup`s proportionally back onto their original cue timestamps via `split_translated_group`.
- Respect movie reading-speed budgets (`cue_char_limit`) and wrap cues to at most 2 lines of `max_chars`.

### 3. Model Support
- `translate.rs` supports three `ModelKind` variants:
  - `ModelKind::Chat` (e.g., Qwen 3.5, Gemma 4): contextual batched translation + shortening.
  - `ModelKind::HyMt` (`hy-mt2`): native MT prompt format in Stage 1, optional chat-model shortening in Stage 2.
  - `ModelKind::PlamoTranslate` (`plamo-3-translate`): native multi-turn + `chat_template_kwargs` format in Stage 1, optional chat-model shortening in Stage 2.
- Preserve existing model alias resolution (`alias_prefix`, `resolve_model_name`) and VRAM-scoping behavior in `src/main.rs` (Whisper context must be dropped before `llama-swap` loads an LLM).

### 4. Dependencies & Style
- Prefer minimal dependencies and standard library utilities where practical.
- Do not add duplicate match patterns, unused imports, or dead code (`clippy -D warnings` will reject them).
- Keep helper functions small, focused, and unit-tested.

## Testing Expectations

- Add or update unit tests in the `#[cfg(test)] mod tests` block of the file you modify.
- Cover edge cases for:
  - Sentence grouping and proportional re-splitting (including mid-sentence cuts).
  - Non-Latin and spaceless scripts (e.g., Japanese, Chinese, Arabic, Thai, Indic).
  - CRLF/BOM handling in SRT parsing.
  - Model classification and alias resolution.

## Git & PR Workflow

- Make small, focused commits with clear messages.
- Do not bypass CI checks or force-push to `main`.
- Ensure all CI checks (`format-and-lint` and tests) pass before requesting review or merging.