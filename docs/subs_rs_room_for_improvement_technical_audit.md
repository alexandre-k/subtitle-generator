# `subs-rs` Room for Improvement & Technical Audit

This document identifies bugs, edge cases, algorithmic limitations, performance bottlenecks, and architectural improvements found in `main.rs` and `translate.rs`. Items are grouped by priority so you can tackle high-impact, low-effort fixes first.

---

## 1. Bugs & Edge Cases (Correctness)

### 1.1 Cue End Time Can Move *Before* Start Time (`main.rs::build_cues`)
In the overlap-prevention pass:
```rust
cues[i].1 = if next > s {
    e.max(s + 0.7).min(next - 0.05)
} else {
    e
};
```
If two cues are separated by less than $50\text{ ms}$ (i.e., $0 < \text{next} - s < 0.05$), then $\text{next} - 0.05 < s$, producing an inverted cue where `end < start`.
* **Fix:** Clamp the result to be at least `s` (or a small positive duration like `s + 0.05`), or clamp to `next` directly when `next - s < 0.05`.

### 1.2 Byte Length Used Instead of Character Count (`main.rs::build_cues`)
When checking line width before adding a word:
```rust
let cand_len = line.chars().count() + sep.len() + w.text.chars().count();
```
`sep.len()` is `0` or `1` right now (since `sep` is `""` or `" "`), so it works by coincidence—but mixing `.len()` (UTF-8 bytes) with `.chars().count()` (Unicode scalar values) is fragile if `sep` is ever changed to a multi-byte character.
* **Fix:** Use `sep.chars().count()` for consistency.

### 1.3 `Box::leak` in Language Parsing (`translate.rs::parse_lang`)
Unrecognized language codes call `Box::leak(other.to_string().into_boxed_str())` to return `&'static str`.
* In a one-shot CLI this is harmless, but if `translate.rs` is ever embedded in a long-running service or called repeatedly with arbitrary input, it leaks memory.
* **Fix:** Return `(&str, String)` as `(String, String)` or `Cow<'static, str>`.

### 1.4 Subprocess Curl Invocation Per Request (`translate.rs::curl_request`)
Every API call spawns a brand-new `curl` process with stdin/stdout pipes.
* Spawning a process per cue in Stage 1 (`HyMt` / `PlamoTranslate`) or shortening loop adds OS overhead and makes connection reuse (HTTP keep-alive) impossible.
* Error handling relies on parsing the last `\n%{http_code}` line from stdout, which is slightly brittle if stdout is empty or malformed.
* **Fix:** Use a lightweight Rust HTTP client (`ureq` for sync or `reqwest`) with keep-alive pooling.

### 1.5 Group Budget Inflation from Floor Summing (`translate.rs::translate_and_shorten`)
`group_budgets[i]` sums each constituent cue's `cue_char_limit`:
$$B_g = \sum_{j=1}^{k} \text{cue\_char\_limit}(s_j, e_j, \text{max\_chars}, \text{is\_cjk})$$
Because every short cue gets a minimum floor (`12` CJK / `22` non-CJK), three 1-second cues merged into one group get $12 + 12 + 12 = 36$ CJK characters, while a single 3-second cue only gets $24$ characters. The LLM is therefore allowed to generate translations that exceed reading speed once re-split.
* **Fix:** Compute the group budget from the total effective duration $\sum (e_j - s_j)$ multiplied by $\text{cps}$, bounded by $k \cdot \text{hard\_cap}$.

### 1.6 Korean Hangul vs. `is_cjk_code` / `no_space_script` Mismatch
`is_cjk_code` treats `"ko"` as CJK (22 chars/line, `8.0` CPS), while `no_space_script` intentionally omits Hangul because modern Korean uses spaces.
* That split is sensible for spacing, but Korean reading speed in practice is closer to `12–16` CPS than Japanese/Chinese `8.0` CPS—so Korean subtitles may be shortened more aggressively than necessary.
* **Fix:** Use per-language CPS/line-width parameters instead of a single `is_cjk` boolean.

---

## 2. Algorithmic & Quality Improvements

### 2.1 Whisper Repetitive Loops & Hallucinations
`main.rs` sets `set_no_context(true)` to prevent looping across 30-second windows, which helps a lot. However, Whisper can still hallucinate text during long music intros, credits, or silent segments (e.g., `"Thank you for watching"`).
* **Improvement:** Add a lightweight Voice Activity Detection (VAD) pre-pass (e.g., `silero-vad` or FFmpeg `silencedetect`) or drop Whisper segments with high `no_speech_prob` / low average token probability.

### 2.2 Character Count vs. Visual Display Width
`visible_chars` counts Unicode scalar values (`chars().count()`), treating:
* Narrow ASCII characters (`i`, `l`, `.`, ` `) as width `1`.
* Wide CJK characters (`あ`, `漢`) as width `1`.
* Combining marks (accents, Thai tone marks, Devanagari matras) as width `1` even though they take **0** visual columns.
* **Improvement:** Use Unicode East Asian Width / grapheme cluster counting (e.g., `unicode-segmentation` + `unicode-width`) so Latin punctuation and combining marks don't unfairly consume the character budget.

### 2.3 Japanese Line Breaking Without Morphological Boundaries
`best_split_index` and `wrap_cue_text` improve Japanese breaks by preferring particles (`は`, `が`, `を`, `に`, `で`, `と`, `も`, `の`) with penalty `+4` over arbitrary Kanji breaks (`+12`).
* **Limitation:** It can still split inside multi-character words (e.g., between two halves of a compound verb or katakana loanword) or break right after a kanji that *looks* like a particle? (Particles are kana, so kanji aren't misidentified, though kana inside words—like `おにぎり` containing `に` or `こと` containing `と`—can fool the single-char `is_ja_particle` check.)
* **Improvement:** Use a lightweight tokenizer (or check basic hiragana/katakana/kanji script transitions, e.g., don't break between two katakana characters) to avoid splitting inside common words like `おにぎり` or `テレビ`.

### 2.4 Single-Cue Context Loss in `translate_chat_single`
When `parse_numbered_lines` misses an item in a batch, it falls back to `translate_chat_single`, which does **not** receive `context_pairs`. That single cue can abruptly shift Japanese politeness (*keigo* vs. casual) or pronouns compared to its neighbors.
* **Fix:** Pass `context_pairs` (and the already-translated neighboring items from the same batch, if available) into `translate_chat_single`.

### 2.5 Unbatched Shortening Loop
Stage 2 shortening (`shorten_single_cue`) sends **one HTTP request per over-budget cue**. If 150 cues are over budget, that's 150 sequential round-trips.
* **Fix:** Batch shortening with the same `[1] ... [N]` format used in `translate_chat_batch` (falling back to single-cue only on parse failure). This can cut Stage 2 time significantly.

---

## 3. Performance & Hardware Scaling

### 3.1 Sequential Requests in Stage 1 (`HyMt` / `PlamoTranslate`)
Each cue waits for the previous cue's HTTP response before sending the next one, because it uses the previous 2 translated cues as `context_pairs`.
* On a single 4 GB GPU (`RTX 3050 Ti Mobile`), sequential execution avoids VRAM contention, so it's reasonable.
* On larger GPUs or remote servers with continuous batching, it leaves throughput on the table.
* **Improvement:** Support an optional `--parallel <N>` flag (with a trade-off note that overlapping requests won't see the immediately preceding cue's translation).

### 3.2 Redundant Full-Model Reloads / Swaps on Low VRAM
With `HyMt` or `PlamoTranslate`, `llama-swap` must swap to a chat model for Stage 2 shortening. If a user runs `subs-rs` with `qwen3.5-4b` for translation and shortening, zero swaps occur.
* **Improvement:** Add a `--dry-run` or estimate step that prints how many cues would likely need shortening, or warn users on 4 GB VRAM when choosing a 2-stage MT model for a feature-length film.

### 3.3 No Checkpoint / Resume for Long Movies
If a 2-hour movie fails at cue 1,180 of 1,200 (e.g., transient server timeout, laptop sleep, or Ctrl-C), all previous LLM translation work is lost.
* **Improvement:** Periodically write translated sentence groups to a sidecar cache file (e.g., `.movie.ja.cache.jsonl`) and resume from the last completed group on restart, deleting the cache upon completion.

### 3.4 No Retry with Backoff on Transient HTTP Errors
`LlmClient::chat` only retries when `:fast` returns HTTP `400` or `404`. A temporary HTTP `500`/`502`/`503` (e.g., while `llama-swap` is finishing a slow model swap) immediately aborts the entire run.
* **Fix:** Add 2–3 retries with short exponential backoff (e.g., 1 s, 2 s, 4 s) for `5xx` and transient connection errors.

---

## 4. Suggested Priority Roadmap

| Priority | Item | Effort | Impact |
| :--- | :--- | :--- | :--- |
| **High** | Fix `end < start` edge case in `build_cues` | Tiny | Prevents invalid SRT timestamps |
| **High** | Add checkpoint/resume cache for LLM translation | Medium | Saves hours on crashes/interrupts |
| **High** | Batch Stage 2 `shorten_single_cue` requests | Low | Faster shortening pass |
| **Medium** | Pass `context_pairs` to `translate_chat_single` fallback | Tiny | Better tone/pronoun consistency |
| **Medium** | Add HTTP retry/backoff on `5xx` errors | Low | Much more resilient with `llama-swap` |
| **Medium** | Fix `group_budgets` floor-summing inflation | Tiny | More accurate reading-speed budgets |
| **Low** | Replace `curl` subprocess with Rust HTTP client | Medium | Cleaner errors & keep-alive pooling |
| **Low** | Grapheme/visual width & katakana break guards | Medium | Cleaner wrapping across scripts |
| **Low** | VAD / `no_speech_prob` filtering on Whisper output | High | Fewer hallucinations during silence |