# `subs-rs` Architecture, Algorithms & Math Documentation

This document explains how `subs-rs` works under the hood across its two core source files:

* **`main.rs`**: Audio decoding, Whisper (`whisper.cpp`) transcription, token-to-word assembly, cue building, overlap/duration clamping, and orchestration.
* **`translate.rs`**: Sentence grouping, OpenAI-compatible (`llama-swap`) LLM translation, movie reading-speed budgeting, proportional re-splitting, and Unicode-aware line wrapping.

> **Navigation tip:** Every technical term is explained briefly **in-text** where it first appears and linked to the [Technical Glossary](#10-technical-glossary) for deeper reference. Click any glossary entry's `↩` link to jump back to the relevant section.

---

## 1. High-Level Pipeline

`subs-rs` runs in one of two modes depending on the input file extension (`main.rs::run`):

1. **Media Input (video/audio)**
   $$
   \text{Media} \xrightarrow{\text{ffmpeg}} \text{16 kHz mono f32} \xrightarrow{\text{Whisper}} \text{Tokens} \xrightarrow{\text{build\_cues}} \text{Source SRT}
   $$
   If `--to <lang>` is supplied, the Whisper context and state are explicitly dropped inside a scoped block (`main.rs::run`, `// Scope Whisper state/context so GPU VRAM is freed before llama-swap loads an LLM.`) using Rust's [RAII scoping](#term-raii) so **GPU [VRAM](#term-cuda-vram)** is freed before [`llama-swap`](#term-llama-swap) loads an LLM.

2. **SRT Input (`.srt` + `--to <lang>`)**
   $$
   \text{SRT} \xrightarrow{\text{parse\_srt}} \text{Source Cues} \xrightarrow{\text{translate\_and\_shorten}} \text{Target SRT}
   $$
   [SRT](#term-srt) inputs skip `ffmpeg` and Whisper completely, passing cues directly to `translate::parse_srt` (which strips any [BOM](#term-bom-crlf) and normalizes [CRLF/CR/LF](#term-bom-crlf) newlines to `\n`).

---

## 2. Building-Block Math Helpers (`dur`, `.max()`, `.min()`, `.clamp()`, `0.001`)

Before diving into individual stages, here is what the recurring Rust math helpers mean:

* **What is `dur`?** Short for **duration** in seconds—used in two different scopes:
  * In `main.rs::run`: `let dur = audio.len() as f64 / 16000.0;` — total length of the entire audio track.
  * In `translate.rs::cue_char_limit`: `let dur = (end - start).max(1.0);` — display duration of **one single subtitle cue**, floored at 1.0 second.
* **What do `.max()`, `.min()`, and `.clamp()` do?**
  * `a.max(b)` returns the **larger** of `a` and `b`, enforcing a **floor (minimum)**. Example: `0.0.max(1.0) == 1.0`, while `3.5.max(1.0) == 3.5`.
  * `a.min(b)` returns the **smaller** of `a` and `b`, enforcing a **ceiling (maximum)**. Example: `90.min(44) == 44`, while `20.min(44) == 20`.
  * `x.clamp(lo, hi)` is shorthand for `x.max(lo).min(hi)`—it locks `x` inside `[lo, hi]`.
* **Why `0.001` in `transcribe_secs.max(0.001)`?**
  * `0.001` seconds = **1 millisecond**.
  * It guards against **division by zero** (and `inf`/`NaN` output if an ultra-short clip finishes in `0.0` seconds or the clock rounds to zero).
  * When transcription takes a normal time like `20.0` seconds, `20.0.max(0.001)` is still `20.0` (zero effect).

---

## 3. Audio & Whisper Transcription (`main.rs`)

### 3.1 Audio Decoding

`main.rs::load_audio` spawns `ffmpeg` to decode any media stream to raw uncompressed [PCM](#term-pcm):

* **Sample rate (`-ar 16000`)**: $16{,}000\text{ Hz}$ (16,000 samples per second)
* **Channels (`-ac 1`)**: $1$ (mono, video dropped via `-vn`)
* **Format (`-f f32le`)**: 32-bit little-endian IEEE 754 float (4 bytes per sample, normalized to `[-1.0, 1.0]`)

`bytes.chunks_exact(4)` reads 4 bytes per sample because $32 \div 8 = 4$. Audio duration in seconds is computed directly from the sample count (`main.rs::run`):

$$
\text{dur} = \frac{N_{\text{samples}}}{16000}
$$

```rust
let dur = audio.len() as f64 / 16000.0;
```

### 3.2 Real-Time Factor (RTF) vs. Speed Multiplier

After transcription finishes, throughput is computed as (`main.rs::run`):

$$
\text{RTF} = \frac{\text{dur}}{\max(t_{\text{transcribe}},\, 0.001)}
$$

```rust
let rtf = dur / transcribe_secs.max(0.001);
```

> **Naming note:** In textbook [ASR](#term-asr), **Real-Time Factor** is $\frac{\text{processing time}}{\text{audio duration}}$ (where `< 1.0` is faster than real time). The variable `rtf` in `main.rs` stores the **inverse**—a **speed multiplier** printed as `x real time`. For example, transcribing 10 minutes of audio in 30 seconds yields `20.0x real time` (textbook $\text{RTF} = 0.05$). See [RTF in the glossary](#term-rtf).

### 3.3 Thread Selection & Whisper Decoding

`main.rs::resolve_threads(explicit, gpu, avail)` chooses OS [CPU threads](#term-cpu-threads):

* If `--threads n` is given: $\max(n, 1)$ (prevents `0` threads).
* Else if running on GPU: $\text{clamp}(\text{avail}, 1, 4)$ (limits CPU heat/contention during GPU inference).
* Else (CPU mode): $\max(\text{avail}, 1)$ (uses all logical cores).

[Whisper](#term-whisper) (`whisper.cpp` via `whisper-rs`, using a [GGML](#term-ggml) quantized `.bin` model) runs with:
* [Greedy sampling](#term-greedy) (`SamplingStrategy::Greedy { best_of: 1 }`) for fast, deterministic decoding.
* `set_no_context(true)` to prevent [context looping](#term-context-looping) across Whisper's 30-second audio windows.

### 3.4 Sub-Word Token to Word Assembly

`main.rs::tokens_to_words` converts Whisper [sub-word tokens](#term-tokens) with integer timestamps $(t_0, t_1)$ in **10 ms units (centiseconds)**:

$$
\text{start} = \frac{t_0}{100.0}, \qquad \text{end} = \frac{t_1}{100.0}
$$

```rust
let (start, end) = (*t0 as f64 / 100.0, *t1 as f64 / 100.0);
```

**Algorithm:**
1. Discard [special tokens](#term-tokens) starting with `[_` or `<|`, and empty strings.
2. Check whether the token uses a [no-space script](#term-cjk-nospace) (Japanese, Chinese, Thai, Khmer, Lao, Burmese) via `main.rs::no_space_script`.
3. Join the token onto the previous `Word` (extending its `end` timestamp) **only** when all three hold:
   * No leading space (`!leading_space`)
   * The new token is not a no-space script (`!cjk`)
   * The previous word is not a no-space script (`!no_space_script(&w.text)`)
   This merges English `"go"` + `"ing"` → `"going"` while keeping every Japanese/Chinese/Thai token as its own unit.

---

## 4. Cue Building & Timing Constraints (`main.rs`)

`main.rs::build_cues(words, max_chars, max_lines=2, max_secs=6.0, gap=0.8)` uses a **two-pass greedy algorithm**:

### Pass 1: Packing Words into Cues

Iterates through `words`, flushing the current cue whenever any condition holds:

* **Silence gap exceeds threshold:** $w_{\text{start}} - t_{\text{last}} > 0.8\text{ s}$
* **Cue duration exceeds threshold:** $w_{\text{end}} - t_{\text{first}} > 6.0\text{ s}$
* **Line overflow on final line:** adding $w$ exceeds `max_chars` **and** `lines.len() + 1 >= max_lines` ($2$); otherwise it wraps to line 2.
* **Sentence end on final line:** after adding $w$, if $w$ ends with `.`, `?`, `!`, `。`, `？`, or `！` and `lines.len() + 1 >= max_lines`.

### Pass 2: Minimum Duration & Overlap Prevention

For each cue $i \in [0, n-1]$ with interval $[s_i, e_i]$, define the start of the next cue as:

$$
\text{next}_i = \begin{cases} s_{i+1} & \text{if } i + 1 < n \\ e_i + 2.0 & \text{if } i = n - 1 \end{cases}
$$

If $\text{next}_i > s_i$, the end time is clamped to guarantee at least $0.7\text{ s}$ visibility while keeping at least a $50\text{ ms}$ ($0.05\text{ s}$) gap before the next cue (`main.rs::build_cues`):

$$
e'_i = \min\!\Big(\max(e_i,\, s_i + 0.7),\; \text{next}_i - 0.05\Big)
$$

```rust
cues[i].1 = if next > s {
    e.max(s + 0.7).min(next - 0.05)
} else {
    e
};
```

Because `.min()` runs **last**, preventing overlap always overrides the `0.7 s` floor:
* *Example A:* `s = 1.0, e = 1.1, next = 3.0` → `1.1.max(1.7) = 1.7` → `1.7.min(2.95) = 1.7` (extended to `0.7 s`).
* *Example B:* `s = 1.0, e = 1.2, next = 1.5` → `1.2.max(1.7) = 1.7` → `1.7.min(1.45) = 1.45` (capped `50 ms` before `1.5`).
* *Edge case:* if `next - s < 0.05` (e.g., `s = 1.0, next = 1.02`), `next - 0.05 = 0.97` would push `end` before `start`.

### SRT Timestamp Conversion & Launch Overhead

* **Seconds → SRT (`main.rs::ts`):** Given $t \ge 0$, total milliseconds are $\text{ms} = \text{round}(t \cdot 1000)$ (rounding avoids float truncation like `1.999999 -> 1999`):
  * Hours: $\lfloor \text{ms} / 3{,}600{,}000 \rfloor$ ($60 \times 60 \times 1000$)
  * Minutes: $\lfloor \text{ms} / 60{,}000 \rfloor \bmod 60$
  * Seconds: $\lfloor \text{ms} / 1{,}000 \rfloor \bmod 60$
  * Milliseconds: $\text{ms} \bmod 1{,}000$
* **SRT → seconds (`translate.rs::parse_srt_timestamp`):** `h * 3600.0 + m * 60.0 + sec`.
* **Container startup overhead (`main.rs::read_launch_overhead`):** Reads [`SUBS_RS_LAUNCH_NS`](#term-launch-ns), computes `delta = (now_ns - start_ns) / 1_000_000_000.0` ($10^9$ ns/s), and ignores values outside `[0.0, 3600.0)`.

---

## 5. Sentence Grouping Before Translation (`translate.rs`)

Subtitle timestamp cuts frequently split a single sentence across multiple cues. Translating cues in isolation produces fragmented grammar (especially between SVO languages like English and SOV languages like Japanese).

`translate.rs::group_into_sentences(cues, MAX_SENTENCE_GAP_SECS=0.8, MAX_GROUP_CUES=5)` merges consecutive cue $i$ into the previous `SentenceGroup` $g$ if **all three** hold:

1. $g.\text{cues.len()} < 5$ (`MAX_GROUP_CUES`)
2. $s_i - g.\text{end} \le 0.8\text{ s}$ (`MAX_SENTENCE_GAP_SECS`)
3. $g.\text{source}$ does **not** end with terminal sentence punctuation (`translate.rs::ends_sentence`, ignoring trailing closing quotes/brackets).

If either side uses a [no-space script](#term-cjk-nospace) (`crate::no_space_script`), the separator is `""`; otherwise `" "`.

---

## 6. Movie Reading-Speed Math (`translate.rs`)

### 6.1 Character Budget per Cue

`translate.rs::cue_char_limit(start, end, max_chars, is_cjk)` calculates the maximum readable [visible characters](#term-chars-vs-bytes) (excluding `\n`/`\r`) for a cue:

* **Hard cap** (2 full lines): $\text{hard\_cap} = \max(2 \cdot \text{max\_chars},\, 1)$
* **Effective duration**: $\text{dur} = \max(\text{end} - \text{start},\, 1.0)$
* **Characters per second ([CPS](#term-cps))**:
  $$
  \text{cps} = \begin{cases} 8.0 & \text{if CJK (ja, zh, zh-TW, ko)} \\ 18.0 & \text{otherwise} \end{cases}
  $$
* **Minimum floor**:
  $$
  \text{floor} = \begin{cases} \min(12,\, \text{hard\_cap}) & \text{if CJK} \\ \min(22,\, \text{hard\_cap}) & \text{otherwise} \end{cases}
  $$
* **Final limit** (`.ceil()` rounds up to the next integer):
  $$
  \text{limit} = \text{clamp}\!\big(\lceil \text{dur} \cdot \text{cps} \rceil,\; \text{floor},\; \text{hard\_cap}\big)
  $$

```rust
((dur * cps).ceil() as usize).max(floor).min(hard_cap)
```

Defaults for `max_chars` in `main.rs::run` are **22** for CJK target languages and **42** otherwise.

**Exact regime breakpoints with defaults:**
* **CJK (`max_chars = 22`, `cps = 8.0`, `floor = 12`, `hard_cap = 44`):**
  * `dur <= 1.5 s`: pinned at **12 chars** ($1.5 \times 8 = 12$).
  * `1.5 s < dur < 5.5 s`: scales linearly as $\lceil 8 \times \text{dur} \rceil$ (e.g., `2.0 s` → `16` chars).
  * `dur >= 5.5 s`: capped at **44 chars** ($5.5 \times 8 = 44$).
* **Non-CJK (`max_chars = 42`, `cps = 18.0`, `floor = 22`, `hard_cap = 84`):**
  * `dur <= 1.22 s`: pinned at **22 chars** ($22 / 18 \approx 1.22$).
  * `1.22 s < dur < 4.67 s`: scales linearly as $\lceil 18 \times \text{dur} \rceil$ (e.g., `3.0 s` → `54` chars).
  * `dur >= 4.67 s`: capped at **84 chars** ($84 / 18 \approx 4.67$).

### 6.2 Group Budget & Token Limits

When translating a `SentenceGroup` $g$ containing $k$ original cues, its budget is the sum of its constituent cue limits (`translate.rs::translate_and_shorten`):

$$
B_g = \max\!\left(\sum_{j=1}^{k} \text{cue\_char\_limit}(s_j, e_j, \text{max\_chars}, \text{is\_cjk}),\; 1\right)
$$

> **Note:** Summing floors can give a group of three 1-second CJK cues `12 + 12 + 12 = 36` chars, whereas one continuous 3-second cue gets `24` chars.

**Output [`max_tokens`](#term-temp-max-tokens) limits:**
* Batch chat translation: `batch.len() * 160 + 128` (for `BATCH_SIZE = 10`, that is `1,728` tokens).
* Single-cue calls: `256` (Hy-MT2 / PLaMo-3), `192` (`translate_chat_single`), `160` (`shorten_single_cue`).
* Second-pass tighter shortening target: `budgets[i].saturating_sub(4).max(8)` (using [`saturating_sub`](#term-saturating-sub) so it never underflows).

---

## 7. Model Classification, Selection & Translation Strategies (`translate.rs`)

### 7.1 Model Resolution & Auto-Selection

1. `translate.rs::resolve_model_name` resolves requested names in order: exact match → case-insensitive match → shorthand alias expansion (`plamo3-8b` → `plamo-3-translate-8b`, `gemma4-*` → `gemma-4-*`) → prefix match.
2. `translate.rs::auto_pick_translation_model` excludes non-chat utilities (`embedding`, `reranker`, `glm-ocr`). If `ja` is source or target, it prefers `plamo-3-translate-8b`, then `2b`; otherwise it walks `hy-mt2-7b` → `hy-mt2-1.8b` → `qwen3.5-4b` → `gemma-4-e2b` → `qwen3.5-2b` → `huihui-qwen3.5-9b` → `gemma-4-26b` → `qwen3.6-35b` → `~/llm/default-model` → first usable model.
3. `translate.rs::auto_pick_shorten_model` filters strictly to `ModelKind::Chat` models (never [MT specialists](#term-mt-vs-chat)).

### 7.2 Pipeline Routing

`translate.rs::classify_model` inspects the model ID (stripping any `:suffix` such as `:fast`) and routes to one of two pipelines:

| Model Kind | Matching Patterns | Translation Strategy | Shortening Strategy |
| :--- | :--- | :--- | :--- |
| **`Chat`** | `qwen3.5`, `gemma-4`, etc. | Batched (`BATCH_SIZE = 10`) with [`CONTEXT_CUES = 2`](#term-context-pairs) previous pairs (`translate_chat_batch`); translates **and** condenses to budget in one pass. Missing/malformed items in `parse_numbered_lines` fall back to `translate_chat_single`. | Safety-net pass (`shorten_single_cue`) on the **same loaded model** for any cue still over budget. |
| **`HyMt`** | `hy-mt`, `hunyuan-mt` | Stage 1: Cue-by-cue (`translate_hymt_cue`) using Hy-MT2's native prompt format with `s -> t` context pairs. | Stage 2: Swaps **at most once** to a chat model (auto-picked via `auto_pick_shorten_model` or `--shorten-model`) for over-budget cues only. |
| **`PlamoTranslate`** | `plamo` + `translate`/`plamo2`/`plamo3` | Stage 1: Cue-by-cue (`translate_plamo_cue`) using alternating `user`/`assistant` context turns and `chat_template_kwargs` (`target_lang`, optional `source_lang`). | Stage 2: Same as `HyMt`. |

### 7.3 Thinking-Model Fast Path & Output Cleaning

* **Fast path (`LlmClient::chat`):** For Qwen thinking models (`qwen3.5`, `qwen3_5`, `qwen3.6`, `qwen3_6`, `qwen4`), it automatically appends `:fast` to disable [thinking mode](#term-thinking-mode). If the server responds with HTTP `400` or `404`, it flips `fast_unsupported = true` and retries with `chat_template_kwargs: { "enable_thinking": false }`.
* **Authentication (`resolve_api_key`):** Resolves the HTTP [Bearer token](#term-bearer) in order: `--llm-key` → `$OPENAI_API_KEY` → `~/llm/api-key` (unless `LLM_NO_KEY` is set or `~/llm/no-key` exists).
* **Output cleaning (`translate.rs::clean_output`):** Strips `<think>...</think>` and `<thought>...</thought>` blocks (truncating even unclosed tags), removes common prefixes (`Translation:`, `Translated:`, `訳:`, `翻訳:`), and strips wrapping quotes (`"..."`, `“...”`, `「...」`, `『...』`) unless the source text itself was quoted (`source_is_quoted`).
* **Shortening acceptance rule:** A shortened candidate only replaces the original cue if it is non-empty and **strictly shorter** (`visible_chars(&candidate) < orig_len`).

---

## 8. Proportional Re-Splitting, Split Scoring & Two-Line Wrapping (`translate.rs`)

After a `SentenceGroup` of $k$ cues is translated into a string of length $L$ characters, `translate.rs::split_translated_group` maps it back onto the original timestamps.

### 8.1 Early-Exit (Keep as One Cue)

It does **not** split if:
* $k \le 1$ or the translation is empty.
* $L < 4k$ (too short to form $k$ meaningful cues).
* $L \le 2 \cdot \text{max\_chars}$ **and** $g.\text{end} - g.\text{start} \le 7.0\text{ s}$.

### 8.2 Cumulative Weighting

Each cue $i \in [0, k-1]$ gets a weight $w_i$ based on source character lengths (falling back to durations if total source length is `0`):

$$
w_i = \begin{cases} \dfrac{\text{src\_len}_i}{\sum_j \text{src\_len}_j} & \text{if } \sum_j \text{src\_len}_j > 0 \\ \dfrac{\max(e_i - s_i,\, 0.1)}{\sum_j \max(e_j - s_j,\, 0.1)} & \text{otherwise} \end{cases}
$$

For cue $i < k - 1$, the ideal split index is:

$$
W_i = \sum_{j=0}^{i} w_j, \qquad \text{target}_i = \text{round}(L \cdot W_i)
$$

To guarantee at least 1 character per remaining cue, the search is bounded to:

$$
\text{lo} = \min(\text{start\_idx} + 1,\; L - (k - 1 - i)), \qquad \text{hi} = \max(L - (k - 1 - i),\; \text{lo})
$$

### 8.3 Split Index Cost Function

Both `translate.rs::best_split_index` (group splitting) and `translate.rs::wrap_cue_text` (2-line wrapping around $\text{mid} = \lfloor L/2 \rfloor$) minimize the same penalty score over candidate indices $i \in [\text{lo}, \text{hi}]$, where `prev = chars[i - 1]` and `next = chars[i]`:

1. **Forbidden starts (`is_no_line_start(next)`):** Skipped completely. Enforces [Kinsoku Shori](#term-kinsoku) and protects [combining marks](#term-combining) (diacritics, vowel signs, harakat, variation selectors), sentence/clause punctuation, closing brackets/quotes across multiple scripts, Japanese small kana (`っ`, `ゃ`, `ゅ`, `ょ`, etc.), and iteration/prolonged marks (`々`, `ー`, `〜`).
2. **Distance penalty:** $d = |i - \text{target}|$
3. **Boundary penalty:**
   $$
   \text{score}(i) = \begin{cases} d & \text{if } \text{prev} \text{ or } \text{next} \text{ is whitespace} \\ d + 1 & \text{if } \text{is\_break\_after\_punct}(\text{prev}) \\ d + 4 & \text{if text has Japanese kana and } \text{prev} \in \{\text{は, が, を, に, で, と, も, の}\} \\ d + 12 & \text{if } \text{spaceless} \\ \text{skip} & \text{otherwise} \end{cases}
   $$

**Why `+1`, `+4`, `+12`?** They measure break awkwardness in *character-distance units*. A Japanese particle break (`+4`) beats an arbitrary mid-word Kanji split (`+12`) whenever the particle is within **8 characters** of the target ($d + 4 < d' + 12 \iff d - d' < 8$).

### 8.4 Two-Line Cue Wrapping (`wrap_cue_text`)

1. Splits existing lines (and any LLM-inserted `" / "` separators). If there are $\le 2$ lines and all are $\le \text{max\_chars}$, they are kept as-is.
2. Otherwise, flattens the lines and returns a single line if $L \le \text{max\_chars}$.
3. For a balanced 2-line split, computes the valid window so neither line exceeds `max_chars`:
   $$
   \text{min\_split} = \max(L - \text{max\_chars},\, 1), \qquad \text{max\_split} = \min(\text{max\_chars},\, L - 1)
   $$
   *Worked example:* for `L = 26, max_chars = 18`, `mid = 13`, `min_split = 8`, and `max_split = 18`. Searching `[8, 18]` guarantees both lines stay `<= 18` chars.
4. Searches `best_in_range(min_split, max_split)` around $\text{mid} = \lfloor L/2 \rfloor$, falling back to `best_in_range(1, L - 1)` and finally `clamp(mid, 1, L - 1)`.

---

## 9. Target Hardware & Best Model Recommendations

`subs-rs` is tuned for and **tested on an `NVIDIA Corporation GA107M [GeForce RTX 3050 Ti Mobile]`** (4 GB [VRAM](#term-cuda-vram)). All speed figures (`tok/s`) and `TIGHT` RAM warnings below reflect this GPU running via [`llama-swap`](#term-llama-swap) with partial CPU/RAM offloading for models larger than ~3.5 GB.

### 9.1 Best Models by Job

#### Translation (`--llm-model`)

| Use Case | Best Pick | Alternative / Fast | Why |
| :--- | :--- | :--- | :--- |
| **Japanese $\leftrightarrow$ Any (Best Quality)** | **`plamo3-8b`** (5.3 GB, ~10 tok/s) | **`plamo3-2b`** (1.8 GB, ~50 tok/s) | Dedicated Japanese translation specialist; `auto_pick_translation_model` picks `plamo-3-translate-8b` first whenever `ja` is source or target. |
| **Multilingual / Non-JA (Best Balance)** | **`hy-mt2-7b`** (4.6 GB, ~12 tok/s) | **`hy-mt2-1.8b`** (1.2 GB, fast) | Tencent MT specialist (30+ languages); strong fidelity and low hallucination. Auto-picked after PLaMo for non-JA pairs. |
| **Multilingual / Highest Possible Quality** | **`hy-mt2-30b`** (18.2 GB, ~15 tok/s) | **`qwen3.5-35b`** (16.6 GB, ~18 tok/s) | [MoE](#term-dense-moe) specialists; **TIGHT** on system RAM alongside 4 GB VRAM. Only worth it for short films or overnight batch jobs. |
| **Single-Pass Translate + Condense (Fastest, No Swap)** | **`qwen3.5-4b`** (2.7 GB, ~40 tok/s) | **`gemma4-e2b`** (3.1 GB, ~30 tok/s) or **`qwen3.5-2b`** (1.3 GB, ~70 tok/s) | Fits **fully in 4 GB VRAM**. Batches 10 groups at a time and shortens in the same pass, avoiding a `llama-swap` model reload. |

#### Shortening Over-Budget Subtitles (`--shorten-model`)

| Use Case | Best Pick | Alternative | Why |
| :--- | :--- | :--- | :--- |
| **Default Shortener (Best Overall)** | **`qwen3.5-4b`** (2.7 GB, ~40 tok/s) | **`gemma4-e2b`** (3.1 GB, ~30 tok/s) | Fits fully on the RTX 3050 Ti Mobile; strong instruction following for hard character caps (`AT MOST {budget} characters`). First choice in `auto_pick_shorten_model`. |
| **Fastest Shortener** | **`qwen3.5-2b`** (1.3 GB, ~70 tok/s) | **`qwen3.5-0.8b`** (0.6 GB, 100+ tok/s) | Very low latency; good when hundreds of cues are slightly over budget. |
| **140+ Languages / Low-Resource Scripts** | **`gemma4-e2b`** (3.1 GB, ~30 tok/s) | **`gemma4-e4b`** (5.4 GB, ~10 tok/s) | Better natural phrasing when condensing non-CJK/non-European languages. |
| **Uncensored / Direct Tone** | **`huihui-qwen3.5-9b`** (5.6 GB, ~8 tok/s) | — | Avoids refusals on edgy movie dialogue; slower due to RAM spillover. |

### 9.2 Trade-offs on the RTX 3050 Ti Mobile (4 GB VRAM)

* **Full-GPU models ($\le 3.1\text{ GB}$):** `qwen3.5-4b`, `qwen3.5-2b`, `gemma4-e2b`, `plamo3-2b`, `hy-mt2-1.8b`. Very fast (30–100+ tok/s), minimal heat, and **no PCIe bottleneck**.
* **Partially offloaded [dense](#term-dense-moe) models (4.6–6.2 GB):** `hy-mt2-7b`, `plamo3-8b`, `qwen3.5-9b`. Noticeable drop to ~8–12 tok/s because layers spill into system RAM, though translation quality improves significantly.
* **[MoE](#term-dense-moe) models with experts in RAM (12–18+ GB):** `qwen3.6-35b`, `hy-mt2-30b`, `qwen3.5-35b`. High quality and decent tok/s (~15–20 tok/s) because only a small subset of experts activate per token, **but** they are marked `TIGHT`—leaving little free RAM for Whisper, browsers, or video players.
* **One-pass (`Chat`) vs. Two-stage (`HyMt`/`PlamoTranslate`):** Dedicated MT models give cleaner literal translations, but require **one model swap** on `llama-swap` to shorten over-budget cues with a chat model. For a 2-hour movie, `qwen3.5-4b` in single-pass batched mode is significantly faster.

### 9.3 Estimated Time Performance (RTX 3050 Ti Mobile)

Assuming a typical **1-hour movie** ($\approx 700\text{–}900$ cues, $\approx 450\text{–}600$ sentence groups, ~20–30 tokens/group):

| Pipeline | Translation Stage | Shortening Stage | Approx. Total LLM Time |
| :--- | :--- | :--- | :--- |
| **`qwen3.5-2b`** (batched, ~70 tok/s) | ~2–3 min | ~15–30 s (safety net) | **~2.5–3.5 min** |
| **`qwen3.5-4b`** (batched, ~40 tok/s) | ~3–5 min | ~20–45 s (safety net) | **~3.5–6 min** |
| **`plamo3-2b`** + `qwen3.5-4b` (~50 / ~40 tok/s) | ~4–6 min | ~1–2 min (+ ~5 s swap) | **~5–8 min** |
| **`plamo3-8b`** + `qwen3.5-4b` (~10 / ~40 tok/s) | ~18–25 min | ~1–2 min (+ ~10 s swap) | **~20–27 min** |
| **`hy-mt2-7b`** + `qwen3.5-4b` (~12 / ~40 tok/s) | ~15–22 min | ~1–2 min (+ ~10 s swap) | **~16–24 min** |

### 9.4 What Is Required to Support Other GPUs

The code itself is mostly hardware-agnostic because `translate.rs` talks to an OpenAI-compatible HTTP server (`llama-swap`). To run on a different GPU:

1. **Whisper (`main.rs`):**
   * **NVIDIA (CUDA):** Build with `--features cuda`.
   * **AMD / Intel / Apple Silicon (Vulkan):** Build with `--features vulkan` (already gated via `cfg!(any(feature = "cuda", feature = "vulkan"))` in `main.rs::run`).
   * **CPU fallback:** Pass `--cpu` (uses all available cores via `resolve_threads`).
2. **LLM Server (`llama-swap`):**
   * Point `subs-rs` at the server via `--llm-url` or `$LLM_URL` / `$LLM_PORT`.
   * On GPUs with **8–12 GB VRAM** (e.g., RTX 3060/4060/4070), `plamo3-8b` and `hy-mt2-7b` fit fully in VRAM, jumping from ~10–12 tok/s to **40–70+ tok/s** (cutting a 1-hour movie from ~20 min down to **~3–5 min**).
   * On GPUs with **24 GB VRAM** (e.g., RTX 3090/4090), even `hy-mt2-30b` or `qwen3.5-35b` can run with most/all weights on-GPU, turning `TIGHT` RAM-bound jobs into fast local runs.
   * For multi-GPU or faster systems, update the preference lists in `auto_pick_translation_model` and `auto_pick_shorten_model` (`translate.rs`) if you want larger models chosen automatically by default.

---

## 10. Technical Glossary

### Audio & Speech Recognition (ASR)

* <a id="term-asr"></a>**ASR / STT (Automatic Speech Recognition / Speech-to-Text):** Converting spoken audio into written text. [↩ §3.2](#32-real-time-factor-rtf-vs-speed-multiplier)
* <a id="term-whisper"></a>**Whisper / `whisper.cpp` / `whisper-rs`:** Whisper is OpenAI's encoder-decoder neural network for transcription and translation, operating on 30-second audio windows. `whisper.cpp` is the fast C/C++ implementation; `whisper-rs` is the Rust binding used in `main.rs`. [↩ §3.3](#33-thread-selection--whisper-decoding)
* <a id="term-ggml"></a>**GGML (`.bin`):** The binary tensor format used by `whisper.cpp` (e.g., `ggml-large-v3-turbo-q5_0.bin`). [↩ §3.3](#33-thread-selection--whisper-decoding)
* <a id="term-quantization"></a>**Quantization (`q5_0`, `Q4_K_M`, `Q4_0`, `Q8_0`, `QAT`):** Storing model weights with fewer bits (4–8 bits instead of 16-bit floats) to shrink file size and VRAM usage. `QAT` (Quantization-Aware Training) means the model was trained specifically to tolerate low-bit rounding. [↩ §9](#9-target-hardware--best-model-recommendations)
* <a id="term-pcm"></a>**PCM / `f32le` / 16 kHz / Mono:** Raw uncompressed audio (Pulse-Code Modulation). `16 kHz` = 16,000 samples/second; `mono` = 1 channel; `f32le` = 32-bit float in little-endian byte order normalized to `[-1.0, 1.0]`. [↩ §3.1](#31-audio-decoding)
* <a id="term-rtf"></a>**Real-Time Factor (RTF) vs. Speed Multiplier (`x real time`):** Textbook ASR RTF is `processing_time / audio_duration` (`< 1.0` = faster than real time). `main.rs`'s `rtf` variable stores the **inverse** (`audio_duration / processing_time`), so `10.0x real time` equals a textbook RTF of `0.10`. [↩ §3.2](#32-real-time-factor-rtf-vs-speed-multiplier)
* <a id="term-greedy"></a>**Greedy Sampling (`best_of: 1`):** Picking the single highest-probability next token at every step rather than searching multiple beams. Fast and deterministic. [↩ §3.3](#33-thread-selection--whisper-decoding)
* <a id="term-tokens"></a>**Sub-word Tokens & Special Tokens:** Whisper emits word fragments (e.g., `"go"` + `"ing"`) plus metadata tokens beginning with `[_` or `<|` (timestamps, language tags). [↩ §3.4](#34-sub-word-token-to-word-assembly)
* <a id="term-context-looping"></a>**Context Looping (`set_no_context(true)`):** Whisper's tendency to repeat a phrase across consecutive 30-second windows during silence/noise when previous text is fed back in. Disabling context stops these loops. [↩ §3.3](#33-thread-selection--whisper-decoding)
* <a id="term-cuda-vram"></a>**CUDA / Vulkan / VRAM:** CUDA is NVIDIA's GPU compute backend; Vulkan is a cross-vendor GPU API (AMD, Intel, NVIDIA). VRAM is the dedicated high-speed memory built onto the graphics card. [↩ §1](#1-high-level-pipeline)
* <a id="term-cpu-threads"></a>**CPU Threading (`available_parallelism`):** Number of OS hardware/logical threads. Capped at 4 on GPU runs to reduce laptop heat. [↩ §3.3](#33-thread-selection--whisper-decoding)

### Subtitles, Unicode & Typography

* <a id="term-srt"></a>**SRT (SubRip Subtitle) & Cue:** Plain-text subtitle format where each timed entry (a **cue**) has an index, a `HH:MM:SS,mmm --> HH:MM:SS,mmm` timestamp line, 1–2 lines of text, and a blank separator line. [↩ §1](#1-high-level-pipeline)
* <a id="term-bom-crlf"></a>**BOM / CRLF / CR / LF:** BOM (`\u{feff}`) is an optional UTF-8 Byte Order Mark header. CRLF (`\r\n`), CR (`\r`), and LF (`\n`) are Windows, legacy Mac, and Unix newline styles. [↩ §1](#1-high-level-pipeline)
* <a id="term-cps"></a>**CPS (Characters Per Second):** Subtitle reading speed (`visible characters / display seconds`). `subs-rs` budgets `8.0` CPS for CJK and `18.0` CPS otherwise. [↩ §6.1](#61-character-budget-per-cue)
* <a id="term-cjk-nospace"></a>**CJK & No-Space Scripts:** CJK = Chinese, Japanese, Korean. `no_space_script` detects Japanese Kana, CJK Ideographs, Thai, Khmer, Lao, and Burmese. *(Note: `is_cjk_code` includes `"ko"` for reading-speed defaults, while `no_space_script` excludes Hangul because modern Korean uses spaces.)* [↩ §3.4](#34-sub-word-token-to-word-assembly)
* <a id="term-kinsoku"></a>**Kinsoku Shori (禁則処理):** Japanese line-breaking rules prohibiting closing punctuation (`。`, `、`, `」`), prolonged marks (`ー`), iteration marks (`々`), and small kana (`っ`, `ゃ`, `ゅ`, `ょ`) from starting a new line. Extended globally in `is_no_line_start`. [↩ §8.3](#83-split-index-cost-function)
* <a id="term-combining"></a>**Combining Marks & Variation Selectors:** Zero-width Unicode code points attached to the preceding base character (accents, Arabic harakat, Devanagari matras, Thai tone marks, glyph variation selectors `U+FE00..=U+FE0F`). [↩ §8.3](#83-split-index-cost-function)
* <a id="term-chars-vs-bytes"></a>**Unicode Scalar Values (`chars().count()`) vs. Bytes (`.len()`):** In Rust, `.len()` counts UTF-8 bytes (`"あ"` = 3 bytes), whereas `.chars().count()` counts Unicode scalar values (`"あ"` = 1). `visible_chars` counts scalar values excluding `\n` and `\r`. [↩ §6.1](#61-character-budget-per-cue)

### LLMs, Translation & APIs

* <a id="term-llama-swap"></a>**`llama-swap` / OpenAI-Compatible API:** A local proxy exposing `/v1/models` and `/v1/chat/completions` that loads and swaps `llama.cpp` models in/out of GPU VRAM on demand. [↩ §1](#1-high-level-pipeline)
* <a id="term-dense-moe"></a>**Dense vs. MoE (Mixture of Experts):** A **dense** model activates every parameter per token. An **MoE** model activates only a small subset of specialized "expert" blocks per token (e.g., 3.8B active out of 26B total), allowing large models to run faster even when experts spill into RAM. [↩ §9.1](#91-best-models-by-job)
* <a id="term-mt-vs-chat"></a>**MT Specialist vs. Chat/Instruct LLM:** MT specialists (`Hy-MT2`, `PLaMo-3 Translate`) are trained strictly for translation with native prompt templates. Chat/Instruct models (`Qwen3.5`, `Gemma 4`) follow both translation and shortening instructions. [↩ §7.1](#71-model-resolution--auto-selection)
* <a id="term-thinking-mode"></a>**Thinking Mode (`:fast`, `<think>`, `chat_template_kwargs`):** Reasoning models emit `<think>...</think>` blocks before answering. `LlmClient::chat` requests `<model>:fast` first, falling back to `chat_template_kwargs: { "enable_thinking": false }` on HTTP `400`/`404`. [↩ §7.3](#73-thinking-model-fast-path--output-cleaning)
* <a id="term-temp-max-tokens"></a>**Temperature (`0.2`) & `max_tokens`:** Temperature controls sampling randomness (`0.2` keeps translations faithful and consistent). `max_tokens` caps maximum generated tokens per request. [↩ §6.2](#62-group-budget--token-limits)
* <a id="term-context-pairs"></a>**Sliding Context Pairs (`CONTEXT_CUES = 2`):** Sending the previous 2 `(source, translated)` pairs with each request to keep pronouns, names, and Japanese politeness levels consistent. [↩ §7.2](#72-pipeline-routing)
* <a id="term-bearer"></a>**Bearer Token (`Authorization: Bearer <key>`):** Standard HTTP authentication header carrying the API key resolved by `resolve_api_key`. [↩ §7.3](#73-thinking-model-fast-path--output-cleaning)

### Rust & System Terms

* <a id="term-raii"></a>**RAII / Block Scoping (`{ ... }`):** In Rust, resources (including GPU memory) are freed automatically the instant their owning variable leaves `{ ... }` scope. [↩ §1](#1-high-level-pipeline)
* <a id="term-launch-ns"></a>**`SUBS_RS_LAUNCH_NS` & `UNIX_EPOCH`:** Optional env var containing a wrapper script's start time in nanoseconds since Jan 1, 1970 UTC, used to measure distrobox container wake-up overhead. [↩ §4](#srt-timestamp-conversion--launch-overhead)
* <a id="term-saturating-sub"></a>**`saturating_sub`:** Integer subtraction that clamps at `0` instead of panicking on unsigned underflow (e.g., `3usize.saturating_sub(10) == 0`). [↩ §6.2](#62-group-budget--token-limits)