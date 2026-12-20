# `subs-rs` Architecture, Algorithms & Math Documentation

This document explains how `subs-rs` works under the hood across its two core source files:

* **`main.rs`**: Audio decoding, Whisper (`whisper.cpp`) transcription, token-to-word assembly, cue building, overlap/duration clamping, and orchestration.
* **`translate.rs`**: Sentence grouping, OpenAI-compatible (`llama-swap`) LLM translation, movie reading-speed budgeting, proportional re-splitting, and Unicode-aware line wrapping.

---

## 1. High-Level Pipeline

`subs-rs` runs in one of two modes depending on the input file extension (`main.rs::run`):

1. **Media Input (video/audio)**
   $$\text{Media} \xrightarrow{\text{ffmpeg}} \text{16 kHz mono f32} \xrightarrow{\text{Whisper}} \text{Tokens} \xrightarrow{\text{build\_cues}} \text{Source SRT}$$
   If `--to <lang>` is supplied, the Whisper context and state are explicitly dropped inside a scoped block (`main.rs::run`, `// Scope Whisper state/context so GPU VRAM is freed before llama-swap loads an LLM.`) so **GPU VRAM is freed** before `llama-swap` loads an LLM.

2. **SRT Input (`.srt` + `--to <lang>`)**
   $$\text{SRT} \xrightarrow{\text{parse\_srt}} \text{Source Cues} \xrightarrow{\text{translate\_and\_shorten}} \text{Target SRT}$$

---

## 2. Audio & Whisper Transcription (`main.rs`)

### 2.1 Audio Decoding
`main.rs::load_audio` spawns `ffmpeg` to decode any media stream to raw PCM:
* **Sample rate**: $16{,}000\text{ Hz}$
* **Channels**: $1$ (mono)
* **Format**: 32-bit little-endian float (`f32le`)

Audio duration in seconds is computed directly from the sample count (`main.rs::run`):
$$\text{dur} = \frac{N_{\text{samples}}}{16000}$$
```rust
let dur = audio.len() as f64 / 16000.0;
```

### 2.2 Real-Time Factor (RTF)
After transcription finishes, throughput is reported as (`main.rs::run`):
$$\text{RTF} = \frac{\text{dur}}{\max(t_{\text{transcribe}},\, 0.001)}$$
```rust
let rtf = dur / transcribe_secs.max(0.001);
```
For example, transcribing 10 minutes of audio in 30 seconds yields `20.0x real time`.

### 2.3 Thread Selection
`main.rs::resolve_threads(explicit, gpu, avail)`:
* If `--threads n` is given: $\max(n, 1)$
* Else if running on GPU: $\text{clamp}(\text{avail}, 1, 4)$ (limits CPU heat/contention during GPU inference)
* Else (CPU mode): $\max(\text{avail}, 1)$

### 2.4 Sub-Word Token to Word Assembly
`main.rs::tokens_to_words` converts Whisper sub-word tokens with integer timestamps $(t_0, t_1)$ in **10 ms units**:
$$\text{start} = \frac{t_0}{100}, \qquad \text{end} = \frac{t_1}{100}$$
```rust
let (start, end) = (*t0 as f64 / 100.0, *t1 as f64 / 100.0);
```
* Special tokens starting with `[_` or `<|` are discarded.
* **No-space scripts** (Japanese, Chinese, Thai, Khmer, Lao, Burmese) are detected via Unicode ranges in `main.rs::no_space_script`. Every token in those scripts becomes its own `Word` unit so they are never joined with spaces.
* For space-delimited scripts, a token without a leading space is appended to the previous word (extending its `end` timestamp).

---

## 3. Cue Building & Timing Constraints (`main.rs`)

`main.rs::build_cues(words, max_chars, max_lines=2, max_secs=6.0, gap=0.8)` converts `Word` units into SRT cues:

1. **Forced Flush Conditions** (before adding a new word $w$):
   * Silence gap exceeds threshold: $w_{\text{start}} - t_{\text{last}} > 0.8\text{ s}$
   * Cue duration exceeds threshold: $w_{\text{end}} - t_{\text{first}} > 6.0\text{ s}$
   * Line would overflow `max_chars` **and** adding a line would reach `max_lines` ($2$).
   * After adding $w$: if $w$ ends with terminal punctuation (`.`, `?`, `!`, `。`, `？`, `！`) and the cue is already on its last line.

2. **Minimum Duration & Overlap Prevention**
   For each cue $i \in [0, n-1]$ with interval $[s_i, e_i]$, define the start of the next cue as:
   $$\text{next}_i = \begin{cases} s_{i+1} & \text{if } i + 1 < n \\ e_i + 2.0 & \text{if } i = n - 1 \end{cases}$$
   If $\text{next}_i > s_i$, the end time is clamped to guarantee at least $0.7\text{ s}$ visibility while keeping at least a $50\text{ ms}$ gap before the next cue (`main.rs::build_cues`):
   $$e'_i = \min\!\Big(\max(e_i,\, s_i + 0.7),\; \text{next}_i - 0.05\Big)$$
   ```rust
   cues[i].1 = if next > s {
       e.max(s + 0.7).min(next - 0.05)
   } else {
       e
   };
   ```

3. **SRT Timestamp Formatting** (`main.rs::ts`)
   Given $t \ge 0$ in seconds, total milliseconds are $\text{ms} = \text{round}(t \cdot 1000)$:
   * Hours: $\lfloor \text{ms} / 3{,}600{,}000 \rfloor$
   * Minutes: $\lfloor \text{ms} / 60{,}000 \rfloor \bmod 60$
   * Seconds: $\lfloor \text{ms} / 1{,}000 \rfloor \bmod 60$
   * Milliseconds: $\text{ms} \bmod 1{,}000$

---

## 4. Sentence Grouping Before Translation (`translate.rs`)

Subtitle timestamp cuts frequently split a single sentence across multiple cues. Translating cues in isolation produces fragmented grammar.

`translate.rs::group_into_sentences(cues, MAX_SENTENCE_GAP_SECS=0.8, MAX_GROUP_CUES=5)` merges consecutive cue $i$ into the previous `SentenceGroup` $g$ if **all three** hold:
1. $g.\text{cues.len()} < 5$ (`MAX_GROUP_CUES`)
2. $s_i - g.\text{end} \le 0.8\text{ s}$ (`MAX_SENTENCE_GAP_SECS`)
3. $g.\text{source}$ does **not** end with terminal sentence punctuation (`translate.rs::ends_sentence`, ignoring trailing closing quotes/brackets).

If either side uses a no-space script (`crate::no_space_script`), the separator is `""`; otherwise `" "`.

---

## 5. Movie Reading-Speed Math (`translate.rs`)

### 5.1 Character Budget per Cue
`translate.rs::cue_char_limit(start, end, max_chars, is_cjk)` calculates the maximum readable characters for a cue:
* **Hard cap** (2 lines): $\text{hard\_cap} = \max(2 \cdot \text{max\_chars},\, 1)$
* **Effective duration**: $\text{dur} = \max(\text{end} - \text{start},\, 1.0)$
* **Characters per second (CPS)**:
  $$\text{cps} = \begin{cases} 8.0 & \text{if CJK (ja, zh, zh-TW, ko)} \\ 18.0 & \text{otherwise} \end{cases}$$
* **Minimum floor**:
  $$\text{floor} = \begin{cases} \min(12,\, \text{hard\_cap}) & \text{if CJK} \\ \min(22,\, \text{hard\_cap}) & \text{otherwise} \end{cases}$$
* **Final limit**:
  $$\text{limit} = \text{clamp}\!\big(\lceil \text{dur} \cdot \text{cps} \rceil,\; \text{floor},\; \text{hard\_cap}\big)$$
```rust
((dur * cps).ceil() as usize).max(floor).min(hard_cap)
```
Defaults for `max_chars` in `main.rs::run` are **22** for CJK target languages and **42** otherwise.

### 5.2 Group Budget
When translating a `SentenceGroup` $g$ containing $k$ original cues, its budget is the sum of its constituent cue limits (`translate.rs::translate_and_shorten`):
$$B_g = \max\!\left(\sum_{j=1}^{k} \text{cue\_char\_limit}(s_j, e_j, \text{max\_chars}, \text{is\_cjk}),\; 1\right)$$

---

## 6. Model Classification & Translation Strategies (`translate.rs`)

`translate.rs::classify_model` inspects the model ID (stripping any `:suffix` such as `:fast`) and routes to one of two pipelines:

| Model Kind | Matching Patterns | Translation Strategy | Shortening Strategy |
| :--- | :--- | :--- | :--- |
| **`Chat`** | `qwen3.5`, `gemma-4`, etc. | Batched (`BATCH_SIZE = 10`) with `CONTEXT_CUES = 2` previous pairs (`translate_chat_batch`); translates **and** condenses to budget in one pass. Missing items fall back to `translate_chat_single`. | Safety-net pass (`shorten_single_cue`) on the **same loaded model** for any cue still over budget. |
| **`HyMt`** | `hy-mt`, `hunyuan-mt` | Stage 1: Cue-by-cue (`translate_hymt_cue`) using Hy-MT2's native prompt format with `s -> t` context pairs. | Stage 2: Swaps **at most once** to a chat model (auto-picked via `auto_pick_shorten_model` or `--shorten-model`) for over-budget cues only. |
| **`PlamoTranslate`** | `plamo` + `translate`/`plamo2`/`plamo3` | Stage 1: Cue-by-cue (`translate_plamo_cue`) using alternating `user`/`assistant` context turns and `chat_template_kwargs` (`target_lang`, optional `source_lang`). | Stage 2: Same as `HyMt`. |

### 6.1 Thinking-Model Fast Path
For Qwen thinking models (`qwen3.5`, `qwen3_5`, `qwen3.6`, `qwen3_6`, `qwen4`), `LlmClient::chat` automatically appends `:fast` to the model ID. If the server responds with HTTP `400` or `404`, it sets `fast_unsupported = true` and retries with `chat_template_kwargs: { "enable_thinking": false }`.

### 6.2 Output Cleaning
`translate.rs::clean_output` strips `<think>...</think>` and `<thought>...</thought>` blocks, removes common prefixes (`Translation:`, `Translated:`, `訳:`, `翻訳:`), and strips wrapping quotes (`"..."`, `“...”`, `「...」`, `『...』`) unless the source text itself was quoted (`source_is_quoted`).

---

## 7. Proportional Re-Splitting & Split Scoring (`translate.rs`)

After a `SentenceGroup` of $k$ cues is translated into a string of length $L$ characters, `translate.rs::split_translated_group` maps it back onto the original timestamps.

### 7.1 Early-Exit (Keep as One Cue)
It does **not** split if:
* $k \le 1$ or the translation is empty
* $L < 4k$ (too short to form $k$ meaningful cues)
* $L \le 2 \cdot \text{max\_chars}$ **and** $g.\text{end} - g.\text{start} \le 7.0\text{ s}$

### 7.2 Cumulative Weighting
Each cue $i \in [0, k-1]$ gets a weight $w_i$ based on source character lengths (falling back to durations if total source length is 0):
$$w_i = \begin{cases} \dfrac{\text{src\_len}_i}{\sum_j \text{src\_len}_j} & \text{if } \sum_j \text{src\_len}_j > 0 \\ \dfrac{\max(e_i - s_i,\, 0.1)}{\sum_j \max(e_j - s_j,\, 0.1)} & \text{otherwise} \end{cases}$$

For cue $i < k - 1$, the ideal split index is:
$$W_i = \sum_{j=0}^{i} w_j, \qquad \text{target}_i = \text{round}(L \cdot W_i)$$
To guarantee at least 1 character per remaining cue, the search is bounded to:
$$\text{lo} = \min(\text{start\_idx} + 1,\; L - (k - 1 - i)), \qquad \text{hi} = \max(L - (k - 1 - i),\; \text{lo})$$

### 7.3 Split Index Cost Function
Both `translate.rs::best_split_index` (group splitting) and `translate.rs::wrap_cue_text` (2-line wrapping around $\text{mid} = \lfloor L/2 \rfloor$) minimize the same penalty score over candidate indices $i \in [\text{lo}, \text{hi}]$, where `prev = chars[i - 1]` and `next = chars[i]`:

1. **Forbidden starts (`is_no_line_start(next)`)**: Skipped completely. Includes combining marks/diacritics/vowel signs/variation selectors, sentence/clause punctuation, closing brackets/quotes across multiple scripts, Japanese small kana (`っ`, `ゃ`, `ゅ`, `ょ`, etc.), and iteration/prolonged marks (`々`, `ー`, `〜`).
2. **Distance penalty**: $d = |i - \text{target}|$
3. **Boundary penalty**:
   $$\text{score}(i) = \begin{cases} d & \text{if } \text{prev} \text{ or } \text{next} \text{ is whitespace} \\ d + 1 & \text{if } \text{is\_break\_after\_punct}(\text{prev}) \\ d + 4 & \text{if text has Japanese kana and } \text{prev} \in \{\text{は, が, を, に, で, と, も, の}\} \\ d + 12 & \text{if } \text{spaceless} \\ \text{skip} & \text{otherwise} \end{cases}$$

---

## 8. Two-Line Cue Wrapping (`translate.rs`)

`translate.rs::wrap_cue_text(text, max_chars)`:
1. Splits existing lines (and any LLM-inserted `" / "` separators). If there are $\le 2$ lines and all are $\le \text{max\_chars}$, they are kept as-is.
2. Otherwise, flattens the lines and checks if total length $L \le \text{max\_chars}$. If so, returns a single line.
3. For a balanced 2-line split, computes the valid window so neither line exceeds `max_chars`:
   $$\text{min\_split} = \max(L - \text{max\_chars},\, 1), \qquad \text{max\_split} = \min(\text{max\_chars},\, L - 1)$$
4. Searches `best_in_range(min_split, max_split)` around $\text{mid} = \lfloor L/2 \rfloor$ using the cost function above, falling back to `best_in_range(1, L - 1)` and finally `clamp(mid, 1, L - 1)`.

---

## 9. Target Hardware & Best Model Recommendations

`subs-rs` is tuned for and **tested on an `NVIDIA Corporation GA107M [GeForce RTX 3050 Ti Mobile]`** (4 GB VRAM). All speed figures (`tok/s`) and `TIGHT` RAM warnings below reflect this GPU running via `llama-swap` with partial CPU/RAM offloading for models larger than ~3.5 GB.

### 9.1 Best Models by Job

#### Translation (`--llm-model`)
| Use Case | Best Pick | Alternative / Fast | Why |
| :--- | :--- | :--- | :--- |
| **Japanese $\leftrightarrow$ Any (Best Quality)** | **`plamo3-8b`** (5.3 GB, ~10 tok/s) | **`plamo3-2b`** (1.8 GB, ~50 tok/s) | Dedicated Japanese translation specialist; `auto_pick_translation_model` picks `plamo-3-translate-8b` first whenever `ja` is source or target. |
| **Multilingual / Non-JA (Best Balance)** | **`hy-mt2-7b`** (4.6 GB, ~12 tok/s) | **`hy-mt2-1.8b`** (1.2 GB, fast) | Tencent MT specialist (30+ languages); strong fidelity and low hallucination. Auto-picked after PLaMo for non-JA pairs. |
| **Multilingual / Highest Possible Quality** | **`hy-mt2-30b`** (18.2 GB, ~15 tok/s) | **`qwen3.5-35b`** (16.6 GB, ~18 tok/s) | MoE specialists; **TIGHT** on system RAM alongside 4 GB VRAM. Only worth it for short films or overnight batch jobs. |
| **Single-Pass Translate + Condense (Fastest, No Swap)** | **`qwen3.5-4b`** (2.7 GB, ~40 tok/s) | **`gemma4-e2b`** (3.1 GB, ~30 tok/s) or **`qwen3.5-2b`** (1.3 GB, ~70 tok/s) | Fits **fully in 4 GB VRAM**. Batches 10 groups at a time and shortens in the same pass, avoiding a `llama-swap` model reload. |

#### Shortening Over-Budget Subtitles (`--shorten-model`)
| Use Case | Best Pick | Alternative | Why |
| :--- | :--- | :--- | :--- |
| **Default Shortener (Best Overall)** | **`qwen3.5-4b`** (2.7 GB, ~40 tok/s) | **`gemma4-e2b`** (3.1 GB, ~30 tok/s) | Fits fully on the RTX 3050 Ti Mobile; strong instruction following for hard character caps (`AT MOST {budget} characters`). First choice in `auto_pick_shorten_model`. |
| **Fastest Shortener** | **`qwen3.5-2b`** (1.3 GB, ~70 tok/s) | **`qwen3.5-0.8b`** (0.6 GB, 100+ tok/s) | Very low latency; good when hundreds of cues are slightly over budget. |
| **140+ Languages / Low-Resource Scripts** | **`gemma4-e2b`** (3.1 GB, ~30 tok/s) | **`gemma4-e4b`** (5.4 GB, ~10 tok/s) | Better natural phrasing when condensing non-CJK/non-European languages. |
| **Uncensored / Direct Tone** | **`huihui-qwen3.5-9b`** (5.6 GB, ~8 tok/s) | — | Avoids refusals on edgy movie dialogue; slower due to RAM spillover. |

### 9.2 Trade-offs on the RTX 3050 Ti Mobile (4 GB VRAM)
* **Full-GPU models ($\le 3.1\text{ GB}$)**: `qwen3.5-4b`, `qwen3.5-2b`, `gemma4-e2b`, `plamo3-2b`, `hy-mt2-1.8b`. Very fast (30–100+ tok/s), minimal heat, and **no PCIe bottleneck**.
* **Partially offloaded dense models (4.6–6.2 GB)**: `hy-mt2-7b`, `plamo3-8b`, `qwen3.5-9b`. Noticeable drop to ~8–12 tok/s because layers spill into system RAM, though translation quality improves significantly.
* **MoE models with experts in RAM (12–18+ GB)**: `qwen3.6-35b`, `hy-mt2-30b`, `qwen3.5-35b`. High quality and decent tok/s (~15–20 tok/s) because only a small subset of experts activate per token, **but** they are marked `TIGHT`—leaving little free RAM for Whisper, browsers, or video players.
* **One-pass (`Chat`) vs. Two-stage (`HyMt`/`PlamoTranslate`)**: Dedicated MT models give cleaner literal translations, but require **one model swap** on `llama-swap` to shorten over-budget cues with a chat model. For a 2-hour movie, `qwen3.5-4b` in single-pass batched mode is significantly faster.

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
1. **Whisper (`main.rs`)**:
   * **NVIDIA (CUDA)**: Build with `--features cuda`.
   * **AMD / Intel / Apple Silicon (Vulkan)**: Build with `--features vulkan` (already gated via `cfg!(any(feature = "cuda", feature = "vulkan"))` in `main.rs::run`).
   * **CPU fallback**: Pass `--cpu` (uses all available cores via `resolve_threads`).
2. **LLM Server (`llama-swap`)**:
   * Point `subs-rs` at the server via `--llm-url` or `$LLM_URL` / `$LLM_PORT`.
   * On GPUs with **8–12 GB VRAM** (e.g., RTX 3060/4060/4070), `plamo3-8b` and `hy-mt2-7b` fit fully in VRAM, jumping from ~10–12 tok/s to **40–70+ tok/s** (cutting a 1-hour movie from ~20 min down to **~3–5 min**).
   * On GPUs with **24 GB VRAM** (e.g., RTX 3090/4090), even `hy-mt2-30b` or `qwen3.5-35b` can run with most/all weights on-GPU, turning `TIGHT` RAM-bound jobs into fast local runs.
   * For multi-GPU or faster systems, update the preference lists in `auto_pick_translation_model` and `auto_pick_shorten_model` (`translate.rs`) if you want larger models chosen automatically by default.