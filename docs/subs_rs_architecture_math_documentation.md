# `subs-rs` Architecture, Algorithms & Math Documentation

This document explains how `subs-rs` works under the hood across its two core source files:
- **`main.rs`**: Audio decoding, Whisper (`whisper.cpp`) transcription, token-to-word assembly, cue building, overlap/duration clamping, and orchestration.
- **`translate.rs`**: Sentence grouping, OpenAI-compatible (`llama-swap`) LLM translation, movie reading-speed budgeting, proportional re-splitting, and Unicode-aware line wrapping.

---

## 1. High-Level Pipeline

`subs-rs` runs in one of two modes depending on the input file extension:

1. **Media Input (video/audio)**
   $$\text{Media} \xrightarrow{\text{ffmpeg}} \text{16 kHz mono f32} \xrightarrow{\text{Whisper}} \text{Tokens} \xrightarrow{\text{build\_cues}} \text{Source SRT}$$
   If `--to <lang>` is supplied, the Whisper context and state are explicitly dropped inside a scoped block so **GPU VRAM is freed** before `llama-swap` loads an LLM.

2. **SRT Input (`.srt` + `--to <lang>`)**
   $$\text{SRT} \xrightarrow{\text{parse\_srt}} \text{Source Cues} \xrightarrow{\text{translate\_and\_shorten}} \text{Target SRT}$$

---

## 2. Audio & Whisper Transcription (`main.rs`)

### 2.1 Audio Decoding
`load_audio` spawns `ffmpeg` to decode any media stream to raw PCM:
- **Sample rate**: $16{,}000\text{ Hz}$
- **Channels**: $1$ (mono)
- **Format**: 32-bit little-endian float (`f32le`)

Audio duration in seconds is computed directly from the sample count:
$$\text{dur} = \frac{N_{\text{samples}}}{16000}$$

### 2.2 Real-Time Factor (RTF)
After transcription finishes, throughput is reported as:
$$\text{RTF} = \frac{\text{dur}}{\max(t_{\text{transcribe}},\, 0.001)}$$
For example, transcribing 10 minutes of audio in 30 seconds yields `20.0x real time`.

### 2.3 Thread Selection
`resolve_threads(explicit, gpu, avail)`:
- If `--threads n` is given: $\max(n, 1)$
- Else if running on GPU: $\text{clamp}(\text{avail}, 1, 4)$ (limits CPU heat/contention during GPU inference)
- Else (CPU mode): $\max(\text{avail}, 1)$

### 2.4 Sub-Word Token to Word Assembly
Whisper emits sub-word tokens with integer timestamps $(t_0, t_1)$ in **10 ms units**:
$$\text{start} = \frac{t_0}{100}, \qquad \text{end} = \frac{t_1}{100}$$
- Special tokens starting with `[_` or `<|` are discarded.
- **No-space scripts** (Japanese, Chinese, Thai, Khmer, Lao, Burmese) are detected via Unicode ranges in `no_space_script()`. Every token in those scripts becomes its own `Word` unit so they are never joined with spaces.
- For space-delimited scripts, a token without a leading space is appended to the previous word (extending its `end` timestamp).

---

## 3. Cue Building & Timing Constraints (`main.rs`)

`build_cues(words, max_chars, max_lines=2, max_secs=6.0, gap=0.8)` converts `Word` units into SRT cues:

1. **Forced Flush Conditions** (before adding a new word $w$):
   - Silence gap exceeds threshold: $w_{\text{start}} - t_{\text{last}} > 0.8\text{ s}$
   - Cue duration exceeds threshold: $w_{\text{end}} - t_{\text{first}} > 6.0\text{ s}$
   - Line would overflow `max_chars` **and** adding a line would reach `max_lines` ($2$).
   - After adding $w$: if $w$ ends with terminal punctuation (`.`, `?`, `!`, `。`, `？`, `！`) and the cue is already on its last line.

2. **Minimum Duration & Overlap Prevention**
   For each cue $i \in [0, n-1]$ with interval $[s_i, e_i]$, define the start of the next cue as:
   $$\text{next}_i = \begin{cases} s_{i+1} & \text{if } i + 1 < n \\ e_i + 2.0 & \text{if } i = n - 1 \end{cases}$$
   If $\text{next}_i > s_i$, the end time is clamped to guarantee at least $0.7\text{ s}$ visibility while keeping at least a $50\text{ ms}$ gap before the next cue:
   $$e'_i = \min\!\Big(\max(e_i,\, s_i + 0.7),\; \text{next}_i - 0.05\Big)$$

3. **SRT Timestamp Formatting**
   Given $t \ge 0$ in seconds, total milliseconds are $\text{ms} = \text{round}(t \cdot 1000)$:
   - Hours: $\lfloor \text{ms} / 3{,}600{,}000 \rfloor$
   - Minutes: $\lfloor \text{ms} / 60{,}000 \rfloor \bmod 60$
   - Seconds: $\lfloor \text{ms} / 1{,}000 \rfloor \bmod 60$
   - Milliseconds: $\text{ms} \bmod 1{,}000$

---

## 4. Sentence Grouping Before Translation (`translate.rs`)

Subtitle timestamp cuts frequently split a single sentence across multiple cues. Translating cues in isolation produces fragmented grammar.

`group_into_sentences(cues, max_gap=0.8, max_group_cues=5)` merges consecutive cue $i$ into the previous `SentenceGroup` $g$ if **all three** hold:
1. $g.\text{cues.len()} < 5$ (`MAX_GROUP_CUES`)
2. $s_i - g.\text{end} \le 0.8\text{ s}$ (`MAX_SENTENCE_GAP_SECS`)
3. $g.\text{source}$ does **not** end with terminal sentence punctuation (ignoring trailing closing quotes/brackets).

If either side uses a no-space script, the separator is `""`; otherwise `" "`.

---

## 5. Movie Reading-Speed Math (`translate.rs`)

### 5.1 Character Budget per Cue
`cue_char_limit(start, end, max_chars, is_cjk)` calculates the maximum readable characters for a cue:
- **Hard cap** (2 lines): $\text{hard\_cap} = \max(2 \cdot \text{max\_chars},\, 1)$
- **Effective duration**: $\text{dur} = \max(\text{end} - \text{start},\, 1.0)$
- **Characters per second (CPS)**:
  $$\text{cps} = \begin{cases} 8.0 & \text{if CJK (ja, zh, zh-TW, ko)} \\ 18.0 & \text{otherwise} \end{cases}$$
- **Minimum floor**:
  $$\text{floor} = \begin{cases} \min(12,\, \text{hard\_cap}) & \text{if CJK} \\ \min(22,\, \text{hard\_cap}) & \text{otherwise} \end{cases}$$
- **Final limit**:
  $$\text{limit} = \text{clamp}\!\big(\lceil \text{dur} \cdot \text{cps} \rceil,\; \text{floor},\; \text{hard\_cap}\big)$$

Defaults for `max_chars` in `main.rs` are **22** for CJK target languages and **42** otherwise.

### 5.2 Group Budget
When translating a `SentenceGroup` $g$ containing $k$ original cues, its budget is the sum of its constituent cue limits:
$$B_g = \max\!\left(\sum_{j=1}^{k} \text{cue\_char\_limit}(s_j, e_j, \text{max\_chars}, \text{is\_cjk}),\; 1\right)$$

---

## 6. Model Classification & Translation Strategies (`translate.rs`)

`classify_model` inspects the model ID (stripping any `:suffix` such as `:fast`) and routes to one of two pipelines:

| Model Kind | Matching Patterns | Translation Strategy | Shortening Strategy |
| :--- | :--- | :--- | :--- |
| **`Chat`** | `qwen3.5`, `gemma-4`, etc. | Batched (`BATCH_SIZE = 10`) with `CONTEXT_CUES = 2` previous pairs; translates **and** condenses to budget in one pass. Missing items fall back to `translate_chat_single`. | Safety-net pass on the **same loaded model** for any cue still over budget. |
| **`HyMt`** | `hy-mt`, `hunyuan-mt` | Stage 1: Cue-by-cue using Hy-MT2's native prompt format with `s -> t` context pairs. | Stage 2: Swaps **at most once** to a chat model (auto-picked or `--shorten-model`) for over-budget cues only. |
| **`PlamoTranslate`** | `plamo` + `translate`/`plamo2`/`plamo3` | Stage 1: Cue-by-cue using alternating `user`/`assistant` context turns and `chat_template_kwargs` (`target_lang`, optional `source_lang`). | Stage 2: Same as `HyMt`. |

### 6.1 Thinking-Model Fast Path
For Qwen thinking models (`qwen3.5`, `qwen3_5`, `qwen3.6`, `qwen3_6`, `qwen4`), `LlmClient::chat` automatically appends `:fast` to the model ID. If the server responds with HTTP `400` or `404`, it sets `fast_unsupported = true` and retries with `chat_template_kwargs: { "enable_thinking": false }`.

### 6.2 Output Cleaning
`clean_output` strips `<think>...</think>` and `<thought>...</thought>` blocks, removes common prefixes (`Translation:`, `Translated:`, `訳:`, `翻訳:`), and strips wrapping quotes (`"..."`, `“...”`, `「...」`, `『...』`) unless the source text itself was quoted.

---

## 7. Proportional Re-Splitting & Split Scoring (`translate.rs`)

After a `SentenceGroup` of $k$ cues is translated into a string of length $L$ characters, `split_translated_group` maps it back onto the original timestamps.

### 7.1 Early-Exit (Keep as One Cue)
It does **not** split if:
- $k \le 1$ or the translation is empty
- $L < 4k$ (too short to form $k$ meaningful cues)
- $L \le 2 \cdot \text{max\_chars}$ **and** $g.\text{end} - g.\text{start} \le 7.0\text{ s}$

### 7.2 Cumulative Weighting
Each cue $i \in [0, k-1]$ gets a weight $w_i$ based on source character lengths (falling back to durations if total source length is 0):
$$w_i = \begin{cases} \dfrac{\text{src\_len}_i}{\sum_j \text{src\_len}_j} & \text{if } \sum_j \text{src\_len}_j > 0 \\[8pt] \dfrac{\max(e_i - s_i,\, 0.1)}{\sum_j \max(e_j - s_j,\, 0.1)} & \text{otherwise} \end{cases}$$

For cue $i < k - 1$, the ideal split index is:
$$W_i = \sum_{j=0}^{i} w_j, \qquad \text{target}_i = \text{round}(L \cdot W_i)$$
To guarantee at least 1 character per remaining cue, the search is bounded to:
$$\text{lo} = \min(\text{start\_idx} + 1,\; L - (k - 1 - i)), \qquad \text{hi} = \max(L - (k - 1 - i),\; \text{lo})$$

### 7.3 Split Index Cost Function
Both `best_split_index` (group splitting) and `wrap_cue_text` (2-line wrapping around $\text{mid} = \lfloor L/2 \rfloor$) minimize the same penalty score over candidate indices $i \in [\text{lo}, \text{hi}]$, where `prev = chars[i - 1]` and `next = chars[i]`:

1. **Forbidden starts (`is_no_line_start(next)`)**: Skipped completely. Includes:
   - Combining marks, diacritics, vowel signs, variation selectors (e.g., `0x0300..=0x036F`, Devanagari, Bengali, Thai, Lao, Khmer, Arabic harakat, Hebrew niqqud, Japanese combining dakuten/handakuten)
   - Sentence/clause punctuation and closing brackets/quotes across Latin, CJK, Arabic, Indic, Thai/Khmer/Lao/Myanmar, Armenian, Ethiopic, Tibetan
   - Japanese small kana (`っ`, `ゃ`, `ゅ`, `ょ`, `ァ`, `ヶ`, etc.) and iteration/prolonged marks (`々`, `ー`, `〜`)
2. **Distance penalty**: $d = |i - \text{target}|$
3. **Boundary penalty**:
   $$\text{score}(i) = \begin{cases} d & \text{if } \text{prev} \text{ or } \text{next} \text{ is whitespace} \\ d + 1 & \text{if } \text{is\_break\_after\_punct}(\text{prev}) \\ d + 4 & \text{if text has Japanese kana and } \text{prev} \in \{\text{は, が, を, に, で, と, も, の}\} \\ d + 12 & \text{if } \text{spaceless} \\ \text{skip} & \text{otherwise} \end{cases}$$

---

## 8. Two-Line Cue Wrapping (`translate.rs`)

`wrap_cue_text(text, max_chars)`:
1. Splits existing lines (and any LLM-inserted `" / "` separators). If there are $\le 2$ lines and all are $\le \text{max\_chars}$, they are kept as-is.
2. Otherwise, flattens the lines and checks if total length $L \le \text{max\_chars}$. If so, returns a single line.
3. For a balanced 2-line split, computes the valid window so neither line exceeds `max_chars`:
   $$\text{min\_split} = \max(L - \text{max\_chars},\, 1), \qquad \text{max\_split} = \min(\text{max\_chars},\, L - 1)$$
4. Searches `best_in_range(min_split, max_split)` around $\text{mid} = \lfloor L/2 \rfloor$ using the cost function above, falling back to `best_in_range(1, L - 1)` and finally `clamp(mid, 1, L - 1)`.