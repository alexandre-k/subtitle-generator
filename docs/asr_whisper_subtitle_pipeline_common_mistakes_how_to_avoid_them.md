# ASR & Whisper Subtitle Pipelines: Common Mistakes & How to Avoid Them

A practical engineering guide to the most common design mistakes when building speech-to-subtitle pipelines with Whisper (`whisper.cpp`), and the patterns, math, and algorithms to avoid them in future projects.

> **GitHub rendering note:** All diagrams use **Mermaid** and all equations use fenced ```` ```math ```` blocks so they render cleanly on GitHub without Markdown escaping issues.

---

## 1. Common Mistakes & How to Avoid Them

### Mistake 1: Trusting Default Skip Thresholds on Non-Studio Audio
* **The mistake:** Leaving `whisper.cpp` at its defaults (`no_speech_thold ≈ 0.6`, `logprob_thold ≈ -1.0`, `entropy_thold ≈ 2.4`) and assuming every spoken word will be transcribed.
* **Why it hurts:** Defaults tuned for clean podcasts or audiobooks routinely classify movie dialogue over music, rain, or SFX as "no speech" and silently drop entire 30-second windows.
* **How to avoid it:**
  * Expose thresholds as CLI flags so users can tune recall without recompiling.
  * Raise `no_speech_thold` (e.g., `0.8` for Pass 1) and lower `logprob_thold` (e.g., `-1.5`) when targeting films or noisy recordings.
  * Pair looser thresholds with a silence gate and hallucination filter so you don't trade missing dialogue for junk tags.

### Mistake 2: Running a Single Greedy Pass with No Fallback
* **The mistake:** Running `SamplingStrategy::Greedy { best_of: 1 }` once over the entire file with no retry mechanism on long uncovered stretches.
* **Why it hurts:** Greedy decoding is fast on clean speech, but when it fails on a noisy 30-second chunk, nothing catches the gap—while running beam search on the entire film wastes GPU time on easy dialogue.
* **How to avoid it:** Use a **two-pass architecture**: keep Pass 1 fast (greedy), then run a targeted **Pass 2 gap rescue** (beam search + relaxed thresholds + soft gain lift) strictly on non-silent gaps `>= min_gap` seconds.

### Mistake 3: Relying on `--lang auto` for Media with Non-Speech Intros
* **The mistake:** Defaulting to automatic language detection even when the user already knows the spoken language.
* **Why it hurts:** Studio logos, silence, music, or foreign credits at the start of a movie can steer detection wrong.
* **How to avoid it:** Always pass `--lang <code>` when known, and lock Pass 2 to the explicit or detected movie language rather than re-running detection on short noisy gaps.

### Mistake 4: Naive Audio Extraction (`-ac 1` Only)
* **The mistake:** Calling `ffmpeg -i input -ac 1 -ar 16000` with no audio-stream selector (`-map`) and no loudness normalization.
* **Why it hurts:** Multi-track `.mkv`/`.mp4` containers may pick the wrong audio stream (e.g., commentary or dub), and high-dynamic-range movie mixes bury whispered dialogue well below Whisper's speech threshold.
* **How to avoid it:**
  * Always expose an audio track selector (`--audio-stream <idx>` → `-map 0:a:<idx>`).
  * Offer optional dynamic loudness leveling (`-af dynaudnorm=f=150:g=15:m=10`).
  * Keep `ffmpeg` for container decoding rather than rewriting demuxers in Rust, because real-world movies rely on codecs like `AC-3`, `E-AC-3`, `DTS`, and `TrueHD` alongside `dynaudnorm` and surround downmix filters.

### Mistake 5: Unclamped Timestamps & Tight-Gap Inversion
* **The mistake:** Assuming token timestamps are always non-negative/ordered and applying `e.max(s + 0.7).min(next - 0.05)` without guarding the case where `next - s < 0.05`.
* **Why it hurts:** When two consecutive cues start less than `50 ms` apart, `next - 0.05 < s` creates an inverted cue (`end < start`) that many video players silently hide.
* **How to avoid it:** Clamp `t0 >= 0`, `t1 >= t0`, and merged word end times monotonically; handle `next <= s + 0.05` explicitly so `end >= start` always holds.

### Mistake 6: Debugging Downstream & Upstream Together
* **The mistake:** Re-running Whisper **and** LLM translation/shortening on every test iteration when debugging missing original-language cues.
* **Why it hurts:** Translation and shortening dominate iteration time even though the bug happened during audio decoding or ASR.
* **How to avoid it:** Always isolate the pipeline: debug on a short sliced `.wav` scene first, generate and verify the source `.srt` alone, and only run `--to <lang>` once the source `.srt` is complete.

---

## 2. Recommended Two-Pass Architecture

Reusing the already-loaded `WhisperState` and in-memory 16 kHz mono PCM buffer (`Vec<f32>`) avoids reloading the model or decoding the video twice.

```mermaid
flowchart TD
    A[Media File] -->|"ffmpeg (-map, optional dynaudnorm)"| B[In-memory 16 kHz mono f32 PCM]
    B -->|"Pass 1: Tunable thresholds + optional beam search"| C[Tokens -> Words -> Cues]
    C --> D["find_gaps(min_gap = 8.0s)"]
    D -->|"No long gaps"| H[Final SRT Output]
    D -->|"Gaps found"| E["split_gap_windows (<= 25s + 1.0s pad)"]
    E --> F{"slice_rms >= 0.002?"}
    F -->|"No (dead silence)"| G[Skip window]
    F -->|"Yes (active audio)"| I["boost_slice (target RMS 0.08, max 8x, tanh)"]
    I --> J["Pass 2: BeamSearch(5), no_speech=0.95, logprob=-2.0, entropy=2.8"]
    J --> K["Midpoint ownership filter + is_likely_hallucination"]
    K --> L["Merge rescued cues + sort + enforce_cue_timing"]
    L --> H
```

---

## 3. Reusable Algorithms & Math

### 3.1 Gap Detection (`find_gaps`)

Given sorted cues `[s_i, e_i]` and total audio duration `D`, scan for three kinds of uncovered intervals with length `>= min_gap`:

1. **Leading gap:** `[0, s_0]` if `s_0 >= min_gap`
2. **Interior gaps:** `[e_i, s_{i+1}]` for each consecutive pair where `s_{i+1} - e_i >= min_gap`
3. **Trailing gap:** `[e_{n-1}, D]` if `D - e_{n-1} >= min_gap`

If there are zero Pass 1 cues and `D >= 1.0 s`, treat `[0, D]` as a single gap.

### 3.2 Window Splitting with Overlap Padding (`split_gap_windows`)

Divide long gaps into non-overlapping **ownership windows** of at most `RESCUE_WINDOW_SECS = 25.0 s` so each chunk fits comfortably inside Whisper's 30-second decoder context:

```math
n = \max\!\left(\left\lceil \frac{\text{end} - \text{start}}{25.0} \right\rceil,\, 1\right), \qquad \text{step} = \frac{\text{end} - \text{start}}{n}
```

Pad each audio slice by `1.0 s` on both sides so words crossing a boundary aren't cut in half:

```math
\text{audio\_s} = \max(\text{win\_s} - 1.0,\, 0.0), \qquad \text{audio\_e} = \min(\text{win\_e} + 1.0,\, D)
```

To prevent duplicate words in the overlap zones, assign each rescued word to a window strictly by its **midpoint**:

```math
\text{mid} = \frac{w_{\text{start}} + w_{\text{end}}}{2}
```

```rust
let mid = 0.5 * (w.start + w.end);
if mid >= win_s && mid < hi_bound {
    gap_words.push(w);
}
```

### 3.3 RMS Loudness & Silence Gate (`slice_rms`)

Before spending GPU time on a window, compute its **Root Mean Square (RMS)** amplitude:

```math
\text{RMS} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} x_i^2}
```

* If `RMS < 0.002` (roughly `-54 dBFS`, since `20 * log10(0.002) ≈ -53.98 dBFS`), skip the window as **dead silence** to prevent hallucinated text over quiet credits.

### 3.4 Soft-Limited Gain Boost (`boost_slice`)

For quiet active audio (`0.002 <= RMS < 0.08`), lift loudness toward `RESCUE_TARGET_RMS = 0.08` with gain capped at `RESCUE_MAX_GAIN = 8.0`:

```math
g = \min\!\left(\frac{0.08}{\text{RMS}},\, 8.0\right), \qquad y_i = \tanh(g \cdot x_i)
```

* **Why `tanh`?** Linear multiplication (`g * x_i`) hard-clips sudden SFX spikes to `±1.0`, creating harsh distortion. `tanh(u)` stays nearly linear for quiet speech (`tanh(0.1) ≈ 0.0997`) while smoothly compressing loud transients toward `±1.0`.

```rust
let gain = (target_rms / rms).min(max_gain);
samples.iter().map(|&x| (x * gain).tanh()).collect()
```

### 3.5 Tight-Gap Timing Hardening (`enforce_cue_timing`)

Explicitly guard all three spacing regimes so `end >= start` always holds:

```math
e'_i = \begin{cases}
\min\!\big(\max(e_i,\, s_i + 0.7),\; \text{next}_i - 0.05\big) & \text{if } \text{next}_i > s_i + 0.05 \\
\text{next}_i & \text{if } s_i < \text{next}_i \le s_i + 0.05 \\
\max(e_i,\, s_i + 0.05) & \text{if } \text{next}_i \le s_i
\end{cases}
```

```rust
cues[i].1 = if next > s + 0.05 {
    e.max(s + 0.7).min(next - 0.05)
} else if next > s {
    next
} else {
    e.max(s + 0.05)
};
```

### 3.6 Hallucination Filtering (`is_likely_hallucination`)

Because relaxed Pass 2 thresholds (`no_speech_thold = 0.95`, `logprob_thold = -2.0`) can invent tags or loops on noise, drop rescued cues that match any of:

1. Empty or composed only of music/punctuation glyphs (`♪`, `♫`, `♩`, `♬`, `.`, `…`, `-`, `—`).
2. Exact non-speech tags (`[music]`, `(music)`, `[音楽]`, `（音楽）`, `[applause]`, `[silence]`, `[laughter]`, etc.).
3. A repeated pattern of length `1..=6` characters repeating `>= 5` times across the entire cue (e.g., `ああああああああああああ`).
4. Six or more whitespace-separated words where `>= 80%` (`same * 5 >= words.len() * 4`) are identical (e.g., `no no no no no no`).

---

## 4. Design Tradeoffs

| Decision | Benefit | Tradeoff / Cost |
| :--- | :--- | :--- |
| **Pass 2 gap rescue vs. full-movie beam search** | Keeps Pass 1 fast (greedy) and spends `BeamSearch(5)` only on missed stretches. | Very short missed lines inside gaps `< min_gap` (default `8.0 s`) won't trigger Pass 2 unless you lower `--min-gap` or increase `--beam-size`. |
| **Relaxed Pass 2 thresholds** | Recovers whispered, accented, or music-backed speech. | Slightly higher false-positive risk on singing/SFX; mitigated by `slice_rms` and `is_likely_hallucination`. |
| **Optional `--normalize-audio` (`dynaudnorm`)** | Lifts quiet dialogue uniformly before Pass 1 even runs. | Slightly raises background noise floor in quiet scenes; kept opt-in. |
| **Reusing in-memory `Vec<f32>` PCM** | No second `ffmpeg` decode and no temporary `.wav` files on disk. | Holds full 16 kHz mono float audio in RAM (~230 MB/hour). |
| **Keeping `ffmpeg` subprocess** | Supports disc/broadcast codecs (`AC-3`, `E-AC-3`, `DTS`, `TrueHD`) and built-in `dynaudnorm`/pan filters. | Requires `ffmpeg` installed at runtime. |

---

## 5. Technical Glossary

* **`no_speech_thold`:** Probability threshold (`0.0–1.0`) above which Whisper considers a 30-second window to contain no speech. **Higher** values make Whisper more reluctant to skip windows.
* **`logprob_thold`:** Average token log-probability threshold (negative; closer to `0` = more confident). **Lower** values (e.g., `-1.5`, `-2.0`) retain less-certain speech.
* **`entropy_thold`:** Compression-ratio / entropy threshold used to detect garbled or repetitive decoding output. Higher values tolerate noisier audio before aborting.
* **Beam Search (`BeamSearch { beam_size: 5 }`):** Tracks the top `5` candidate word sequences at each step instead of committing to the single highest-probability token (greedy). Slower, higher recall on noisy audio.
* **Temperature & `temperature_inc`:** Sampling randomness controls. Starting at `0.0` (deterministic) with `temperature_inc = 0.2` lets `whisper.cpp` retry failing chunks before giving up.
* **`suppress_blank`:** Prevents Whisper from emitting empty/blank tokens at the start of a segment.
* **RMS (Root Mean Square):** Standard mathematical measure of average signal loudness/power over a slice of audio samples.
* **dBFS (Decibels Relative to Full Scale):** Logarithmic loudness scale where `0 dBFS` is maximum digital amplitude (`±1.0`). `-54 dBFS` (`RMS ≈ 0.002`) is near silence.
* **Soft Limiting (`tanh`):** Smoothly compressing large amplified spikes toward `±1.0` instead of abruptly chopping them off (hard clipping).
* **`dynaudnorm`:** `ffmpeg`'s Dynamic Audio Normalizer filter (`f=150:g=15:m=10`), adjusting gain smoothly over time to bring quiet dialogue up.
* **Container vs. Audio Codec:** A container (`.mp4`, `.mkv`, `.webm`) is the wrapper format. A codec (`AAC`, `Opus`, `AC-3`, `E-AC-3`, `DTS`, `TrueHD`) is the compression format of the audio stream inside it.
* **Hallucination (ASR):** Text invented by Whisper when decoding silence, music, or heavy noise (such as `[Music]` tags or repeated phrases).
* **Borrowing / Move Semantics (`E0382`):** In Rust, `for x in vec` *moves* (consumes) `vec`, so calling `vec.len()` afterward fails to compile. Use `for &x in &vec` to borrow without consuming.