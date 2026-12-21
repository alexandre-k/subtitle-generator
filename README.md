# subs-rs

Turn speech in any video or audio file into properly timed, readable `.srt` subtitles locally using [`whisper.cpp`](https://github.com/ggerganov/whisper.cpp) via `whisper-rs` (`0.16`), accelerated on NVIDIA GPUs (CUDA), Apple Silicon (Metal), Vulkan GPUs (AMD/Intel/NVIDIA), or CPU.

Includes optional subtitle **translation and movie reading-speed shortening** via any OpenAI-compatible server (such as `llama-swap`), letting you transcribe English speech and produce readable Japanese (or any other language) subtitles in a single command.

## Quick Start (Containerized CUDA Setup)

Run the setup script from this directory:

```bash
./setup.sh
```

`setup.sh` performs four steps without polluting your host OS:

1. Creates a Distrobox/Podman container named `cuda-dev` from an `nvidia/cuda:*-devel-ubuntu24.04` image (trying `13.0.2`, `13.0.1`, `13.0.0`, `12.9.1`, `12.8.1` in order) with `--nvidia` GPU access and build tools (`build-essential`, `cmake`, `clang`, `libclang-dev`, `pkg-config`, `curl`, `ffmpeg`, `git`).
2. Installs Rust inside the container if missing and compiles `subs-rs` with `--release --features cuda` targeting `CMAKE_CUDA_ARCHITECTURES=86` (RTX 3050 Ti). Host `~/.cargo/config.toml` wrappers/linkers (such as `sccache` / `mold`) are overridden inside the container.
3. Downloads the quantized Whisper model `ggml-large-v3-turbo-q5_0.bin` (~550 MB, fits comfortably in 4 GB VRAM) to `~/.cache/whisper-cpp/`.
4. Installs a launcher wrapper at `~/.local/bin/subs-rs` and verifies GPU visibility via `nvidia-smi -L`.

After making code changes, rebuild with `./setup.sh` (or `./setup.sh --rebuild` to also clean `whisper-rs-sys`).

### Direct Cargo Builds

If you already have `cmake`, `clang`/`libclang`, and `ffmpeg` installed directly on your machine:

```bash
cargo build --release                    # CPU only
cargo build --release --features cuda    # NVIDIA CUDA
cargo build --release --features vulkan  # Vulkan (AMD Radeon, Intel, NVIDIA)
cargo build --release --features metal   # Apple Silicon / macOS Metal
```

### macOS (Apple Silicon / Metal)

No Distrobox or CUDA container is needed on macOS — build natively with Metal GPU acceleration:

```bash
# 1. Prerequisites (Xcode Command Line Tools + Homebrew)
xcode-select --install
brew install cmake ffmpeg

# 2. Build & install launcher
cargo build --release --features metal
mkdir -p ~/.local/bin
cp target/release/subs-rs ~/.local/bin/subs-rs

# 3. Download the Whisper model (~550 MB)
mkdir -p ~/.cache/whisper-cpp
curl -fL --retry 3 -C - --progress-bar \
  -o ~/.cache/whisper-cpp/ggml-large-v3-turbo-q5_0.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin
```

- **Translation (`--to`):** Run `llama-server` / `llama-swap` natively with Metal (Apple Silicon unified memory lets larger models like `plamo3-8b` or `hy-mt2-7b` stay on GPU).
- **Diarization:** `scripts/diarize_rttm.sh` uses portable `mktemp -d` and automatically selects Apple Silicon MPS (`auto` or `--device mps`) when available.

## Usage

```bash
# Auto-detect spoken language -> movie.srt next to the input
subs-rs movie.mkv

# Force Japanese transcription with a tighter line width
subs-rs movie.mkv --lang ja --max-chars 22

# Translate any spoken language directly to English via Whisper -> movie.en.srt
subs-rs movie.mkv --translate

# Transcribe English & translate to Japanese via llama-swap (saves movie.srt + movie.ja.srt)
subs-rs movie.mkv --to ja

# Choose a specific translation model (supports aliases like plamo3-2b, plamo3-8b, hy-mt2-7b)
subs-rs movie.mkv --to ja --llm-model plamo3-8b
subs-rs movie.mkv --to ja --llm-model hy-mt2-1.8b-q4_k_m
subs-rs movie.mkv --to ja --llm-model qwen3.5-4b-q4_k_m

# Translate an existing .srt directly (skips Whisper)
subs-rs movie.srt --to ja --llm-model gemma-4-e2b-it-q4_k_m

# Translate without automatic movie-length shortening
subs-rs movie.srt --to ja --no-shorten

# Custom output path and forced CPU execution for Whisper
subs-rs podcast.mp3 -o transcript.srt --cpu

# Only the first 10 minutes (timestamps remain synced to the original video)
subs-rs movie.mkv --duration 10m
subs-rs movie.mkv --end 10:00

# Only 10 minutes starting from 25:00 (either --duration or --end)
subs-rs movie.mkv --start 25:00 --duration 10m
subs-rs movie.mkv --start 00:25:00 --end 00:35:00

# From 01:15:00 to the end (also works with .srt + --to)
subs-rs movie.mkv --start 01:15:00
subs-rs movie.srt --start 25:00 --duration 10m --to ja
```

### CLI Options

| Flag / Argument | Default | Description |
| --- | --- | --- |
| `<MEDIA>` | *(required)* | Input video, audio, or existing `.srt` file (with `--to`, skips Whisper) |
| `-m, --model <MODEL>` | `~/.cache/whisper-cpp/ggml-large-v3-turbo-q5_0.bin` | Path to a `ggml` Whisper `.bin` model file |
| `--lang <LANG>` | `auto` | Spoken language code (`ja`, `en`, `es`, `th`, …) or `auto` to detect |
| `--translate` | `false` | English subtitles via Whisper, whatever the spoken language (`<stem>.en.srt`) |
| `--to <TO>` | *(none)* | Target language (`ja`, `en`, `fr`, …) via OpenAI-compatible LLM (`llama-swap`) |
| `--llm-url <LLM_URL>` | `$LLM_URL` or `http://127.0.0.1:${LLM_PORT:-9931}/v1` | OpenAI-compatible LLM base URL |
| `--llm-model <LLM_MODEL>` | auto-pick from `/v1/models` | Translation model ID or alias (`hy-mt2-1.8b-q4_k_m`, `hy-mt2-7b`, `plamo3-2b`, `plamo3-8b`, `qwen3.5-2b-q4_k_m`, `qwen3.5-4b-q4_k_m`, `gemma-4-e2b-it-q4_k_m`, …) |
| `--shorten-model <SHORTEN_MODEL>` | auto-pick chat model | Chat model used to shorten over-budget cues after MT-only models (`hy-mt2*`, `plamo3*`) |
| `--llm-key <LLM_KEY>` | `$OPENAI_API_KEY` or `~/llm/api-key` | Bearer API key if the server requires one (skipped if `LLM_NO_KEY` or `~/llm/no-key`) |
| `--no-shorten` | `false` | Skip shortening translated subtitles that exceed movie reading speed |
| `--max-chars <MAX_CHARS>` | with `--to`: `18` CJK / `36` other; without `--to`: `22` CJK / `36` other | Target characters per line (or source width when `--to` is omitted) |
| `--source-max-chars <N>` | `--max-chars` if no `--to`, else `22` CJK / `36` other | Source characters per line (uses Whisper's detected language when `--lang auto`) |
| `--max-secs <SECS>` | `4.5` | Maximum duration of a single subtitle cue (applied in Pass 1 and Pass 2) |
| `--max-lines <N>` | `2` | Maximum lines per cue (clamped `>= 1`; `1` forces single-line cues and flushes speaker turns) |
| `--cps <RATE>` | `6.0` CJK / `15.0` other | Override target translation reading speed in characters per second |
| `--cue-gap <SECS>` | `0.45` | Pause threshold to start a new subtitle cue |
| `--turn-gap <SECS>` | `0.25` | Pause threshold to flush on a sentence end or speaker change |
| `--no-speaker-dashes` | `false` | Flush rapid speaker turns into separate cues instead of `- ` two-speaker cues |
| `--diarize-rttm <PATH>` | *(none)* | External RTTM speaker diarization file (multilingual: en, fr, ja, hi, es, zh, ...) |
| `--speaker-labels` | `false` | Prefix RTTM turns with `[S1] `, `[S2] `, ... instead of `- ` dashes (best for interviews/debugging; default `- ` dashes + separate cues recommended for movies) |
| `--audio-stream <IDX>` | ffmpeg default | Audio track index in multi-track containers (`ffmpeg -map 0:a:<idx>`) |
| `--start, --from <TIME>` | `0` | Start timestamp in media or `.srt` (`10:00`, `01:15:30`, `10m`, `600`, `1h30m`) |
| `--duration <TIME>` | *(to end)* | Duration to process from `--start` (conflicts with `--end`) |
| `--end <TIME>` | *(to end)* | End timestamp in media or `.srt` (conflicts with `--duration`) |
| `--normalize-audio` | `false` | Gentle `dynaudnorm` loudness leveling for quiet movie dialogue |
| `--no-speech-thold <F>` | `0.8` | Whisper Pass 1 no-speech probability threshold |
| `--logprob-thold <F>` | `-1.5` | Whisper Pass 1 average log-probability threshold |
| `--beam-size <N>` | `1` | Whisper Pass 1 beam size (`1` greedy, `5` beam search) |
| `--min-gap <SECS>` | `8.0` | Minimum uncovered gap for Pass 2 recall-biased rescue (`0` disables) |
| `-o, --out <OUT>` | next to input | Output `.srt` file path |
| `--cpu` | `false` | Run Whisper on CPU even if compiled with `cuda`, `vulkan`, or `metal` |
| `-t, --threads <THREADS>` | `4` on GPU, all cores on `--cpu` | CPU threads for Whisper (capped at 4 on GPU to reduce laptop heat) |

## Supported Languages (`--lang` and `--to`)

### `--lang`: Common Spoken Audio Codes (Whisper)

`--lang` is passed directly to `whisper.cpp` (default: `auto` to detect spoken audio automatically).

| Code | Language | Code | Language | Code | Language | Code | Language |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | English | `pt` | Portuguese | `hi` | Hindi | `da` | Danish |
| `ja` | Japanese | `it` | Italian | `th` | Thai | `no` | Norwegian |
| `zh` | Chinese | `ru` | Russian | `vi` | Vietnamese | `fi` | Finnish |
| `yue` | Cantonese | `nl` | Dutch | `km` | Khmer | `cs` | Czech |
| `ko` | Korean | `pl` | Polish | `id` | Indonesian | `el` | Greek |
| `fr` | French | `tr` | Turkish | `ms` | Malay | `he` | Hebrew |
| `es` | Spanish | `uk` | Ukrainian | `tl` | Tagalog | `fa` | Persian |
| `de` | German | `ar` | Arabic | `sv` | Swedish | `ro` | Romanian |

### `--lang`: Full 100-Code Whisper Reference Table

All 100 language codes supported by `whisper.cpp` (`g_lang`, IDs `0`–`99`):

| Code | Language | Code | Language | Code | Language | Code | Language |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `en` | English | `ro` | Romanian | `br` | Breton | `am` | Amharic |
| `zh` | Chinese | `da` | Danish | `eu` | Basque | `yi` | Yiddish |
| `de` | German | `hu` | Hungarian | `is` | Icelandic | `lo` | Lao |
| `es` | Spanish | `ta` | Tamil | `hy` | Armenian | `uz` | Uzbek |
| `ru` | Russian | `no` | Norwegian | `ne` | Nepali | `fo` | Faroese |
| `ko` | Korean | `th` | Thai | `mn` | Mongolian | `ht` | Haitian Creole |
| `fr` | French | `ur` | Urdu | `bs` | Bosnian | `ps` | Pashto |
| `ja` | Japanese | `hr` | Croatian | `kk` | Kazakh | `tk` | Turkmen |
| `pt` | Portuguese | `bg` | Bulgarian | `sq` | Albanian | `nn` | Nynorsk |
| `tr` | Turkish | `lt` | Lithuanian | `sw` | Swahili | `mt` | Maltese |
| `pl` | Polish | `la` | Latin | `gl` | Galician | `sa` | Sanskrit |
| `ca` | Catalan | `mi` | Maori | `mr` | Marathi | `lb` | Luxembourgish |
| `nl` | Dutch | `ml` | Malayalam | `pa` | Punjabi | `my` | Myanmar |
| `ar` | Arabic | `cy` | Welsh | `si` | Sinhala | `bo` | Tibetan |
| `sv` | Swedish | `sk` | Slovak | `km` | Khmer | `tl` | Tagalog |
| `it` | Italian | `te` | Telugu | `sn` | Shona | `mg` | Malagasy |
| `id` | Indonesian | `fa` | Persian | `yo` | Yoruba | `as` | Assamese |
| `hi` | Hindi | `lv` | Latvian | `so` | Somali | `tt` | Tatar |
| `fi` | Finnish | `bn` | Bengali | `af` | Afrikaans | `haw` | Hawaiian |
| `vi` | Vietnamese | `sr` | Serbian | `oc` | Occitan | `ln` | Lingala |
| `he` | Hebrew | `az` | Azerbaijani | `ka` | Georgian | `ha` | Hausa |
| `uk` | Ukrainian | `sl` | Slovenian | `be` | Belarusian | `ba` | Bashkir |
| `el` | Greek | `kn` | Kannada | `tg` | Tajik | `jw` | Javanese |
| `ms` | Malay | `et` | Estonian | `sd` | Sindhi | `su` | Sundanese |
| `cs` | Czech | `mk` | Macedonian | `gu` | Gujarati | `yue` | Cantonese |

### `--to`: Built-in Target Languages (`llama-swap` LLM Translation)

`--to` accepts any of the 21 built-in codes/aliases below (case-insensitive) via `parse_lang()` in `src/translate.rs`:

| Code | Accepted Aliases | Language Name | Default Output | Default Line / Speed Budget |
| --- | --- | --- | --- | --- |
| `ja` | `jp`, `jpn`, `japanese` | Japanese | `<stem>.ja.srt` | 18 chars/line · 6 chars/s |
| `en` | `eng`, `english` | English | `<stem>.en.srt` | 36 chars/line · 15 chars/s |
| `zh` | `cn`, `zho`, `chi`, `chinese`, `zh-cn`, `zh-hans` | Simplified Chinese | `<stem>.zh.srt` | 18 chars/line · 6 chars/s |
| `zh-TW` | `zh-hant` | Traditional Chinese | `<stem>.zh-TW.srt` | 18 chars/line · 6 chars/s |
| `ko` | `kr`, `kor`, `korean` | Korean | `<stem>.ko.srt` | 18 chars/line · 6 chars/s |
| `fr` | `fra`, `fre`, `french` | French | `<stem>.fr.srt` | 36 chars/line · 15 chars/s |
| `es` | `spa`, `spanish` | Spanish | `<stem>.es.srt` | 36 chars/line · 15 chars/s |
| `de` | `deu`, `ger`, `german` | German | `<stem>.de.srt` | 36 chars/line · 15 chars/s |
| `pt` | `por`, `portuguese` | Portuguese | `<stem>.pt.srt` | 36 chars/line · 15 chars/s |
| `it` | `ita`, `italian` | Italian | `<stem>.it.srt` | 36 chars/line · 15 chars/s |
| `ru` | `rus`, `russian` | Russian | `<stem>.ru.srt` | 36 chars/line · 15 chars/s |
| `th` | `tha`, `thai` | Thai | `<stem>.th.srt` | 36 chars/line · 15 chars/s |
| `vi` | `vie`, `vietnamese` | Vietnamese | `<stem>.vi.srt` | 36 chars/line · 15 chars/s |
| `km` | `khm`, `khmer` | Khmer | `<stem>.km.srt` | 36 chars/line · 15 chars/s |
| `hi` | `hin`, `hindi` | Hindi | `<stem>.hi.srt` | 36 chars/line · 15 chars/s |
| `ar` | `ara`, `arabic` | Arabic | `<stem>.ar.srt` | 36 chars/line · 15 chars/s |
| `id` | `ind`, `indonesian` | Indonesian | `<stem>.id.srt` | 36 chars/line · 15 chars/s |
| `nl` | `nld`, `dut`, `dutch` | Dutch | `<stem>.nl.srt` | 36 chars/line · 15 chars/s |
| `pl` | `pol`, `polish` | Polish | `<stem>.pl.srt` | 36 chars/line · 15 chars/s |
| `tr` | `tur`, `turkish` | Turkish | `<stem>.tr.srt` | 36 chars/line · 15 chars/s |
| `uk` | `ukr`, `ukrainian` | Ukrainian | `<stem>.uk.srt` | 36 chars/line · 15 chars/s |

> **Other languages:** `--to` is open-ended — you can pass any English language name (e.g. `--to swedish`, `--to tagalog`) with `hy-mt2-*`, `qwen3.5-*`, or `gemma-4-*`. For `plamo3-*`, prefer ISO language codes because PLaMo's Jinja template expects `target_lang` codes.

#### Model Family Coverage & Shortening Mode

| Model Family | Language Coverage | Shortening Mode |
| --- | --- | --- |
| `hy-mt2-1.8b-*` / `hy-mt2-7b-*` | 33+ languages | 2-stage synchronous (MT translate, then chat shorten) |
| `plamo3-2b` / `plamo3-8b` | 53 languages (`ja` ↔ `en` specialty) | 2-stage synchronous (MT translate, then chat shorten) |
| `qwen3.5-*` / `gemma-4-*` | 100–140+ languages | Combined 1-pass (+ same-model safety-net shorten) |

## FAQ & Common Gotchas

### If I already created `movie.srt`, does `subs-rs` skip Whisper when I just want to translate?
- **Pass the `.srt` file** (`subs-rs movie.srt --to ja`) → **Yes, skips `ffmpeg` and Whisper completely** and translates straight into `movie.ja.srt`.
- **Pass the video file** (`subs-rs movie.mp4 --to ja`) → **No, re-runs Whisper** on the video (overwriting `movie.srt`) before translating to `movie.ja.srt`.
- Because `subs-rs movie.mp4 --to ja` saves `movie.srt` before calling `llama-swap`, you can re-translate with another model anytime via `subs-rs movie.srt --to ja --llm-model ...` without re-transcribing.

### Why doesn't `--translate` translate English → Japanese? (`--translate` vs `--to`)
Whisper's built-in `--translate` mode only ever translates *any spoken language → English* (`--lang ja --translate` means *Japanese speech → English subtitles*). To translate English → Japanese (or any non-English target), use `--to ja`, which sends the cues to your OpenAI-compatible `llama-swap` server.

### Does subtitle shortening happen at the same time as translation or after?
- **Chat models (`qwen3.5-*`, `gemma-4-*`):** Shortening happens **at the same time** in one contextual batch pass (with `:fast` thinking disabled on Qwen), followed by a quick safety-net pass on the same loaded model for any cue still over budget.
- **Dedicated MT models (`hy-mt2-*`, `plamo3-*`):** Specialist MT models only translate and ignore or mistranslate shortening instructions, so `subs-rs` runs **synchronously in two stages** — Stage 1 translates all cues with the MT model, then Stage 2 swaps at most once on `llama-swap` to `--shorten-model` (auto-picked chat model) to shorten only cues too long to read comfortably while watching a movie.

### Why run `subs-rs` instead of `. ./target/release/subs-rs`, and how do I quote paths with spaces?
- Do **not** put a leading `. ` before the command — that tries to `source` the binary as a shell script.
- Run the `~/.local/bin/subs-rs` launcher (not `./target/release/subs-rs` directly on the host) so it enters the `cuda-dev` container where the CUDA shared libraries live.
- Wrap paths containing spaces in plain quotes **without** `\ ` escapes inside the quotes:
  ```sh
  subs-rs "/path/with spaces/20201027 - Executive Summary Uniswap.mp4"
  ```

### Why did `./setup.sh` look stuck, report `unable to find user <USER>`, or fail on `sccache` / `mold`?
- **Image download progress:** `./setup.sh` runs `podman pull` with full progress output (~5 GB `nvidia/cuda` image) and downloads the ~550 MB Whisper model with `curl --progress-bar`.
- **Interrupted first container boot:** On first start, Distrobox installs Ubuntu packages inside `cuda-dev` *before* creating your user in `/etc/passwd`. `./setup.sh` now checks for `container_setup_done` and streams live `podman logs` until ready, preventing `Error: unable to find user <USER>: no matching entries in passwd file`.
- **Host Cargo tools missing in container:** Because Distrobox shares `$HOME`, `./setup.sh` overrides host `~/.cargo/config.toml` settings (`sccache`, `-fuse-ld=mold`) inside the container build without changing your host config.

### How do I keep my laptop cool when using both CPU and NVIDIA GPU?
On laptops where the CPU and discrete NVIDIA GPU share cooling heatpipes, running both at full power causes temperatures to spike. A few ways to keep it cool:

- **Cap Whisper's CPU threads:** `subs-rs` defaults to **4 CPU threads on GPU** to avoid burning full CPU wattage alongside CUDA. Pass `-t 2` (or `--threads 2`) for even lower heat with minimal speed impact.
- **Pick `llama-swap` models that fit 100% in 4 GB VRAM:** Models larger than ~3.7 GB spill layers across both GPU and CPU on every token:
  - *Coolest (GPU-only):* `hy-mt2-1.8b-q4_k_m` (~1.2 GB), `qwen3.5-2b-q4_k_m` (~1.3 GB), `plamo3-2b` (~1.8 GB), `qwen3.5-4b-q4_k_m` (~2.7 GB), `gemma-4-e2b-it-q4_k_m` (~3.1 GB).
  - *Hotter (GPU + CPU split):* `hy-mt2-7b` (~4.6 GB), `plamo3-8b` (~5.3 GB), `huihui-qwen3.5-9b` (~5.6 GB), and larger MoE models.
- **Throttle CPU turbo boost while the GPU runs:**
  ```sh
  powerprofilesctl set power-saver   # switch back with: powerprofilesctl set balanced
  ```
- **Cap NVIDIA GPU wattage** (check allowed min/max first; not all laptop VBIOSes support this):
  ```sh
  nvidia-smi -q -d POWER
  sudo nvidia-smi -pl 35   # example: cap to 35 W (~10–15°C cooler, ~5–10% slower)
  ```
- **Avoid running Whisper and `llama-swap` concurrently** in separate terminals (`subs-rs movie.mp4 --to ja` already runs them sequentially and frees Whisper's VRAM before calling `llama-swap`).

## How It Works & Design Insights

### Zero-temp-file audio decoding (`load_audio`)
`subs-rs` spawns `ffmpeg` and reads its stdout directly into memory as raw 16 kHz mono 32-bit float PCM (`f32le`) — exactly what Whisper expects. There are no intermediate `.wav` files to write or clean up.

### Loop-free long-form Whisper inference (`run`)
Inference uses greedy decoding (`best_of: 1`), token-level timestamps (`token_timestamps = true`), `set_no_context(true)` to prevent repetitive hallucination loops during music or silence on full-length films, and defaults to **4 CPU threads on GPU** (override with `--threads`) to keep combined CPU+GPU laptop heat down while using all cores on `--cpu`. When `--to` is enabled, `WhisperState` and `WhisperContext` are dropped *before* calling `llama-swap`, freeing GPU VRAM on 4 GB cards right before the LLM loads.

### Script-aware sub-word joining (`tokens_to_words` & `no_space_script`)
Whisper emits BPE sub-word tokens in 10 ms units. `subs-rs` strips special tokens (`[_...]`, `<|...|>`), joins continuation sub-words for space-delimited scripts, and keeps spaceless scripts (Japanese, Chinese, Thai, Khmer, Lao, Burmese) joined without artificial spaces. Korean Hangul is excluded because Korean uses spaces.

### Readable subtitle pacing & multilingual speaker separation (`build_cues_with_turns`)
Words are grouped into cues of at most **`--max-lines` lines × `--source-max-chars`** (default `2` lines, `22` CJK / `36` other; `4.5s` max duration), splitting on pauses (`--cue-gap`, default `0.45s`), sentence endings (ignoring ellipses and abbreviations like `M.`, `Mme.`, `Dr.`), or speaker changes (`--turn-gap`, default `0.25s`). Pass `--diarize-rttm movie.rttm` (generated via `scripts/diarize_rttm.sh` with `pyannote.audio` or `sherpa-onnx`) for multilingual per-speaker separation across English, French, Japanese, Hindi, Spanish, and Chinese without bloating the Rust binary. Rapid speaker turns combine with `- ` dashes (or flush with `--no-speaker-dashes` / `--max-lines 1`), and `--speaker-labels` prefixes normalized `[S1] `, `[S2] `, ... tags (recommended for interviews/debugging; default `- ` dashes + separate cues work best for movies). A post-pass enforces `0.7s` minimum display time and clamps cue ends to `next_start - 0.05s`.

See [HOWTO.md](./HOWTO.md) for RTTM generation and 1-pass / 2-pass command examples.

### Adaptive LLM translation & movie-speed shortening (`src/translate.rs`)
Because different local translation models have different capabilities, `subs-rs` adapts automatically based on model class:

- **Chat/instruct models (`qwen3.5-*`, `gemma-4-*`, …):** Translates in contextual batches of 10 sentence groups (with 2 prior cues for dialogue continuity) and condenses each group to its span-based movie reading-speed character budget in the **same pass**. Any cue still over budget is shortened immediately on the same loaded model (with one tighter retry if still above budget). For Qwen thinking models, it uses `:fast` automatically (falling back to `chat_template_kwargs.enable_thinking = false`) to skip thinking tokens.
- **Dedicated MT specialists (`hy-mt2-*`, `plamo3-*`):** Runs **two synchronous stages** so `llama-swap` swaps models at most once:
  1. Translates every sentence group with each specialist's native format — Tencent's contextual prompt for `Hy-MT2`, or multi-turn `(user, assistant)` context + `chat_template_kwargs.target_lang` for `PLaMo-3 Translate`.
  2. Splits multi-cue groups back onto original timestamps (`split_translated_group`), checks every cue against the reading-speed budget (`6 chars/s` floor `10` CJK, `15 chars/s` floor `18` other, override via `--cps`, capped at `max_lines × max_chars`), and shortens only over-budget cues with `--shorten-model`.
- **Speaker & number preservation:** Dashed dialogue cues (`- ...\n- ...`) and `[S<n>] ` labels stay isolated across grouping, translation, and shortening; numeric groups (`1 000`, `1,000`, `10000`) are never split mid-number.
- **Balanced wrapping:** Re-wraps translated cues near midpoint with universal script-aware punctuation/combining-mark rules and Japanese kinsoku avoidance (or flattens to a single line when `--max-lines 1`).

### End-to-end and per-step timing (`TimedStep` & `fmt_dur`)
Every `subs-rs` run (and `./setup.sh`) tracks live elapsed time during long operations and prints a structured `Timing:` breakdown at the end — covering container/GPU launch (when invoked via the `~/.local/bin/subs-rs` launcher via `SUBS_RS_LAUNCH_NS`), `ffmpeg` audio decode, Whisper model load, transcription (with real-time factor), cue building / SRT parsing, translation, movie-speed shortening, SRT writing, and total start-to-end wall-clock duration (even on errors).

### Host-clean CUDA isolation (`setup.sh`)
Keeping the CUDA toolkit inside a `cuda-dev` Distrobox container avoids modifying an immutable or minimal Linux host. The `~/.local/bin/subs-rs` wrapper checks for `/dev/nvidia-uvm` (only invoking `sudo modprobe nvidia_uvm` and `nvidia-modprobe` if the NVIDIA compute device isn't already awake), canonicalizes existing file arguments with `realpath`, and executes inside `cuda-dev`. Because Distrobox shares the host network, `http://127.0.0.1:9931/v1` reaches `llama-swap` directly.

## Documentation Map

- [ARCHITECTURE.md](./ARCHITECTURE.md) — Compact technical spec of the pipeline, modules, constants, and container boundary.
- [STATUS.md](./STATUS.md) — Current state, known limitations, verification commands, and next steps.
