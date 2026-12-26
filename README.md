<div align="center">

# SubMaker

**Local GPU-accelerated subtitle generation, speaker diarization, and LLM movie translation — in one fast Rust CLI and dark-mode desktop studio.**

[![CI](https://github.com/alexandre-k/subtitle-generator/actions/workflows/ci.yml/badge.svg)](https://github.com/alexandre-k/subtitle-generator/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/alexandre-k/subtitle-generator?display_name=tag)](https://github.com/alexandre-k/subtitle-generator/releases)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](./LICENSE)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](#download--install)

[Quick Start](#quick-start) · [Features](#why-submaker) · [Studio GUI](#submaker-studio) · [CLI Recipes](#cli-usage-recipes) · [Developers](#for-developers) · [FAQ](#faq--common-gotchas)

</div>

Turn any video, audio file, or existing `.srt` into properly timed, readable subtitles locally using [`whisper.cpp`](https://github.com/ggerganov/whisper.cpp) (`whisper-rs 0.16`) on **NVIDIA CUDA**, **Apple Silicon Metal**, **Vulkan**, or **CPU**. Pair it with any OpenAI-compatible LLM server (such as `llama-swap`) to translate and condense subtitles to comfortable movie reading speeds — even on a **4 GB VRAM laptop GPU**.

![SubMaker Studio Workspace](./docs/images/studio-workspace.png)

---

## Why SubMaker?

- **100% Local & Private** — Your movies, audio tracks, and transcripts never leave your machine.
- **Built for 4 GB+ GPUs** — Automatic cross-process GPU locking (`flock`) and synchronous `llama-swap` unload/handoff keep Whisper CUDA, the diarizer, and local LLMs from colliding with OOM errors.
- **Fewer Hallucinations** — Silero VAD + diarization speech regions drop words Whisper invents over music or silence.
- **Two-Pass Speech Recall** — Greedy Pass 1 transcription followed by a recall-biased Pass 2 gap rescue recovers quiet or music-backed dialogue.
- **Token-Free Speaker Diarization** — Decoupled RTTM diarization via [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (default, no Hugging Face token required), [DiariZen](https://github.com/BUTSpeechFIT/DiariZen) (>8 speakers), or `sherpa-onnx` (CPU). Quick two-speaker exchanges become `- line one` / `- line two` dialogue cues (or `[S1]` tags for interviews).
- **Movie-Ready LLM Translation** — Groups split sentences before translation so mid-sentence cuts aren't mistranslated, re-splits onto original timestamps, and condenses over-budget lines to target reading speed (`cps`).
- **Universal Script Support** — Script-aware cue building, number preservation (`1 000`, `1,000`), Unicode punctuation/combining-mark line breaks, and Japanese kinsoku rules across Latin, CJK, Arabic, Thai, Indic, and more.
- **Zero-Bloat Studio GUI** — Standalone Rust web studio (`subs-rs-gui`) with live telemetry, inline cue editing, and `.srt` / `.ass` / `.vtt` / `.txt` export.

---

## Quick Start

### Download & Install

Grab a prebuilt archive from [Releases](https://github.com/alexandre-k/subtitle-generator/releases) — every package bundles both `subs-rs` and `subs-rs-gui`:

| Platform | Package | Notes |
| --- | --- | --- |
| **Linux (AppImage)** | `subs-rs-linux-x86_64.AppImage` | Single-file portable app (`chmod +x` and run; includes `ffmpeg` + Vulkan) |
| **Linux (Flatpak)** | `subs-rs-linux-x86_64.flatpak` | `flatpak install --user subs-rs-linux-x86_64.flatpak` → `flatpak run io.github.alexandre_k.SubtitleGenerator` |
| **Linux (Tarball)** | `subs-rs-linux-x86_64.tar.gz` | Vulkan (NVIDIA, AMD, Intel, or CPU) + `ffmpeg` |
| **Linux (CUDA)** | `subs-rs-linux-x86_64-cuda.tar.gz` | NVIDIA CUDA 12 runtime + cuBLAS |
| **macOS (Apple Silicon)** | `subs-rs-macos-arm64.dmg` / `.tar.gz` | Drag `SubMaker.app` to Applications (Metal GPU + `ffmpeg` included) |
| **Windows** | `subs-rs-windows-x86_64.zip` | Unpack and double-click `subs-rs-gui.exe` or `Start SubMaker.bat` (Vulkan + `ffmpeg.exe`) |

### Run Your First Job

```bash
# Transcribe a video -> writes movie.srt next to the file
subs-rs movie.mkv

# Transcribe + translate to Japanese via local llama-swap -> writes movie.srt + movie.ja.srt
subs-rs movie.mkv --to ja

# Launch the desktop Studio UI (opens http://127.0.0.1:8765)
subs-rs-gui
```

### Zero-Setup First Run

You don't need to hunt down models, `ffmpeg`, or Python environments beforehand. On first run, SubMaker fetches only what is missing (with progress in the terminal or GUI log):

- **Whisper & VAD models** — `ggml-large-v3-turbo-q5_0.bin` (~550 MB, fits in 4 GB VRAM) and `ggml-silero-v6.2.0.bin` (~1 MB) cached in `~/.cache/whisper-cpp` (Linux), `~/Library/Caches/whisper-cpp` (macOS), or `%LOCALAPPDATA%\whisper-cpp` (Windows).
- **`ffmpeg`** — Uses `ffmpeg` from `PATH` if it supports `eac3` (Dolby Digital Plus); otherwise downloads a static build from PyPI's `imageio-ffmpeg` wheel (~70 MB, SHA-256 verified). Override with `SUBS_RS_FFMPEG`.
- **Diarization (`--diarize`)** — Uses `uv` from `PATH` (or downloads the official `uv` wheel) to create an isolated venv (`~/.venvs/nemotron`, etc.) with its own Python.

> **Pre-warm or run offline:** Use `subs-rs --prepare [--diarize]` to download everything ahead of time, or `--offline` (`SUBS_RS_OFFLINE=1`) to forbid network downloads and fail fast with OS package instructions.

---

## SubMaker Studio

SubMaker Studio (`subs-rs-gui`) is a standalone Rust web server with embedded HTML/CSS/JS — zero external CDN requests and no GTK/WebKit dev headers required. By default it launches the streamlined **SubMaker** UI; pass `--geek` (or build with `--features geek`) for the full **SubMaker Studio** interface.

### Workspace — Configure, Monitor & Inspect Side-by-Side
Drag and drop a video, audio, or `.srt` file, tune Whisper / Diarization / Translation settings, watch all 6 pipeline steps and VRAM handoffs live, and edit source/translated cues inline with real-time reading-speed (`cps`) badges.

![SubMaker Studio Workspace](./docs/images/studio-workspace.png)

### Models & VRAM — Hardware Telemetry & Local Model Registry
Monitor live GPU VRAM headroom, configure sequential handoff policy (`--no-unload-llm`, `--pause-llm`, `--unload-llm-after`), cap Whisper CPU threads for thermals, manage Whisper GGML models, and load or unload `llama-swap` models.

![SubMaker Studio Models and VRAM Settings](./docs/images/studio-models-vram.png)

### Export & Format Options — Multi-Format Subtitle Output
Export translated, bilingual, or source-only tracks as **SubRip (`.srt`)**, **Styled SSA (`.ass`)**, **WebVTT (`.vtt`)**, or **Plain Transcript (`.txt`)** with UTF-8, UTF-8 BOM, or Shift-JIS encoding and LF/CRLF line endings.

![SubMaker Studio Export and Format Options Modal](./docs/images/studio-export-modal.png)

---

## CLI Usage Recipes

```bash
# Auto-detect spoken language -> movie.srt next to the input
subs-rs movie.mkv

# Force Japanese transcription with a tighter line width + speaker diarization
subs-rs movie.mkv --lang ja --max-chars 22 --diarize

# Translate any spoken language directly to English via Whisper -> movie.en.srt
subs-rs movie.mkv --translate

# Transcribe & translate to Japanese via llama-swap (saves movie.srt + movie.ja.srt)
subs-rs movie.mkv --to ja

# Choose a specific translation model (supports aliases like plamo3-2b, plamo3-8b, hy-mt2-7b)
subs-rs movie.mkv --to ja --llm-model plamo3-8b
subs-rs movie.mkv --to ja --llm-model qwen3.5-4b-q4_k_m

# Translate an existing .srt directly (skips ffmpeg & Whisper)
subs-rs movie.srt --to ja --llm-model gemma-4-e2b-it-q4_k_m

# Translate without automatic movie-length shortening
subs-rs movie.srt --to ja --no-shorten

# Process a specific time slice (timestamps remain synced to the original video)
subs-rs movie.mkv --start 25:00 --duration 10m
subs-rs movie.srt --start 00:25:00 --end 00:35:00 --to ja

# Custom output path and forced CPU execution
subs-rs podcast.mp3 -o transcript.srt --cpu
```

<details>
<summary><strong>Full CLI Options Reference</strong> (click to expand)</summary>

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
| `--llm-key <LLM_KEY>` | `$OPENAI_API_KEY` or `~/llm/api-key` | Bearer API key if required (skipped if `LLM_NO_KEY` or `~/llm/no-key`) |
| `--no-shorten` | `false` | Skip shortening translated subtitles that exceed movie reading speed |
| `--max-chars <MAX_CHARS>` | with `--to`: `18` CJK / `36` other; else `22` CJK / `36` other | Target characters per line (or source width when `--to` is omitted) |
| `--source-max-chars <N>` | `--max-chars` if no `--to`, else `22` CJK / `36` other | Source characters per line |
| `--max-secs <SECS>` | `4.5` | Maximum duration of a single subtitle cue |
| `--max-lines <N>` | `2` | Maximum lines per cue (`1` forces single-line cues and flushes speaker turns) |
| `--cps <RATE>` | `6.0` CJK / `15.0` other | Override target translation reading speed in characters per second |
| `--cue-gap <SECS>` | `0.45` | Pause threshold to start a new subtitle cue |
| `--turn-gap <SECS>` | `0.25` | Pause threshold to flush on a sentence end or speaker change |
| `--no-speaker-dashes` | `false` | Keep each speaker in their own cue instead of `- ` two-speaker dialogue cues |
| `--diarize` | `false` | Run speaker diarization first and write/use `<media>.rttm` |
| `--diarize-only` | `false` | Only diarize and write the RTTM, then exit |
| `--diarize-rttm <PATH>` | *(none)* | Use an external RTTM speaker diarization file |
| `--diarize-backend <NAME>` | `nemotron` | Backend: `nemotron`, `diarizen`, `sherpa-onnx`, or `pyannote` |
| `--diarize-device <MODE>` | `auto` | Diarization device: `auto`, `cuda`, `mps`, or `cpu` |
| `--diarize-model <REPO\|DIR>` | backend default | Override model for `nemotron` or `diarizen` |
| `--min-speakers <N>`, `--max-speakers <N>` | *(none)* | Speaker-count hints (`diarizen`/`pyannote`; equal values fix count for `sherpa-onnx`) |
| `--diarize-batch-size <N>` | `8` | DiariZen batch size |
| `--cluster-threshold <F>` | `0.5` | `sherpa-onnx` clustering threshold (lower = more speakers) |
| `--torch-index <URL>` | from `nvidia-smi` | PyTorch wheel index for diarization setup (or `pypi`) |
| `--speaker-labels` | `false` | Prefix RTTM turns with `[S1] `, `[S2] `, … instead of `- ` dashes |
| `--vad-model <PATH>` | `<cache>/whisper-cpp/ggml-silero-v6.2.0.bin` | Silero VAD model used to drop non-speech hallucinations |
| `--vad-threshold <F>` | `0.35` | Silero VAD speech probability threshold (lower keeps quieter speech) |
| `--no-vad` | `false` | Keep every Whisper word, even outside detected speech |
| `--audio-stream <IDX>` | ffmpeg default | Audio track index in multi-track containers (`ffmpeg -map 0:a:<idx>`) |
| `--start, --from <TIME>` | `0` | Start timestamp (`10:00`, `01:15:30`, `10m`, `600`, `1h30m`) |
| `--duration <TIME>` | *(to end)* | Duration to process from `--start` (conflicts with `--end`) |
| `--end <TIME>` | *(to end)* | End timestamp (conflicts with `--duration`) |
| `--normalize-audio` | `false` | Gentle `dynaudnorm` loudness leveling for quiet movie dialogue |
| `--no-speech-thold <F>` | `0.8` | Whisper Pass 1 no-speech probability threshold |
| `--logprob-thold <F>` | `-1.5` | Whisper Pass 1 average log-probability threshold |
| `--beam-size <N>` | `1` | Whisper Pass 1 beam size (`1` greedy, `5` beam search) |
| `--min-gap <SECS>` | `8.0` | Minimum uncovered gap for Pass 2 recall-biased rescue (`0` disables) |
| `--prepare` | `false` | Check `ffmpeg` and download missing models (plus diarization env with `--diarize`), then exit |
| `--offline`, `--no-auto-download` | `false` | Never download models, `ffmpeg`, `uv`, or Python environments (`SUBS_RS_OFFLINE=1`) |
| `-o, --out <OUT>` | next to input | Output `.srt` file path |
| `--cpu` | `false` | Run Whisper on CPU even if compiled with GPU support |
| `--no-unload-llm` | `false` | Do not automatically unload local `llama-swap` models before Whisper GPU |
| `--pause-llm` | `false` | Pause local `llama-swap` while Whisper runs on GPU (resumes on finish) |
| `--unload-llm-after` | `false` | Unload local `llama-swap` models immediately after `--to` translation |
| `-t, --threads <THREADS>` | `4` on GPU, all cores on `--cpu` | CPU threads for Whisper (capped at 4 on GPU to reduce laptop heat) |

</details>

---

## Supported Languages (`--lang` & `--to`)

`--lang` defaults to `auto` and accepts any of the **100 Whisper language codes** (`en`, `ja`, `zh`, `yue`, `ko`, `fr`, `es`, `de`, `th`, `ar`, `hi`, …).

`--to` accepts **21 built-in language codes/aliases** with tuned reading-speed budgets (`18 chars/line · 6 cps` for CJK, `36 chars/line · 15 cps` for other scripts), or any English language name for open-ended LLM translation (e.g. `--to swedish`).

| Model Family | Language Coverage | Shortening Mode |
| --- | --- | --- |
| `hy-mt2-1.8b-*` / `hy-mt2-7b-*` | 33+ languages | 2-stage synchronous (MT translate, then chat shorten) |
| `plamo3-2b` / `plamo3-8b` | 53 languages (`ja` ↔ `en` specialty) | 2-stage synchronous (MT translate, then chat shorten) |
| `qwen3.5-*` / `gemma-4-*` | 100–140+ languages | Combined 1-pass (+ same-model safety-net shorten) |

<details>
<summary><strong>All 100 Whisper <code>--lang</code> codes & 21 built-in <code>--to</code> target budgets</strong> (click to expand)</summary>

#### `--lang`: All 100 Whisper Codes (`whisper.cpp`)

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

#### `--to`: Built-in Target Languages (`llama-swap` LLM Translation)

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

> **Note:** For `plamo3-*`, prefer ISO language codes because PLaMo's Jinja template expects `target_lang` codes.

</details>

---

## How It Works

```text
Video/Audio ─▶ ffmpeg stdout pipe (16 kHz mono f32le, optional dynaudnorm)
            ─▶ Silero VAD speech regions (CPU) ∪ RTTM speech
            ─▶ Whisper Pass 1 + Pass 2 gap rescue [dropped here to free VRAM]
            ─▶ tokens_to_words() ─▶ merge_split_numbers() ─▶ drop words outside speech
            ─▶ [assign_speakers(RTTM)] ─▶ build_cues_with_turns() + dialogue merge ─▶ <stem>.srt
      OR .srt ─▶ translate::parse_srt()
    [if --to] ─▶ group_into_sentences() ─▶ llama-swap /v1 ─▶ split_translated_group()
              ─▶ movie-speed shortening ─▶ script-aware wrap ─▶ <stem>.<lang>.srt
```

- **Zero-temp-file audio decoding** — `ffmpeg` streams raw 16 kHz mono `f32le` PCM straight into memory.
- **Loop-free long-form inference** — Uses `set_no_context(true)` to eliminate repetitive hallucination loops over music/silence, and caps GPU runs to **4 CPU threads** by default to keep laptop thermals down.
- **Adaptive LLM translation** — Chat models (`qwen3.5-*`, `gemma-4-*`) translate and condense in contextual batches (with `:fast` thinking suppression on Qwen). Dedicated MT models (`hy-mt2-*`, `plamo3-*`) translate natively in Stage 1 and swap at most once to a chat model in Stage 2 to shorten only over-budget cues.
- **Automatic GPU VRAM coordination** — Uses a shared OS lock (`$HOME/.cache/subs-rs/gpu-vram.lock`) and synchronous local `llama-swap` unloading across `subs-rs`, diarization, and `llm tui`. See [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md).

---

## For Developers

### Repository Layout

```text
subs-rs/
├── src/
│   ├── main.rs        # CLI (clap), ffmpeg audio pipe, Whisper 2-pass, cue builder, SRT writer
│   ├── translate.rs   # SRT parser, OpenAI-compatible client, sentence grouping, shortening, wrapping
│   ├── diarize.rs     # Rust diarization runner (uv venvs, torch index detection, RTTM output)
│   ├── gpu.rs         # Cross-process flock GPU lock & synchronous llama-swap unload/pause guard
│   ├── models.rs      # Whisper/VAD model cache, Hugging Face downloads, SHA-256 & .lock handling
│   ├── deps.rs        # ffmpeg discovery & fallback check (eac3 support)
│   └── tools.rs       # Pinned PyPI-wheel fetcher (imageio-ffmpeg, uv)
├── gui/               # Standalone Axum web studio crate (subs-rs-gui, default + --features geek)
├── scripts/diarize/   # Embedded Python diarization backends (nemotron, diarizen, sherpa-onnx, pyannote)
├── packaging/         # Linux AppImage & Flatpak builders
├── justfile           # Dev recipes (CLI, both GUIs, AppImage, Flatpak, ffmpeg check)
├── setup.sh           # Host-clean Distrobox/Podman CUDA build & launcher installer (Linux)
└── setup.ps1          # Windows build helper
```

### Building from Source

#### Direct Cargo Builds
Requires `cmake`, `clang`/`libclang`, and `ffmpeg`:

```bash
# CLI
cargo build --release                    # CPU only
cargo build --release --features cuda    # NVIDIA CUDA
cargo build --release --features vulkan  # Vulkan (AMD Radeon, Intel, NVIDIA)
cargo build --release --features metal   # Apple Silicon / macOS Metal

# Studio GUI (separate crate in gui/)
cargo build --release --manifest-path gui/Cargo.toml                  # SubMaker UI (default)
cargo build --release --manifest-path gui/Cargo.toml --features geek  # Full SubMaker Studio UI
```

#### Using `just` or `setup.sh`
- **All-in-one (`justfile`):** Run `just` to list recipes, or `just all` to check `ffmpeg`, build the CLI (CUDA in Distrobox on Linux+NVIDIA, Metal on macOS, CPU fallback), and build both GUI variants into `~/.local/bin`.
- **Containerized Linux CUDA (`./setup.sh`):** Provisions a `cuda-dev` Distrobox/Podman container (`nvidia/cuda:*-devel-ubuntu24.04`), compiles `subs-rs` with `--features cuda`, builds `subs-rs-gui`, and installs toolbox-safe launchers at `~/.local/bin/subs-rs` and `~/.local/bin/subs-rs-gui`. Pass `--rebuild` to clean `whisper-rs-sys`.
- **macOS (Apple Silicon):** `xcode-select --install && brew install cmake ffmpeg && cargo build --release --features metal`.

### Running Checks & Tests

Both the root crate and `gui/` must pass formatting, Clippy (`-D warnings`), and unit tests (matching `.github/workflows/ci.yml`):

```bash
# Root CLI crate
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test

# Studio GUI crate
cargo fmt --manifest-path gui/Cargo.toml --all -- --check
cargo clippy --manifest-path gui/Cargo.toml --all-targets -- -D warnings
cargo clippy --manifest-path gui/Cargo.toml --all-targets --features geek -- -D warnings
cargo test --manifest-path gui/Cargo.toml
```

### Contributing

Contributions are welcome! Before opening a PR:
1. Read [AGENTS.md](./AGENTS.md) for coding conventions (universal multi-language/script rules, sentence grouping, VRAM scoping, and testing expectations).
2. Check [ARCHITECTURE.md](./ARCHITECTURE.md) and [STATUS.md](./STATUS.md) for the module map, constants, and current priorities.
3. Keep commits small and focused, and ensure all `fmt`, `clippy`, and `test` checks pass.

---

## FAQ & Common Gotchas

<details>
<summary><strong>If I already created <code>movie.srt</code>, does SubMaker skip Whisper when translating?</strong></summary>

- **Pass the `.srt` file** (`subs-rs movie.srt --to ja`) → **Yes**, skips `ffmpeg` and Whisper completely and writes `movie.ja.srt`.
- **Pass the video file** (`subs-rs movie.mp4 --to ja`) → **No**, re-runs Whisper (overwriting `movie.srt`) before translating to `movie.ja.srt`.

</details>

<details>
<summary><strong>What's the difference between <code>--translate</code> and <code>--to</code>?</strong></summary>

Whisper's built-in `--translate` only ever translates *any spoken language → English*. To translate to Japanese or any other language, use `--to <lang>` (e.g. `--to ja`), which uses your OpenAI-compatible `llama-swap` server.

</details>

<details>
<summary><strong>Why run <code>subs-rs</code> instead of <code>./target/release/subs-rs</code> on Linux?</strong></summary>

Run the `~/.local/bin/subs-rs` wrapper so it enters the `cuda-dev` container where CUDA shared libraries live (it also delegates via `flatpak-spawn --host` / `distrobox-host-exec` when invoked from inside a toolbox/container). Wrap paths containing spaces in plain quotes **without** `\ ` escapes:

```sh
subs-rs "/path/with spaces/movie.mp4"
```

</details>

<details>
<summary><strong><code>ffmpeg</code> reports <code>no decoder found for: eac3</code></strong></summary>

Fedora's default `ffmpeg-free` omits the Dolby Digital Plus (`eac3`) decoder. SubMaker automatically downloads a static `ffmpeg` with full codecs on first run; if using `--offline` or your system `ffmpeg`, enable RPM Fusion Free and install `libavcodec-freeworld`:
- **Fedora Atomic (`rpm-ostree`):** `rpm-ostree install libavcodec-freeworld && systemctl reboot`
- **Fedora / toolbox (`dnf`):** `sudo dnf install libavcodec-freeworld` (with RPM Fusion Free enabled)

</details>

<details>
<summary><strong>How do I keep my laptop cool on GPU runs?</strong></summary>

- SubMaker defaults to **4 CPU threads on GPU** (use `-t 2` for even lower heat).
- Pick `llama-swap` models that fit 100% in 4 GB VRAM: `hy-mt2-1.8b-q4_k_m` (~1.2 GB), `qwen3.5-2b-q4_k_m` (~1.3 GB), `plamo3-2b` (~1.8 GB), `qwen3.5-4b-q4_k_m` (~2.7 GB), `gemma-4-e2b-it-q4_k_m` (~3.1 GB).
- Optionally run `powerprofilesctl set power-saver` during long encodes.

</details>

---

## Documentation Map

- [ARCHITECTURE.md](./ARCHITECTURE.md) — Compact technical spec of the pipeline, modules, constants, and container boundary.
- [STATUS.md](./STATUS.md) — Current state, known limitations, verification commands, and next steps.
- [HOWTO.md](./HOWTO.md) — Streaming, token-free RTTM speaker diarization (`nemotron` / `diarizen` / `sherpa-onnx` / `pyannote`), and 1-pass / 2-pass command recipes.
- [AGENTS.md](./AGENTS.md) — Coding, multi-language, and testing guidelines for contributors and coding agents.
- [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md) — Automated GPU VRAM locking and `llama-swap` / `llm tui` coordination.
- [design/subs_rs_design_system.md](./design/subs_rs_design_system.md) — Design system and tokens for SubMaker Studio.

## License

Licensed under the [Apache License, Version 2.0](./LICENSE).
