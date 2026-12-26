# subs-rs

**Local GPU-accelerated subtitle generation, speaker diarization, and LLM movie translation — in one fast Rust CLI and dark-mode desktop studio.**

Turn any video, audio file, or existing `.srt` into properly timed, readable subtitles locally using [`whisper.cpp`](https://github.com/ggerganov/whisper.cpp) (`whisper-rs 0.16`) on NVIDIA CUDA, Apple Silicon Metal, Vulkan, or CPU. Pair it with any OpenAI-compatible LLM server (such as `llama-swap`) to translate and condense subtitles to comfortable movie reading speeds — even on a **4 GB VRAM laptop GPU**.

![subs-rs Studio Workspace](./docs/images/studio-workspace.png)

---

## Table of Contents

- [Why subs-rs?](#why-subs-rs)
- [Screenshots (`subs-rs Studio`)](#screenshots-subs-rs-studio)
- [Quick Start](#quick-start)
  - [Download a Release (Linux, macOS, Windows)](#download-a-release-linux-macos-windows)
  - [Containerized CUDA Setup (Linux)](#containerized-cuda-setup-linux)
  - [Launch the Desktop GUI (`subs-rs Studio`)](#launch-the-desktop-gui-subs-rs-studio)
  - [Direct Cargo Builds](#direct-cargo-builds)
  - [macOS (Apple Silicon / Metal)](#macos-apple-silicon--metal)
- [CLI Usage Recipes](#cli-usage-recipes)
- [CLI Options Reference](#cli-options-reference)
- [Supported Languages (`--lang` and `--to`)](#supported-languages---lang-and---to)
  - [Common Spoken Audio Codes (`--lang`)](#--lang-common-spoken-audio-codes-whisper)
  - [Full 100-Code Whisper Reference](#--lang-full-100-code-whisper-reference-table)
  - [Built-in Translation Targets (`--to`)](#--to-built-in-target-languages-llama-swap-llm-translation)
  - [Model Family Coverage & Shortening Mode](#model-family-coverage--shortening-mode)
- [How It Works](#how-it-works)
- [FAQ & Common Gotchas](#faq--common-gotchas)
- [Documentation Map](#documentation-map)

---

## Why subs-rs?

- **100% Local & Private:** Your movies, audio tracks, and transcripts never leave your machine.
- **Built for 4 GB+ GPUs:** Automatic cross-process GPU locking (`flock`) and synchronous `llama-swap` unload/handoff keep Whisper CUDA, the diarizer, and local LLMs from colliding with OOM errors.
- **Fewer invented words:** Silero VAD + diarization speech regions drop words Whisper writes over music or silence.
- **Two-Pass Speech Recall:** Greedy Pass 1 transcription followed by a recall-biased Pass 2 gap rescue recovers quiet or music-backed dialogue.
- **Universal Multi-Language Support:** Script-aware cue building, number preservation (`1 000`, `1,000`), punctuation/combining-mark line breaks, and Japanese kinsoku rules work across Latin, CJK, Arabic, Thai, Indic, and more.
- **Token-free Speaker Diarization & Dialogue Cues:** Decoupled RTTM diarization with [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) on a current PyTorch (default, no Hugging Face token, small enough for 4 GB VRAM), [DiariZen](https://github.com/BUTSpeechFIT/DiariZen) for casts of more than 8 speakers, or `sherpa-onnx` (CPU). Quick two-speaker exchanges become `- line one` / `- line two` dialogue cues (or `[S1]` tags for interviews).
- **Movie-Ready LLM Translation:** Groups split sentences before translation so mid-sentence cuts aren't mistranslated, re-splits onto original timestamps, and condenses over-budget lines to target reading speed (`cps`).
- **Optional Zero-Bloat Studio GUI:** A standalone Rust web studio (`gui/`) with live telemetry, inline cue editing, and multi-format export (`.srt`, `.ass`, `.vtt`, `.txt`).

---

## Screenshots (`subs-rs Studio`)

### Workspace — Configure, Monitor & Inspect Side-by-Side
Drag and drop a video, audio, or `.srt` file, tweak Whisper / Diarization / Translation settings in the collapsible sidebar, watch all 6 pipeline steps and VRAM handoffs live, and edit source/translated cues inline with real-time reading-speed (`cps`) badges.

![subs-rs Studio Workspace](./docs/images/studio-workspace.png)

### Models & VRAM — Hardware Telemetry & Local Model Registry
Monitor live GPU VRAM headroom, configure sequential handoff policy (`--no-unload-llm`, `--pause-llm`, `--unload-llm-after`), cap Whisper CPU threads for thermals, verify/download Whisper GGML binaries, and load or unload `llama-swap` models.

![subs-rs Studio Models and VRAM Settings](./docs/images/studio-models-vram.png)

### Export & Format Options — Multi-Format Subtitle Output
Export translated, bilingual, or source-only tracks as **SubRip (`.srt`)**, **Styled SSA (`.ass`)**, **WebVTT (`.vtt`)**, or **Plain Transcript (`.txt`)** with UTF-8, UTF-8 BOM, or Shift-JIS encoding and LF/CRLF line endings.

![subs-rs Studio Export and Format Options Modal](./docs/images/studio-export-modal.png)

---

## Quick Start

### Download a Release (Linux, macOS, Windows)

Each [release](https://github.com/alexandre-k/subtitle-generator/releases) has ready-made archives with both `subs-rs` and `subs-rs-gui`:

| Archive / Package | Platform & GPU backend |
|---|---|
| `subs-rs-linux-x86_64.AppImage` | **Linux (easiest)**: single-file portable app with `subs-rs`, `subs-rs-gui`, `ffmpeg`, and Vulkan (`chmod +x` and double-click or run `./subs-rs-linux-x86_64.AppImage`) |
| `subs-rs-linux-x86_64.flatpak` | **Linux (Flatpak)**: single-file Flatpak bundle (`flatpak install --user subs-rs-linux-x86_64.flatpak`, then `flatpak run io.github.alexandre_k.SubtitleGenerator`) |
| `subs-rs-linux-x86_64.tar.gz` | Linux archive with Vulkan (NVIDIA, AMD, Intel; CPU without a GPU) + `ffmpeg`. |
| `subs-rs-linux-x86_64-cuda.tar.gz` | Linux archive with CUDA, when available. Needs the NVIDIA driver plus the CUDA 12 runtime and cuBLAS. |
| `subs-rs-macos-arm64.dmg` | **macOS (Apple Silicon, easiest)**: drag `SubMaker.app` to Applications (Metal GPU + `ffmpeg` included) |
| `subs-rs-macos-arm64.tar.gz` | macOS Apple Silicon CLI/GUI archive (Metal + `ffmpeg`) |
| `subs-rs-windows-x86_64.zip` | **Windows**: unpack and double-click `subs-rs-gui.exe` or `Start SubMaker.bat` (Vulkan + `ffmpeg.exe` included) |

Unpack it and run `subs-rs movie.mkv` or `subs-rs-gui` (or launch the AppImage / Flatpak / macOS app). Nothing else has to be installed first: Whisper/VAD models and optional diarization environments download on first use (see [First run](#first-run-models-ffmpeg-and-diarization-download-themselves)). The `Release` workflow (`.github/workflows/release.yml`) builds all packages for every `v*` tag (and on manual `workflow_dispatch`).

### Containerized CUDA Setup (Linux)

Run the setup script from the repository root on the **host** (not inside a toolbox/container) to keep your host OS clean:

```bash
./setup.sh
```

`setup.sh` performs four steps:

1. Creates a Distrobox/Podman container named `cuda-dev` from an `nvidia/cuda:*-devel-ubuntu24.04` image with `--nvidia` GPU access and build tools (`build-essential`, `cmake`, `clang`, `libclang-dev`, `pkg-config`, `curl`, `ffmpeg`, `git`).
2. Installs Rust inside the container if missing and compiles `subs-rs` with `--release --features cuda` targeting `CMAKE_CUDA_ARCHITECTURES=86` (RTX 3050 Ti). Host `~/.cargo/config.toml` wrappers/linkers (such as `sccache` / `mold`) are overridden automatically.
3. Builds the GUI (`gui/target/release/subs-rs-gui`) in the same container.
4. Installs launchers at `~/.local/bin/subs-rs-gui` and a toolbox-safe `~/.local/bin/subs-rs` (works from both the host and inside toolboxes/containers via `flatpak-spawn --host` / `distrobox-host-exec`), and verifies GPU visibility via `nvidia-smi -L`.

After making code changes, rebuild with `./setup.sh` (or `./setup.sh --rebuild` to also clean `whisper-rs-sys`).

### First run: models, ffmpeg and diarization download themselves

Neither `setup.sh` nor a release installs anything else. The first time `subs-rs` (or a GUI job) runs, it fetches only what is missing, with progress shown in the terminal or the GUI log:

- **Whisper and VAD models:** `ggml-large-v3-turbo-q5_0.bin` (~550 MB, fits comfortably in 4 GB VRAM) and `ggml-silero-v6.2.0.bin` (~1 MB), into `~/.cache/whisper-cpp` on Linux, `~/Library/Caches/whisper-cpp` on macOS, or `%LOCALAPPDATA%\whisper-cpp` on Windows (an existing `~/.cache/whisper-cpp` is still used).
- **ffmpeg:** the `ffmpeg` on `PATH` when it has the `eac3` (Dolby Digital Plus) decoder. Otherwise, for example with no ffmpeg or with Fedora's `ffmpeg-free`, a static build with full codecs from the [`imageio-ffmpeg`](https://pypi.org/project/imageio-ffmpeg/) wheel on PyPI (~70 MB), into `<cache>/subs-rs/bin/ffmpeg` (`ffmpeg.exe` on Windows). Both Whisper and diarization use that same binary. `SUBS_RS_FFMPEG` forces a path.
- **Diarization (`--diarize`, or diarization in the GUI):** [`uv`](https://docs.astral.sh/uv/) from `PATH` or, if missing, the official `uv` wheel from PyPI into `<cache>/subs-rs/bin/uv`. `uv` then creates the backend's venv (`~/.venvs/nemotron`, `~/.venvs/sherpa-onnx`, ...) with a private Python, so Python does not have to be installed either. DiariZen also needs `git`.

Each download goes to a `.part` file, is checked (PyPI's SHA-256 for `ffmpeg` and `uv`), and is renamed into place when complete. A `<name>.lock` file lock (and `<cache>/subs-rs/diarize-setup.lock` for venvs) makes a second run or GUI job wait instead of downloading or installing the same thing twice. `subs-rs --prepare [--diarize]` does all of this ahead of time without a media file (`--prepare --diarize-only` sets up only diarization), and `--offline` (alias `--no-auto-download`, or `SUBS_RS_OFFLINE=1`) never downloads: it fails fast with install steps for your OS (`rpm-ostree`, `dnf`, `apt`, `brew`, `winget`).

### Launch the Desktop GUI (`subs-rs Studio`)

The GUI lives in [`gui/`](./gui) (`subs-rs-gui`) as a standalone Rust binary with embedded HTML/CSS/JS — zero external CDN requests and no GTK/WebKit dev headers required.

```bash
# Build and launch
cargo build --release --manifest-path gui/Cargo.toml
./gui/target/release/subs-rs-gui

# If your host ~/.cargo/config.toml references sccache/mold not on PATH (e.g. Fedora Sway Atomic)
CARGO_BUILD_RUSTC_WRAPPER="" RUSTC_WRAPPER="" RUSTFLAGS="" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=cc \
  cargo build --release --manifest-path gui/Cargo.toml
./gui/target/release/subs-rs-gui
```

By default, `subs-rs-gui` launches the simplified **SubMaker** UI (`design/simple_studio`). Pass `--geek` at runtime — or build with `--features geek` — to launch the original full-featured **subs-rs Studio** UI (and `--simple` to override a `--features geek` build default). It serves at `http://127.0.0.1:8765` and opens your browser automatically; pass `--no-open`, `--host`, `--port`, `--subs-bin`, `--diarize-script`, or `--llm-url` to customize (`./gui/target/release/subs-rs-gui --help`). It uses the `subs-rs` next to it (as in a release archive), else `~/.local/bin/subs-rs`, `target/release/subs-rs` or `subs-rs` on `PATH`, and diarizes with `subs-rs --diarize-only`, so it needs no Bash; `--diarize-script` runs a script with bash instead.

### Direct Cargo Builds

If `cmake`, `clang`/`libclang`, and `ffmpeg` are installed directly on your machine:

```bash
cargo build --release                    # CPU only
cargo build --release --features cuda    # NVIDIA CUDA
cargo build --release --features vulkan  # Vulkan (AMD Radeon, Intel, NVIDIA)
cargo build --release --features metal   # Apple Silicon / macOS Metal
```

### macOS (Apple Silicon / Metal)

No Distrobox or CUDA container is needed on macOS:

```bash
# 1. Prerequisites
xcode-select --install
brew install cmake ffmpeg

# 2. Build & install launcher
cargo build --release --features metal
mkdir -p ~/.local/bin
cp target/release/subs-rs ~/.local/bin/subs-rs

# 3. Optional: download the Whisper and VAD models now (otherwise the first run does it)
subs-rs --prepare
```

- **Translation (`--to`):** Run `llama-server` / `llama-swap` natively with Metal (unified memory lets larger models like `plamo3-8b` or `hy-mt2-7b` stay on GPU).
- **Diarization:** the default Nemotron backend uses Apple Silicon MPS (`auto` or `--device mps`); `--backend sherpa-onnx` is a lighter CPU alternative.

---

## CLI Usage Recipes

```bash
# Auto-detect spoken language -> movie.srt next to the input
subs-rs movie.mkv

# Force Japanese transcription with a tighter line width
subs-rs movie.mkv --lang ja --max-chars 22

# Translate any spoken language directly to English via Whisper -> movie.en.srt
subs-rs movie.mkv --translate

# Transcribe & translate to Japanese via llama-swap (saves movie.srt + movie.ja.srt)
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

---

## CLI Options Reference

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
| `--no-speaker-dashes` | `false` | Keep each speaker in their own cue instead of `- ` two-speaker dialogue cues (merged when both lines are complete, fit one line each, and are `<= 1.2s` apart) |
| `--diarize-rttm <PATH>` | *(none)* | External RTTM speaker diarization file (multilingual: en, fr, ja, hi, es, zh, ...) |
| `--diarize` | `false` | Diarize first (setting up the backend's Python environment on first use) and use the resulting `<media>.rttm` |
| `--diarize-only` | `false` | Only diarize: write the RTTM (to `--out`, default `<media>.rttm`) and exit; with `--prepare`, only set up diarization |
| `--diarize-device <MODE>` | `auto` | Diarization device: `auto`, `cuda`, `mps`, or `cpu` (`--cpu` also selects `cpu`) |
| `--diarize-model <REPO\|DIR>` | backend default | Model for `nemotron` or `diarizen` |
| `--min-speakers <N>`, `--max-speakers <N>` | *(none)* | Speaker-count hints (diarizen/pyannote; equal values fix the count for sherpa-onnx) |
| `--diarize-batch-size <N>` | `8` | DiariZen batch size |
| `--cluster-threshold <F>` | `0.5` | sherpa-onnx clustering threshold (lower = more speakers) |
| `--torch-index <URL>` | from `nvidia-smi` | PyTorch wheel index for the diarization setup (or `pypi`) |
| `--diarize-backend <NAME>` | `nemotron` | Backend for `--diarize`: `nemotron`, `diarizen`, `sherpa-onnx`, or `pyannote` |
| `--offline`, `--no-auto-download` | `false` | Never download models, `ffmpeg`, `uv` or Python environments; fail fast if something is missing (also `SUBS_RS_OFFLINE=1`) |
| `--prepare` | `false` | Only check `ffmpeg` and download missing models (plus the diarization environment with `--diarize`), then exit; no media file needed |
| `--vad-model <PATH>` | `<cache>/whisper-cpp/ggml-silero-v6.2.0.bin` | Silero VAD model used to drop words Whisper invents outside speech (the default downloads on first use, and is skipped with a note if it cannot be downloaded) |
| `--vad-threshold <F>` | `0.35` | Silero VAD speech probability threshold (lower keeps quieter speech) |
| `--no-vad` | `false` | Keep every Whisper word, even outside detected speech (disables VAD and RTTM speech gating) |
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
| `--no-unload-llm` | `false` | Do not automatically unload local `llama-swap` models before loading Whisper on GPU |
| `--pause-llm` | `false` | Pause local `llama-swap` while Whisper runs on GPU (resumes automatically when Whisper finishes) |
| `--unload-llm-after` | `false` | Unload local `llama-swap` models immediately after `--to` translation finishes |
| `-t, --threads <THREADS>` | `4` on GPU, all cores on `--cpu` | CPU threads for Whisper (capped at 4 on GPU to reduce laptop heat) |

---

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

### Model Family Coverage & Shortening Mode

| Model Family | Language Coverage | Shortening Mode |
| --- | --- | --- |
| `hy-mt2-1.8b-*` / `hy-mt2-7b-*` | 33+ languages | 2-stage synchronous (MT translate, then chat shorten) |
| `plamo3-2b` / `plamo3-8b` | 53 languages (`ja` ↔ `en` specialty) | 2-stage synchronous (MT translate, then chat shorten) |
| `qwen3.5-*` / `gemma-4-*` | 100–140+ languages | Combined 1-pass (+ same-model safety-net shorten) |

---

## How It Works

```text
Video/Audio ─▶ ffmpeg stdout pipe (16 kHz mono f32le, optional dynaudnorm)
            ─▶ Silero VAD speech regions (CPU) ∪ RTTM speech
            ─▶ Whisper Pass 1 + Pass 2 gap rescue [dropped here to free VRAM]
            ─▶ tokens_to_words() ─▶ merge_split_numbers() ─▶ drop words outside speech
            ─▶ [assign_speakers(RTTM)] ─▶ build_cues_with_turns() + dialogue merge ─▶ save <stem>.srt
      OR .srt ─▶ translate::parse_srt()
    [if --to] ─▶ group_into_sentences() ─▶ llama-swap /v1 ─▶ split_translated_group()
              ─▶ movie-speed shortening ─▶ script-aware wrap ─▶ <stem>.<lang>.srt
```

- **Zero-temp-file audio decoding:** `ffmpeg` streams raw 16 kHz mono `f32le` PCM straight into memory.
- **Loop-free long-form inference:** Uses `set_no_context(true)` to eliminate repetitive hallucination loops over music/silence, and caps GPU runs to **4 CPU threads** by default to keep laptop thermals down.
- **Adaptive LLM translation:** Chat models (`qwen3.5-*`, `gemma-4-*`) translate and condense in contextual batches (with `:fast` thinking suppression on Qwen). Dedicated MT models (`hy-mt2-*`, `plamo3-*`) translate natively in Stage 1 and swap at most once to a chat model in Stage 2 to shorten only over-budget cues.
- **Fewer invented words:** Silero VAD (`ggml-silero-v6.2.0.bin`, CPU) and the RTTM speech regions mark where people actually talk; Whisper words that fall outside both (music, room tone, end credits) are dropped, Pass 2 only re-listens inside speech, and Pass 2 no longer uses sampled temperature retries.
- **Automatic GPU VRAM coordination:** Uses a shared OS lock (`$HOME/.cache/subs-rs/gpu-vram.lock`) and synchronous local `llama-swap` unloading across `subs-rs`, `scripts/diarize_rttm.sh`, and `llm tui`. See [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md).
- **Per-step timing:** Every run prints a structured `Timing:` breakdown covering container launch, audio decode, Whisper load, transcription speed (`x` real time), gap rescue, cue building, translation, shortening, and total wall-clock time.

---

## FAQ & Common Gotchas

### If I already created `movie.srt`, does `subs-rs` skip Whisper when I just want to translate?
- **Pass the `.srt` file** (`subs-rs movie.srt --to ja`) → **Yes**, skips `ffmpeg` and Whisper completely and writes `movie.ja.srt`.
- **Pass the video file** (`subs-rs movie.mp4 --to ja`) → **No**, re-runs Whisper (overwriting `movie.srt`) before translating to `movie.ja.srt`.

### What's the difference between `--translate` and `--to`?
Whisper's built-in `--translate` only ever translates *any spoken language → English*. To translate to Japanese or any other language, use `--to <lang>` (e.g. `--to ja`), which uses your OpenAI-compatible `llama-swap` server.

### Why run `subs-rs` instead of `./target/release/subs-rs` on Linux?
Run the `~/.local/bin/subs-rs` wrapper so it enters the `cuda-dev` container where CUDA shared libraries live (it also delegates via `flatpak-spawn --host` / `distrobox-host-exec` when invoked from inside a toolbox/container). Wrap paths containing spaces in plain quotes **without** `\ ` escapes:
```sh
subs-rs "/path/with spaces/movie.mp4"
```

### `ffmpeg` reports `no decoder found for: eac3`
Fedora's default `ffmpeg-free` omits the Dolby Digital Plus (`eac3`) decoder. `subs-rs` then downloads a static `ffmpeg` with full codecs by itself; with `--offline`, or to use the system one, enable RPM Fusion Free and install `libavcodec-freeworld`:
- **Fedora Atomic (`rpm-ostree`):** `rpm-ostree install libavcodec-freeworld && systemctl reboot`
- **Fedora / toolbox (`dnf`):**
  ```sh
  sudo dnf install https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm
  sudo dnf install libavcodec-freeworld
  ```

### How do I keep my laptop cool on GPU runs?
- `subs-rs` defaults to **4 CPU threads on GPU** (use `-t 2` for even lower heat).
- Pick `llama-swap` models that fit 100% in 4 GB VRAM: `hy-mt2-1.8b-q4_k_m` (~1.2 GB), `qwen3.5-2b-q4_k_m` (~1.3 GB), `plamo3-2b` (~1.8 GB), `qwen3.5-4b-q4_k_m` (~2.7 GB), `gemma-4-e2b-it-q4_k_m` (~3.1 GB).
- Optionally run `powerprofilesctl set power-saver` during long encodes.

---

## Documentation Map

- [ARCHITECTURE.md](./ARCHITECTURE.md) — Compact technical spec of the pipeline, modules, constants, and container boundary.
- [STATUS.md](./STATUS.md) — Current state, known limitations, verification commands, and next steps.
- [HOWTO.md](./HOWTO.md) — Streaming, token-free RTTM speaker diarization (Nemotron / DiariZen / `sherpa-onnx`, legacy `pyannote.audio`), and 1-pass / 2-pass command recipes.
- [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md) — Automated GPU VRAM locking and `llama-swap` / `llm tui` coordination.
- [design/subs_rs_design_system.md](./design/subs_rs_design_system.md) — Design system and tokens for `subs-rs Studio`.
