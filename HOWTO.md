# Streaming

Given a movie named `xyz.mp4`, a subtitle file named `xyz.srt`, and a port `8086` accessible through a firewall, to stream we do:
```
flatpak run org.videolan.VLC xyz.mp4 --sub-file=xyz.srt --sout '#transcode{vcodec=h264,vb=2000,soverlay,acodec=mp3,ab=128}:standard{access=http,mux=ts,dst=0.0.0.0:8086/}' --loop
```

And on the receiver-side we open VLC and connect through `http` with: `http://192.168.x.y:8086`.

# Speaker Diarization (RTTM) & Shorter Subtitles

`subs-rs` keeps Whisper and LLM translation fast on 4 GB VRAM GPUs by decoupling acoustic speaker diarization through a standard RTTM file. It works across English, French, Japanese, Hindi, Spanish, and Chinese without relying on English-only `tdrz`.

## Token-free Setup (Nemotron 3 Diarization, default)

`scripts/diarize_rttm.sh` uses [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) by default. The repository is public and not gated, so **no Hugging Face account or token is needed**, and its OpenMDW-1.1 license allows commercial use. It runs through Hugging Face Transformers (`>= 5.27.1`) on a current PyTorch, so it works with recent NVIDIA drivers and GPUs (RTX 20xx through RTX 50xx).

On NVIDIA's model card it cuts DER on DIHARD III from 19.09% to 12.73% against the earlier Streaming Sortformer v2.1 (no collar, offline 30.4 s setting); DiariZen Large v2 reports 14.5% and pyannote 3.1 21.7% on the same set. It handles overlapping speech and **tracks at most 8 speakers per file**: for a film with a larger speaking cast, use the DiariZen backend below.

It lives in its own venv (`~/.venvs/nemotron`, Python 3.12). `subs-rs` diarizes in Rust on Linux, macOS and Windows (`subs-rs --diarize`, `subs-rs --diarize-only`, the GUI, or the `scripts/diarize_rttm.sh` wrapper), with no Bash, `flock` or Python needed beforehand. The first time a backend is used it installs it with [`uv`](https://github.com/astral-sh/uv) (from `PATH`, or downloaded from PyPI into `<cache>/subs-rs/bin`), which also fetches a private Python, under a lock so two runs never install it at once, and shows the install output live; `--offline` (or `SUBS_RS_OFFLINE=1`) makes it fail instead. To install ahead of time, or with other options:

```sh
subs-rs --prepare --diarize-only                       # PyTorch build chosen from nvidia-smi (CUDA 12.x -> cu128, 13.x -> latest on Linux)
subs-rs --prepare --diarize-only --cpu                 # CPU-only PyTorch wheels
subs-rs --prepare --diarize-only --torch-index https://download.pytorch.org/whl/cu126   # pick a build yourself
subs-rs --prepare --diarize-only --diarize-backend sherpa-onnx   # the light CPU backend
```

(`./scripts/setup_diarize.sh` still takes its old options and runs the same thing.) The setup pre-downloads the model (~400 MB; `SUBS_RS_NO_PREFETCH=1` skips that). Without `nvidia-smi` it installs CPU wheels; on macOS it installs PyPI's wheels with Apple Silicon MPS support. If `nvidia-smi` fails, hangs (15 s timeout), or prints no readable `CUDA Version: X.Y`, it warns and installs the CUDA 12.8 wheels; if those cannot use the GPU, `--device auto` still diarizes on the CPU.

**4 GB VRAM:** the model has 99M parameters and runs in bf16 on RTX 30xx and newer (fp32 on older GPUs). It walks the whole film in 3.4 s chunks with a bounded speaker cache, so speaker numbers stay consistent across the film and GPU memory barely grows with its length. Audio features are computed in 60 s blocks, which keeps RAM to about 1.6 GB for one hour of audio on CPU. It prints `Nemotron peak VRAM: ... MiB` at the end and falls back to the CPU on an out-of-memory error. Whisper and the diarizer never share the GPU: both take the same GPU lock and run one after the other, and local `llama-swap` models are unloaded first.

**DiariZen (more than 8 speakers):** `--backend diarizen` runs [DiariZen](https://github.com/BUTSpeechFIT/DiariZen) Large v2 (`BUT-FIT/diarizen-wavlm-large-s80-md-v2`), also public and token-free, with no speaker limit (speakers are found by clustering). On its published benchmarks it beats pyannote 3.1 everywhere (DER, no collar: VoxConverse 9.1 vs 11.3, MSDWild 15.8 vs 25.3, DIHARD3 14.5 vs 21.7). It pins PyTorch 2.1.1 (CUDA 12.1), which may not run on the newest GPUs, and its weights are CC BY-NC 4.0 (non-commercial use). It installs on first use like the others (`~/.venvs/diarizen`, Python 3.10) but needs `git`, because DiariZen and its `pyannote-audio` submodule come from its Git repository; it runs with `--batch-size 8`, halves the batch on an out-of-memory error, then falls back to the CPU.

**Lighter CPU option:** `--backend sherpa-onnx` (its own `~/.venvs/sherpa-onnx`, set up on first use) runs the ONNX export of pyannote segmentation-3.0 with WeSpeaker ResNet34 embeddings, downloaded automatically from the sherpa-onnx GitHub releases into `~/.cache/subs-rs/sherpa-onnx`. It is fast but less accurate; pass equal `--min-speakers`/`--max-speakers` to fix the speaker count, or tune `--cluster-threshold` (lower = more speakers).

### Legacy: `pyannote.audio` 3.1 (needs `HF_TOKEN`)

`--backend pyannote` still works with `pip install -U pyannote.audio` in `~/.venvs/diarize`, but `pyannote/speaker-diarization-3.1` is gated: accept the terms of https://huggingface.co/pyannote/speaker-diarization-3.1 and https://huggingface.co/pyannote/segmentation-3.0, then `export HF_TOKEN=hf_xxx` (a fine-grained token needs "Read access to contents of all public gated repos you can access").

## Checking CUDA / GPU Usage

When `pyannote.audio` prints:

> `ReproducibilityWarning: TensorFloat-32 (TF32) has been disabled as it might lead to reproducibility issues and lower accuracy.`

CUDA **is** active (that warning only fires on Ampere+ NVIDIA GPUs such as the RTX 3050 Ti).

- **Live GPU utilization, VRAM, and `python3` process** (run in another terminal):
  ```sh
  nvidia-smi
  watch -n 1 nvidia-smi          # refresh every second
  nvidia-smi dmon -s pumt        # compact power/util/mem/temp stream
  ```
- **Verify PyTorch CUDA visibility inside the venv:**
  ```sh
  python3 -c 'import torch; print("cuda:", torch.cuda.is_available(), "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")'
  ```
- **Force a device:** pass `--diarize-device cuda` to `subs-rs` (or `--device cuda` to `scripts/diarize_rttm.sh`; fails instead of falling back to CPU), or `cpu`.
- **Automatic VRAM handoff with `llama-swap` / `llm tui`:** Both `scripts/diarize_rttm.sh` (when using GPU) and `subs-rs` (on GPU) acquire a shared OS lock (`${SUBS_RS_GPU_LOCK:-$HOME/.cache/subs-rs/gpu-vram.lock}`) and automatically unload active local `llama-swap` models (`POST /api/models/unload`) before allocating CUDA memory. Use `--no-unload-llm` to opt out, `--pause-llm` in `subs-rs` to also pause `llama-swap` during Whisper, or `--unload-llm-after` to free VRAM immediately after `--to` finishes. See [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md) for `llama-swap` `ttl` and `llm tui` integration snippets.

## 1. Extract Matching 16 kHz Mono Audio

Match `--audio-stream <idx>` if the container has multiple audio tracks so RTTM timestamps line up with Whisper:

```sh
ffmpeg -nostdin -loglevel error -y -i "movie.mkv" -map 0:a:0 -vn -ac 1 -ar 16000 -c:a pcm_s16le movie.16k.wav
```

## 2. Generate `movie.rttm`

```sh
# Nemotron 3 Diarization (default backend, GPU or CPU, no token)
./scripts/diarize_rttm.sh "movie.mp4" --audio-stream 0 --duration 10m -o movie_10m.rttm

# DiariZen (no token, no speaker limit; speaker-count hints apply)
./scripts/diarize_rttm.sh "movie.mp4" --backend diarizen --min-speakers 2 --max-speakers 12

# sherpa-onnx (CPU only, lightweight)
./scripts/diarize_rttm.sh "movie.mp4" --backend sherpa-onnx

# Legacy pyannote 3.1
HF_TOKEN=hf_xxx ./scripts/diarize_rttm.sh "movie.mp4" --backend pyannote
```

With DiariZen, pyannote, or sherpa-onnx, optional `--min-speakers` / `--max-speakers` hints reduce cluster fragmentation caused by singing, music, or background noise in films (Nemotron finds up to 8 speakers itself).

## 3. Run `subs-rs` with Shorter Subtitles & Speaker Separation

```sh
# 1-pass (French movie -> French source + Japanese target, shorter cues, dashed rapid turns)
subs-rs "test/The Miser (1980) [1080p] [BluRay] [YTS.MX]/The.Miser.1980.1080p.BluRay.x264.AAC-[YTS.MX].mp4" \
  --lang fr --to ja \
  --diarize-rttm movie.rttm \
  --llm-model hy-mt2-1.8b-q4_k_m \
  --shorten-model gemma-4-e2b-it-q4_k_m \
  --source-max-chars 36 --max-chars 18 --max-secs 4.5 --cps 6.0

# 2-pass (generate & inspect source .srt first, then translate/shorten separately)
subs-rs "test/The Miser (1980) [1080p] [BluRay] [YTS.MX]/The.Miser.1980.1080p.BluRay.x264.AAC-[YTS.MX].mp4" \
  --lang fr --diarize-rttm movie.rttm --source-max-chars 36 --max-secs 4.5
subs-rs "test/The Miser (1980) [1080p] [BluRay] [YTS.MX]/The.Miser.1980.1080p.BluRay.x264.AAC-[YTS.MX].srt" \
  --to ja --llm-model hy-mt2-1.8b-q4_k_m --shorten-model gemma-4-e2b-it-q4_k_m \
  --max-chars 18 --cps 6.0
```

With an RTTM file, a quick exchange between two speakers is shown as one dialogue cue, one speaker per line:

```text
- Where are you going?
- Home.
```

`subs-rs` does this when both lines are complete utterances (ending in `.`, `?`, `!`, `…`, `。`, ...), each fits on one line (`--source-max-chars`), they are at most 1.2 s apart, and the combined cue stays short enough to read. The SRT (and the GUI's VTT/ASS export) always writes the two speakers on separate lines, even with `--max-lines 1`, and translation (`--to`) keeps them separate too. Pass `--no-speaker-dashes` to keep every speaker in their own cue, or use `--speaker-labels` (`[S1] `, `[S2] `, ...) for interviews or debugging.

## Fewer Invented Words (Silero VAD)

Whisper sometimes writes words nobody said over music, room tone, or silence. `subs-rs` runs Silero VAD on the CPU before Whisper (`ggml-silero-v6.2.0.bin` in the Whisper model folder, downloaded on first use; `--vad-model` to point elsewhere) and drops words that fall outside both the VAD speech and the RTTM speech (with 0.3 s of slack for Whisper's timestamp drift). The run log reports `Dropped N word(s) Whisper placed outside detected speech`. Lower `--vad-threshold` (default `0.35`) if quiet lines go missing, or pass `--no-vad` to turn the filter off. Add `--max-lines 1` for strict single-line subtitles (which also flushes every speaker turn to its own cue).
