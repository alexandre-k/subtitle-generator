# Streaming

Given a movie named `xyz.mp4`, a subtitle file named `xyz.srt`, and a port `8086` accessible through a firewall, to stream we do:
```
flatpak run org.videolan.VLC xyz.mp4 --sub-file=xyz.srt --sout '#transcode{vcodec=h264,vb=2000,soverlay,acodec=mp3,ab=128}:standard{access=http,mux=ts,dst=0.0.0.0:8086/}' --loop
```

And on the receiver-side we open VLC and connect through `http` with: `http://192.168.x.y:8086`.

# Speaker Diarization (RTTM) & Shorter Subtitles

`subs-rs` keeps Whisper and LLM translation fast on 4 GB VRAM GPUs by decoupling acoustic speaker diarization through a standard RTTM file. It works across English, French, Japanese, Hindi, Spanish, and Chinese without relying on English-only `tdrz`.

## Python Venv Setup (`pyannote.audio`)

Create an isolated venv and install `pyannote.audio` (`4.x` supports Python 3.14 and `torch` / `torchaudio >= 2.9` natively, including PyTorch 2.6+ `weights_only` checkpoint loading; `scripts/diarize_rttm.sh` also shims `torchaudio` and loads WAV via stdlib `wave` so both 3.x and 4.x work):

```sh
python3 -m venv ~/.venvs/diarize
source ~/.venvs/diarize/bin/activate
pip install -U pyannote.audio
```

*(For CPU-only wheels to save disk space, install CPU PyTorch first: `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu && pip install -U pyannote.audio`.)*

## Hugging Face Gated Access & Fixing `403 Forbidden`

`pyannote/speaker-diarization-3.1` is gated. Using the Hugging Face account that owns your `HF_TOKEN`:

1. **Accept the model terms** (click **Agree and access repository** on both — approval is instant):
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
2. **Check token permissions** at https://huggingface.co/settings/tokens:
   - If using a **Fine-grained** token (the default), enable **"Read access to contents of all public gated repos you can access"** under *Repositories* — otherwise Hugging Face returns `403 Forbidden` even after accepting the terms.
   - Or use a classic **Read** token.
3. **Export the token and test access** before diarizing a full movie:
   ```sh
   export HF_TOKEN=hf_xxx
   python3 -c 'import os; from huggingface_hub import hf_hub_download; print(hf_hub_download("pyannote/speaker-diarization-3.1", "config.yaml", token=os.environ["HF_TOKEN"]))'
   ```
   A successful check prints a local cached path to `config.yaml`.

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
- **Force a device** with `scripts/diarize_rttm.sh`: pass `--device cuda` (fails instead of falling back to CPU) or `--device cpu`.
- **Automatic VRAM handoff with `llama-swap` / `llm tui`:** Both `scripts/diarize_rttm.sh` (when using GPU) and `subs-rs` (on GPU) acquire a shared OS lock (`${SUBS_RS_GPU_LOCK:-$HOME/.cache/subs-rs/gpu-vram.lock}`) and automatically unload active local `llama-swap` models (`POST /api/models/unload`) before allocating CUDA memory. Use `--no-unload-llm` to opt out, `--pause-llm` in `subs-rs` to also pause `llama-swap` during Whisper, or `--unload-llm-after` to free VRAM immediately after `--to` finishes. See [docs/gpu_vram_coordination.md](./docs/gpu_vram_coordination.md) for `llama-swap` `ttl` and `llm tui` integration snippets.

## 1. Extract Matching 16 kHz Mono Audio

Match `--audio-stream <idx>` if the container has multiple audio tracks so RTTM timestamps line up with Whisper:

```sh
ffmpeg -nostdin -loglevel error -y -i "movie.mkv" -map 0:a:0 -vn -ac 1 -ar 16000 -c:a pcm_s16le movie.16k.wav
```

## 2. Generate `movie.rttm`

Use `scripts/diarize_rttm.sh` with either backend:

- **`pyannote.audio` (GPU/CPU, requires `HF_TOKEN` for `pyannote/speaker-diarization-3.1`):**
  ```sh
  HF_TOKEN=hf_xxx ./scripts/diarize_rttm.sh "movie.mp4" --audio-stream 0 --duration 10m --min-speakers 2 --max-speakers 10 -o movie_10m.rttm
  HF_TOKEN=hf_xxx ./scripts/diarize_rttm.sh "movie.mp4" --audio-stream 0 --min-speakers 2 --max-speakers 10
  ```
- **`sherpa-onnx` (CPU-only, lightweight, zero Python):**
  ```sh
  # Note: sherpa-onnx CLI flags vary by release; verify placeholder flags with:
  #   sherpa-onnx-offline-speaker-diarization --help
  ./scripts/diarize_rttm.sh "movie.mp4" --backend sherpa-onnx --model-dir /path/to/sherpa-diar-models --max-speakers 10
  ```

Optional `--min-speakers` / `--max-speakers` hints reduce cluster fragmentation caused by singing, music, or background noise in films.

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

Use `--speaker-labels` (`[S1] `, `[S2] `, ...) for interviews or debugging. For feature films, default `- ` dashes + separate cues are recommended because voice clusters can drift during whispering, shouting, or phone calls. Add `--max-lines 1` for strict single-line subtitles (which also flushes every speaker turn to its own cue).
