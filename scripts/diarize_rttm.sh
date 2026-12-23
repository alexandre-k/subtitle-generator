#!/usr/bin/env bash
# diarize_rttm.sh: Extract a 16 kHz mono WAV matching subs-rs --audio-stream and
# generate a standard RTTM speaker diarization file using DiariZen (default, no Hugging Face token),
# sherpa-onnx (CPU, no token), or pyannote.audio 3.1 (gated, needs HF_TOKEN).
#
# Usage:
#   ./scripts/setup_diarize.sh            # one-time DiariZen install (no token)
#   ./scripts/diarize_rttm.sh movie.mp4
#   ./scripts/diarize_rttm.sh movie.mkv --audio-stream 1 --min-speakers 2 --max-speakers 8
#   ./scripts/diarize_rttm.sh movie.mp4 --duration 10m
#   ./scripts/diarize_rttm.sh movie.mp4 --start 25:00 --duration 10m
#   ./scripts/diarize_rttm.sh movie.mp4 --backend sherpa-onnx
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: diarize_rttm.sh <MEDIA> [OPTIONS]

Extract a 16 kHz mono PCM WAV with ffmpeg (matching subs-rs timestamps) and
generate a standard RTTM diarization file for `subs-rs --diarize-rttm <file.rttm>`.

Options:
  -o, --out <PATH>          Output RTTM path (default: <media_stem>.rttm next to input)
  --audio-stream <IDX>      Audio track index (ffmpeg -map 0:a:<IDX>) to match subs-rs
  --start, --from <TIME>    Start timestamp (e.g. 10:00, 01:15:30, 10m, 600); RTTM times stay media-synced
  --duration <TIME>         Duration to diarize from --start (e.g. 10m, 10:00, 600; conflicts with --end)
  --end <TIME>              End timestamp (e.g. 20:00, 01:25:30, 20m; conflicts with --duration)
  --backend <NAME>          diarizen (default), sherpa-onnx, or pyannote
  --min-speakers <N>        Optional minimum speaker hint (reduces music/SFX drift)
  --max-speakers <N>        Optional maximum speaker hint (reduces fragmentation)
                            (sherpa-onnx: equal min/max fixes the speaker count)
  --device <MODE>           auto (default), cuda, mps, or cpu (diarizen/pyannote)
  --model <REPO>            DiariZen model (default: BUT-FIT/diarizen-wavlm-large-s80-md-v2)
  --batch-size <N>          DiariZen batch size (default: 8; keeps peak VRAM low on 4 GB GPUs)
  --cluster-threshold <F>   sherpa-onnx clustering threshold (default: 0.5; lower = more speakers)
  --llm-url <URL>           Local llama-swap URL to unload before GPU diarization (default: $LLM_URL or http://127.0.0.1:${LLM_PORT:-9931})
  --no-unload-llm           Skip unloading local llama-swap before GPU diarization
  --model-dir <DIR>         sherpa-onnx model directory (default: ~/.cache/subs-rs/sherpa-onnx,
                            downloaded automatically from the sherpa-onnx GitHub releases)
  --keep-wav                Keep the extracted temporary 16 kHz mono WAV
  -h, --help                Show this help and exit

Backends:
  diarizen     DiariZen WavLM-Large-s80-v2 (BUT-FIT). Most accurate open model; public weights,
               no Hugging Face token. GPU (well under 4 GB VRAM at batch 8; prints its peak) or CPU.
               Install once with ./scripts/setup_diarize.sh (venv: ~/.venvs/diarizen).
               Model weights are CC BY-NC 4.0 (non-commercial use).
  sherpa-onnx  CPU-only and lightweight (pip install sherpa-onnx). Uses the ONNX export of
               pyannote segmentation-3.0 + WeSpeaker ResNet34 embeddings from GitHub, no token.
  pyannote     Legacy: needs `pyannote.audio` and HF_TOKEN for the gated model
               `pyannote/speaker-diarization-3.1`.
EOF
}

parse_time_secs() {
  awk -v raw="$1" '
    function fail(msg) {
      print "diarize_rttm.sh: invalid time \"" raw "\": " msg > "/dev/stderr"
      exit 1
    }
    BEGIN {
      s = raw
      gsub(/^[[:space:]]+|[[:space:]]+$/, "", s)
      if (s == "") fail("empty value")
      if (substr(s, 1, 1) == "-") fail("cannot be negative")

      if (index(s, ":") > 0) {
        norm = s
        gsub(/,/, ".", norm)
        n = split(norm, parts, ":")
        if (n == 2) {
          if (parts[1] !~ /^[0-9]+$/) fail("invalid minutes")
          if (parts[2] !~ /^[0-9]+(\.[0-9]+)?$/) fail("invalid seconds")
          sec = parts[2] + 0
          if (sec >= 60) fail("seconds must be in [0, 60)")
          printf "%.3f\n", (parts[1] + 0) * 60 + sec
          exit 0
        } else if (n == 3) {
          if (parts[1] !~ /^[0-9]+$/) fail("invalid hours")
          if (parts[2] !~ /^[0-9]+$/) fail("invalid minutes")
          if (parts[3] !~ /^[0-9]+(\.[0-9]+)?$/) fail("invalid seconds")
          m = parts[2] + 0
          sec = parts[3] + 0
          if (m >= 60) fail("minutes must be in [0, 60)")
          if (sec >= 60) fail("seconds must be in [0, 60)")
          printf "%.3f\n", (parts[1] + 0) * 3600 + m * 60 + sec
          exit 0
        } else {
          fail("expected MM:SS, HH:MM:SS, seconds, or units like 10m")
        }
      }

      if (s ~ /^[0-9]+(\.[0-9]+)?$/) {
        printf "%.3f\n", s + 0
        exit 0
      }

      rest = s
      total = 0
      any = 0
      while (rest != "") {
        sub(/^[[:space:]]+/, "", rest)
        if (rest == "") break
        if (!match(rest, /^[0-9]+(\.[0-9]+)?/)) fail("expected number with unit (h, m, s, ms)")
        num = substr(rest, RSTART, RLENGTH) + 0
        rest = substr(rest, RLENGTH + 1)
        sub(/^[[:space:]]+/, "", rest)
        if (!match(rest, /^[A-Za-z]+/)) fail("missing unit (expected h, m, s, or ms)")
        unit = tolower(substr(rest, RSTART, RLENGTH))
        rest = substr(rest, RLENGTH + 1)
        if (unit ~ /^(h|hr|hrs|hour|hours)$/) {
          bucket = "h"; mult = 3600
        } else if (unit ~ /^(m|min|mins|minute|minutes)$/) {
          bucket = "m"; mult = 60
        } else if (unit ~ /^(s|sec|secs|second|seconds)$/) {
          bucket = "s"; mult = 1
        } else if (unit ~ /^(ms|msec|msecs)$/) {
          bucket = "ms"; mult = 0.001
        } else {
          fail("unknown unit " unit)
        }
        if (seen[bucket]) fail("duplicate unit " unit)
        seen[bucket] = 1
        total += num * mult
        any = 1
      }
      if (!any) fail("empty value")
      printf "%.3f\n", total
    }
  '
}

MEDIA=""
OUT=""
AUDIO_STREAM=""
START_RAW=""
DURATION_RAW=""
END_RAW=""
BACKEND="diarizen"
MIN_SPEAKERS=""
MAX_SPEAKERS=""
DEVICE="auto"
LLM_URL_OPT="${LLM_URL:-http://127.0.0.1:${LLM_PORT:-9931}}"
NO_UNLOAD_LLM=0
MODEL_DIR=""
KEEP_WAV=0
DIARIZEN_MODEL="${DIARIZEN_MODEL:-BUT-FIT/diarizen-wavlm-large-s80-md-v2}"
BATCH_SIZE=8
CLUSTER_THRESHOLD="0.5"

unload_local_llama_swap() {
  local raw_url="$1"
  local root="${raw_url%/}"
  root="${root%/chat/completions}"
  root="${root%/v1}"
  # Only touch local servers that share this machine's GPU.
  if [[ ! "$root" =~ ^https?://(127\.0\.0\.1|localhost|\[::1\]|0\.0\.0\.0)(:[0-9]+)?(/.*)?$ ]]; then
    return 0
  fi
  command -v curl >/dev/null 2>&1 || return 0

  local running
  running="$(curl -fsS --connect-timeout 1 --max-time 5 "${root}/running" 2>/dev/null || true)"
  if [[ -z "$running" || "$running" == *'"running":[]'* || "$running" == *'"running": []'* ]]; then
    return 0
  fi

  echo "==> Unloading local llama-swap model(s) before GPU diarization ..."
  if ! curl -fsS --connect-timeout 1 --max-time 10 -X POST "${root}/api/models/unload" >/dev/null 2>&1; then
    curl -fsS --connect-timeout 1 --max-time 10 "${root}/unload" >/dev/null 2>&1 || true
  fi

  local tries=0
  while (( tries < 60 )); do
    running="$(curl -fsS --connect-timeout 1 --max-time 5 "${root}/running" 2>/dev/null || true)"
    if [[ -z "$running" || "$running" == *'"running":[]'* || "$running" == *'"running": []'* ]]; then
      sleep 0.2
      return 0
    fi
    sleep 0.15
    tries=$((tries + 1))
  done
  echo "diarize_rttm.sh: warning: timed out waiting for llama-swap to release GPU VRAM" >&2
}

# Take the GPU lock shared with subs-rs (Whisper) and `llm tui`, and unload local llama-swap, so the
# diarizer never shares the 4 GB of VRAM with another model. The lock is held until this script exits.
acquire_gpu() {
  local lock="${SUBS_RS_GPU_LOCK:-${HOME:-/tmp}/.cache/subs-rs/gpu-vram.lock}"
  mkdir -p "$(dirname "$lock")" 2>/dev/null || true
  if command -v flock >/dev/null 2>&1; then
    exec 9>"$lock"
    if ! flock -n 9; then
      echo "==> Waiting for another GPU job to release $lock ..."
      flock 9
    fi
  fi
  if (( ! NO_UNLOAD_LLM )); then
    unload_local_llama_swap "$LLM_URL_OPT"
  fi
}

while (( $# > 0 )); do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    -o|--out)
      OUT="${2:?missing value for $1}"
      shift 2
      ;;
    --audio-stream)
      AUDIO_STREAM="${2:?missing value for $1}"
      shift 2
      ;;
    --start|--from)
      START_RAW="${2:?missing value for $1}"
      shift 2
      ;;
    --duration)
      DURATION_RAW="${2:?missing value for $1}"
      shift 2
      ;;
    --end)
      END_RAW="${2:?missing value for $1}"
      shift 2
      ;;
    --backend)
      BACKEND="${2:?missing value for $1}"
      shift 2
      ;;
    --min-speakers)
      MIN_SPEAKERS="${2:?missing value for $1}"
      shift 2
      ;;
    --max-speakers)
      MAX_SPEAKERS="${2:?missing value for $1}"
      shift 2
      ;;
    --device)
      DEVICE="${2:?missing value for $1}"
      shift 2
      ;;
    --llm-url)
      LLM_URL_OPT="${2:?missing value for $1}"
      shift 2
      ;;
    --no-unload-llm)
      NO_UNLOAD_LLM=1
      shift
      ;;
    --model-dir)
      MODEL_DIR="${2:?missing value for $1}"
      shift 2
      ;;
    --model)
      DIARIZEN_MODEL="${2:?missing value for $1}"
      shift 2
      ;;
    --batch-size)
      BATCH_SIZE="${2:?missing value for $1}"
      shift 2
      ;;
    --cluster-threshold)
      CLUSTER_THRESHOLD="${2:?missing value for $1}"
      shift 2
      ;;
    --keep-wav)
      KEEP_WAV=1
      shift
      ;;
    -*)
      echo "diarize_rttm.sh: unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -z "$MEDIA" ]]; then
        MEDIA="$1"
        shift
      else
        echo "diarize_rttm.sh: unexpected extra argument: $1" >&2
        exit 1
      fi
      ;;
  esac
done

if [[ -z "$MEDIA" ]]; then
  usage >&2
  exit 1
fi
if [[ ! -f "$MEDIA" ]]; then
  echo "diarize_rttm.sh: media file not found: $MEDIA" >&2
  exit 1
fi

if [[ -n "$DURATION_RAW" && -n "$END_RAW" ]]; then
  echo "diarize_rttm.sh: --duration and --end cannot be used together" >&2
  exit 1
fi

START_SECS="0.000"
if [[ -n "$START_RAW" ]]; then
  START_SECS="$(parse_time_secs "$START_RAW")"
fi

DURATION_SECS=""
if [[ -n "$DURATION_RAW" ]]; then
  DURATION_SECS="$(parse_time_secs "$DURATION_RAW")"
  if ! awk -v d="$DURATION_SECS" 'BEGIN { exit !(d > 0) }'; then
    echo "diarize_rttm.sh: --duration must be greater than 0" >&2
    exit 1
  fi
elif [[ -n "$END_RAW" ]]; then
  END_SECS="$(parse_time_secs "$END_RAW")"
  if ! awk -v s="$START_SECS" -v e="$END_SECS" 'BEGIN { exit !(e > s) }'; then
    echo "diarize_rttm.sh: --end ($END_RAW) must be greater than --start (${START_RAW:-0})" >&2
    exit 1
  fi
  DURATION_SECS="$(awk -v s="$START_SECS" -v e="$END_SECS" 'BEGIN { printf "%.3f\n", e - s }')"
fi

HAS_START=0
if awk -v s="$START_SECS" 'BEGIN { exit !(s > 0) }'; then
  HAS_START=1
fi

STEM="${MEDIA%.*}"
if [[ -z "$OUT" ]]; then
  OUT="${STEM}.rttm"
fi

if (( KEEP_WAV )); then
  WAV="${STEM}.16k.wav"
else
  TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/diarize.XXXXXX")"
  WAV="${TMP_DIR}/audio.wav"
  trap 'rm -rf "$TMP_DIR"' EXIT INT TERM
fi

echo "==> Extracting 16 kHz mono WAV with ffmpeg ..."
FFMPEG_ARGS=(-nostdin -loglevel error -y)
if (( HAS_START )); then
  FFMPEG_ARGS+=(-ss "$START_SECS")
fi
FFMPEG_ARGS+=(-i "$MEDIA")
if [[ -n "$AUDIO_STREAM" ]]; then
  FFMPEG_ARGS+=(-map "0:a:${AUDIO_STREAM}")
fi
if [[ -n "$DURATION_SECS" ]]; then
  FFMPEG_ARGS+=(-t "$DURATION_SECS")
fi
FFMPEG_ARGS+=(-vn -ac 1 -ar 16000 -c:a pcm_s16le "$WAV")
ffmpeg "${FFMPEG_ARGS[@]}"

case "$BACKEND" in
  diarizen)
    DIARIZEN_PY="${DIARIZEN_PYTHON:-${DIARIZEN_VENV:-$HOME/.venvs/diarizen}/bin/python}"
    if [[ ! -x "$DIARIZEN_PY" ]]; then
      echo "diarize_rttm.sh: DiariZen is not installed ($DIARIZEN_PY not found)." >&2
      echo "  Run once: ./scripts/setup_diarize.sh   (no Hugging Face token needed)" >&2
      exit 1
    fi
    case "${DEVICE,,}" in
      auto|cuda|cpu) ;;
      mps)
        echo "==> DiariZen has no Apple MPS support; running on CPU"
        DEVICE="cpu"
        ;;
      *)
        echo "diarize_rttm.sh: unsupported --device '$DEVICE' (expected: auto, cuda, mps, or cpu)" >&2
        exit 1
        ;;
    esac
    DIAR_ENV=()
    if [[ "${DEVICE,,}" == "cpu" ]]; then
      # DiariZenPipeline always picks cuda:0 when it is visible, so hide the GPU for --device cpu.
      DIAR_ENV+=(CUDA_VISIBLE_DEVICES="")
    else
      acquire_gpu
    fi
    echo "==> Running DiariZen diarization ($DIARIZEN_MODEL) -> $OUT ..."
    env "${DIAR_ENV[@]}" \
    DIAR_WAV="$WAV" \
    DIAR_OUT="$OUT" \
    DIAR_URI="$(basename "$STEM")" \
    DIAR_MIN_SPK="$MIN_SPEAKERS" \
    DIAR_MAX_SPK="$MAX_SPEAKERS" \
    DIAR_DEVICE="$DEVICE" \
    DIAR_MODEL="$DIARIZEN_MODEL" \
    DIAR_BATCH="$BATCH_SIZE" \
    "$DIARIZEN_PY" - <<'PY'
import os
import sys

import torch
from diarizen.pipelines.inference import DiariZenPipeline

wav_path = os.environ["DIAR_WAV"]
out_path = os.environ["DIAR_OUT"]
uri = "_".join(os.environ.get("DIAR_URI", "audio").split()) or "audio"
min_spk = os.environ.get("DIAR_MIN_SPK", "").strip()
max_spk = os.environ.get("DIAR_MAX_SPK", "").strip()
device_pref = os.environ.get("DIAR_DEVICE", "auto").strip().lower()
batch = max(1, int(os.environ.get("DIAR_BATCH", "8")))

has_cuda = torch.cuda.is_available()
if device_pref == "cuda" and not has_cuda:
    raise SystemExit("diarize_rttm.sh: --device cuda requested, but CUDA is not available")
if has_cuda:
    print(f"==> DiariZen device: cuda ({torch.cuda.get_device_name(0)})", flush=True)
else:
    print("==> DiariZen device: cpu", flush=True)

# Public repos: no Hugging Face token or gated-model approval is needed.
pipeline = DiariZenPipeline.from_pretrained(os.environ["DIAR_MODEL"])
if min_spk:
    pipeline.min_speakers = int(min_spk)
if max_spk:
    pipeline.max_speakers = int(max_spk)


def run(bs):
    pipeline.segmentation_batch_size = bs
    pipeline.embedding_batch_size = bs
    return pipeline(wav_path, sess_name=uri)


# Small batches keep peak VRAM well under 4 GiB (WavLM-Large pruned to 63M parameters).
# On a CUDA out-of-memory error, halve the batch, then fall back to the CPU.
result = None
while result is None:
    try:
        result = run(batch)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if batch > 1:
            batch //= 2
            print(f"==> CUDA out of memory; retrying with batch size {batch}", flush=True)
        else:
            print("==> CUDA out of memory at batch size 1; retrying on CPU", flush=True)
            pipeline.to(torch.device("cpu"))
            has_cuda = False
            batch = 8

if has_cuda:
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"==> DiariZen peak VRAM: {peak:.0f} MiB (batch size {batch})", flush=True)

result.uri = uri
with open(out_path, "w", encoding="utf-8") as f:
    result.write_rttm(f)
speakers = len(result.labels())
print(f"==> DiariZen found {speakers} speaker(s)", flush=True)
sys.exit(0)
PY
    ;;

  pyannote)
    if ! command -v python3 >/dev/null 2>&1; then
      echo "diarize_rttm.sh: python3 not found" >&2
      exit 1
    fi
    if [[ -z "${HF_TOKEN:-}" ]]; then
      echo "diarize_rttm.sh: HF_TOKEN must be set for pyannote/speaker-diarization-3.1" >&2
      echo "  (the default diarizen backend needs no token: ./scripts/setup_diarize.sh)" >&2
      exit 1
    fi
    if [[ "${DEVICE,,}" != "cpu" ]]; then
      acquire_gpu
    fi
    echo "==> Running pyannote.audio diarization -> $OUT ..."
    DIAR_WAV="$WAV" \
    DIAR_OUT="$OUT" \
    DIAR_URI="$(basename "$STEM")" \
    DIAR_MIN_SPK="$MIN_SPEAKERS" \
    DIAR_MAX_SPK="$MAX_SPEAKERS" \
    DIAR_DEVICE="$DEVICE" \
    python3 - <<'PY'
import os
import wave
import torch
import torchaudio

# Compatibility shim for pyannote.audio 3.x on torchaudio >= 2.9 (which removed list_audio_backends
# and AudioMetaData). Safe no-op on older torchaudio and unused by pyannote.audio 4.x.
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]
if not hasattr(torchaudio, "AudioMetaData"):
    class _AudioMetaData:
        def __init__(self, sample_rate=0, num_frames=0, num_channels=0, bits_per_sample=0, encoding=""):
            self.sample_rate = sample_rate
            self.num_frames = num_frames
            self.num_channels = num_channels
            self.bits_per_sample = bits_per_sample
            self.encoding = encoding
    torchaudio.AudioMetaData = _AudioMetaData

from pyannote.audio import Pipeline

wav_path = os.environ["DIAR_WAV"]
out_path = os.environ["DIAR_OUT"]
uri = "_".join(os.environ.get("DIAR_URI", "audio").split()) or "audio"
min_spk = os.environ.get("DIAR_MIN_SPK", "").strip()
max_spk = os.environ.get("DIAR_MAX_SPK", "").strip()
device_pref = os.environ.get("DIAR_DEVICE", "auto").strip().lower()
token = os.environ["HF_TOKEN"]

try:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
except TypeError:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)

has_cuda = torch.cuda.is_available()
has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

if device_pref == "auto":
    if has_cuda:
        dev = torch.device("cuda")
        print(f"==> pyannote device: cuda ({torch.cuda.get_device_name(0)})", flush=True)
    elif has_mps:
        dev = torch.device("mps")
        print("==> pyannote device: mps (Apple Silicon Metal)", flush=True)
    else:
        dev = torch.device("cpu")
        print("==> pyannote device: cpu", flush=True)
elif device_pref == "cuda":
    if not has_cuda:
        raise SystemExit("diarize_rttm.sh: --device cuda requested, but CUDA is not available")
    dev = torch.device("cuda")
    print(f"==> pyannote device: cuda ({torch.cuda.get_device_name(0)})", flush=True)
elif device_pref == "mps":
    if not has_mps:
        raise SystemExit("diarize_rttm.sh: --device mps requested, but MPS is not available")
    dev = torch.device("mps")
    print("==> pyannote device: mps (Apple Silicon Metal)", flush=True)
elif device_pref == "cpu":
    dev = torch.device("cpu")
    print("==> pyannote device: cpu", flush=True)
else:
    raise SystemExit(
        f"diarize_rttm.sh: unsupported --device '{device_pref}' (expected: auto, cuda, mps, or cpu)"
    )

pipeline.to(dev)

# Load the ffmpeg-extracted 16 kHz mono pcm_s16le WAV directly to avoid torchaudio/torchcodec issues.
with wave.open(wav_path, "rb") as wf:
    sr = wf.getframerate()
    raw = wf.readframes(wf.getnframes())
waveform = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.float32).unsqueeze(0) / 32768.0

kwargs = {}
if min_spk:
    kwargs["min_speakers"] = int(min_spk)
if max_spk:
    kwargs["max_speakers"] = int(max_spk)

diarization = pipeline({"waveform": waveform, "sample_rate": sr, "uri": uri}, **kwargs)
annotation = getattr(diarization, "speaker_diarization", diarization)
with open(out_path, "w", encoding="utf-8") as f:
    annotation.write_rttm(f)
PY
    ;;

  sherpa-onnx)
    SHERPA_PY="${SHERPA_PYTHON:-}"
    if [[ -z "$SHERPA_PY" ]]; then
      for cand in "${DIARIZEN_VENV:-$HOME/.venvs/diarizen}/bin/python" python3; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sherpa_onnx' 2>/dev/null; then
          SHERPA_PY="$cand"
          break
        fi
      done
    fi
    if [[ -z "$SHERPA_PY" ]]; then
      echo "diarize_rttm.sh: Python package sherpa-onnx not found (pip install sherpa-onnx)" >&2
      exit 1
    fi
    if [[ -z "$MODEL_DIR" ]]; then
      MODEL_DIR="${HOME:-/tmp}/.cache/subs-rs/sherpa-onnx"
    fi
    # Token-free models published on the sherpa-onnx GitHub releases page.
    SEG_MODEL="${MODEL_DIR}/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
    EMB_MODEL="${MODEL_DIR}/wespeaker_en_voxceleb_resnet34_LM.onnx"
    SHERPA_REL="https://github.com/k2-fsa/sherpa-onnx/releases/download"
    mkdir -p "$MODEL_DIR"
    if [[ ! -f "$SEG_MODEL" ]]; then
      echo "==> Downloading sherpa-onnx segmentation model into $MODEL_DIR ..."
      curl -fsSL "$SHERPA_REL/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" \
        | tar -xj -C "$MODEL_DIR"
    fi
    if [[ ! -f "$EMB_MODEL" ]]; then
      echo "==> Downloading sherpa-onnx speaker-embedding model into $MODEL_DIR ..."
      curl -fsSL -o "${EMB_MODEL}.part" \
        "$SHERPA_REL/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"
      mv "${EMB_MODEL}.part" "$EMB_MODEL"
    fi
    echo "==> Running sherpa-onnx diarization (CPU) -> $OUT ..."
    DIAR_WAV="$WAV" \
    DIAR_OUT="$OUT" \
    DIAR_URI="$(basename "$STEM")" \
    DIAR_MIN_SPK="$MIN_SPEAKERS" \
    DIAR_MAX_SPK="$MAX_SPEAKERS" \
    DIAR_SEG="$SEG_MODEL" \
    DIAR_EMB="$EMB_MODEL" \
    DIAR_THRESHOLD="$CLUSTER_THRESHOLD" \
    DIAR_THREADS="${SHERPA_THREADS:-$(nproc 2>/dev/null || echo 4)}" \
    "$SHERPA_PY" - <<'PY'
import os
import wave

import numpy as np
import sherpa_onnx

uri = "_".join(os.environ.get("DIAR_URI", "audio").split()) or "audio"
min_spk = os.environ.get("DIAR_MIN_SPK", "").strip()
max_spk = os.environ.get("DIAR_MAX_SPK", "").strip()
# Fast clustering takes either an exact speaker count or a distance threshold.
num_clusters = int(max_spk) if max_spk and min_spk == max_spk else -1
threads = max(1, int(os.environ.get("DIAR_THREADS", "4")))

config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
    segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
            model=os.environ["DIAR_SEG"]
        ),
        num_threads=threads,
    ),
    embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=os.environ["DIAR_EMB"], num_threads=threads
    ),
    clustering=sherpa_onnx.FastClusteringConfig(
        num_clusters=num_clusters, threshold=float(os.environ.get("DIAR_THRESHOLD", "0.5"))
    ),
    min_duration_on=0.3,
    min_duration_off=0.5,
)
if not config.validate():
    raise SystemExit("diarize_rttm.sh: invalid sherpa-onnx config (check the model files)")
sd = sherpa_onnx.OfflineSpeakerDiarization(config)

with wave.open(os.environ["DIAR_WAV"], "rb") as wf:
    if wf.getframerate() != sd.sample_rate:
        raise SystemExit(f"diarize_rttm.sh: expected {sd.sample_rate} Hz audio")
    raw = wf.readframes(wf.getnframes())
samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

result = sd.process(samples).sort_by_start_time()
speakers = set()
with open(os.environ["DIAR_OUT"], "w", encoding="utf-8") as f:
    for r in result:
        dur = r.end - r.start
        if dur <= 0:
            continue
        speakers.add(r.speaker)
        f.write(
            f"SPEAKER {uri} 1 {r.start:.3f} {dur:.3f} <NA> <NA> speaker_{r.speaker:02d} <NA> <NA>\n"
        )
print(f"==> sherpa-onnx found {len(speakers)} speaker(s)", flush=True)
PY
    ;;

  *)
    echo "diarize_rttm.sh: unsupported backend '$BACKEND' (expected: diarizen, pyannote, or sherpa-onnx)" >&2
    exit 1
    ;;
esac

if (( HAS_START )) && [[ -f "$OUT" ]]; then
  SHIFTED_OUT="${OUT}.shifted.tmp"
  awk -v off="$START_SECS" '
    $1 == "SPEAKER" && NF >= 8 {
      $4 = sprintf("%.3f", $4 + off)
    }
    { print }
  ' "$OUT" > "$SHIFTED_OUT"
  mv "$SHIFTED_OUT" "$OUT"
fi

echo "==> Wrote RTTM: $OUT"
