#!/usr/bin/env bash
# setup_diarize.sh: one-time, token-free install of a speaker diarization backend for
# scripts/diarize_rttm.sh. No Hugging Face account, token, or gated model is needed.
#
#   nemotron (default)  NVIDIA Nemotron 3 Diarization via Hugging Face Transformers, on a current
#                       PyTorch (Python 3.12, venv ~/.venvs/nemotron). Up to 8 speakers.
#   diarizen            DiariZen WavLM-Large-s80-v2 (Python 3.10, torch 2.1.1 as DiariZen pins,
#                       venv ~/.venvs/diarizen). No speaker limit; weights are non-commercial.
#   sherpa-onnx         Light CPU-only backend (Python 3.12, venv ~/.venvs/sherpa-onnx).
#
# scripts/diarize_rttm.sh runs this automatically the first time a backend is used.
#
# Usage:
#   ./scripts/setup_diarize.sh                       # Nemotron, PyTorch build picked from nvidia-smi
#   ./scripts/setup_diarize.sh --cpu                 # CPU-only PyTorch wheels (smaller download)
#   ./scripts/setup_diarize.sh --backend diarizen    # DiariZen instead
#   ./scripts/setup_diarize.sh --torch-index URL     # force a PyTorch wheel index (e.g. .../whl/cu126)
#   ./scripts/setup_diarize.sh --no-prefetch         # skip downloading the model weights now
#   ./scripts/setup_diarize.sh --sherpa              # also install the light sherpa-onnx CPU backend
set -euo pipefail

BACKEND="nemotron"
VENV=""
SRC="${DIARIZEN_SRC:-$HOME/.local/share/subs-rs/DiariZen}"
# Pinned DiariZen commit (main as of 2026-08-04) so installs stay reproducible.
DIARIZEN_REPO="https://github.com/BUTSpeechFIT/DiariZen.git"
DIARIZEN_REF="844f5555b0a98acd0931511fc641a8c5b8ba92c7"
MODEL=""
TORCH_INDEX=""
CPU=0
PREFETCH=1
SHERPA=0
PT="https://download.pytorch.org/whl"

say()  { printf '\e[1;32m==>\e[0m %s\n' "$*"; }
warn() { printf '\e[1;33m!!\e[0m  %s\n' "$*" >&2; }
die()  { printf '\e[1;31mxx\e[0m  %s\n' "$*" >&2; exit 1; }

while (( $# > 0 )); do
  case "$1" in
    --backend) BACKEND="${2:?missing value for $1}"; shift 2 ;;
    --cpu) CPU=1; shift ;;
    --torch-index) TORCH_INDEX="${2:?missing value for $1}"; shift 2 ;;
    --venv) VENV="${2:?missing value for $1}"; shift 2 ;;
    --src) SRC="${2:?missing value for $1}"; shift 2 ;;
    --model) MODEL="${2:?missing value for $1}"; shift 2 ;;
    --no-prefetch) PREFETCH=0; shift ;;
    --sherpa) SHERPA=1; shift ;;
    -h|--help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

case "$BACKEND" in
  nemotron)
    VENV="${VENV:-${NEMOTRON_VENV:-$HOME/.venvs/nemotron}}"
    MODEL="${MODEL:-${NEMOTRON_MODEL:-nvidia/Nemotron-3-Diarization}}"
    PY_VERSION="3.12"
    ;;
  diarizen)
    VENV="${VENV:-${DIARIZEN_VENV:-$HOME/.venvs/diarizen}}"
    MODEL="${MODEL:-${DIARIZEN_MODEL:-BUT-FIT/diarizen-wavlm-large-s80-md-v2}}"
    PY_VERSION="3.10"   # torch 2.1.1 ships wheels for Python 3.8-3.11 only
    ;;
  sherpa-onnx)
    VENV="${VENV:-${SHERPA_VENV:-$HOME/.venvs/sherpa-onnx}}"
    PY_VERSION="3.12"
    ;;
  *) die "unknown backend '$BACKEND' (expected: nemotron, diarizen, or sherpa-onnx)" ;;
esac

# Prefer uv (downloads a private Python without touching the system), else an installed pythonX.Y.
if [[ ! -x "$VENV/bin/python" ]]; then
  mkdir -p "$(dirname "$VENV")"
  if command -v uv >/dev/null 2>&1; then
    say "Creating Python $PY_VERSION venv with uv: $VENV"
    uv venv --seed --python "$PY_VERSION" "$VENV"
  elif command -v "python$PY_VERSION" >/dev/null 2>&1; then
    say "Creating Python $PY_VERSION venv: $VENV"
    "python$PY_VERSION" -m venv "$VENV"
  else
    die "Python $PY_VERSION not found. Install uv (pip install --user uv) or python$PY_VERSION, then re-run."
  fi
fi
PY="$VENV/bin/python"
pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PY" "$@"
  else
    "$PY" -m pip install "$@"
  fi
}

# Pick the PyTorch wheel index for a current PyTorch from the driver's CUDA version (nvidia-smi).
# CUDA 12.8 wheels cover RTX 20xx through RTX 50xx (Blackwell) and run on any CUDA 12 driver.
# Fallbacks: no nvidia-smi -> CPU wheels; nvidia-smi that fails, hangs, or prints no readable
# "CUDA Version: X.Y" -> CUDA 12.8 wheels with a warning (if they cannot use the GPU,
# diarize_rttm.sh's `--device auto` still runs on the CPU). Diagnostics go to stderr only.
pick_torch_index() {
  if (( CPU )); then
    echo "$PT/cpu"
    return 0
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    warn "nvidia-smi not found (no NVIDIA driver?); installing CPU PyTorch. Use --torch-index to override."
    echo "$PT/cpu"
    return 0
  fi
  local out="" cuda="" major=""
  if command -v timeout >/dev/null 2>&1; then
    out="$( (timeout 15 nvidia-smi 2>/dev/null || true) | tr -d '\000')"
  else
    out="$( (nvidia-smi 2>/dev/null || true) | tr -d '\000')"
  fi
  cuda="$(printf '%s\n' "$out" | sed -n 's/.*CUDA Version: *\([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p' | head -n 1 || true)"
  major="${cuda%%.*}"
  if [[ ! "$major" =~ ^[0-9]+$ ]]; then
    warn "Could not read a CUDA version from nvidia-smi; installing CUDA 12.8 PyTorch. Use --torch-index or --cpu to override."
    echo "$PT/cu128"
  elif (( major >= 13 )); then
    echo "pypi"   # PyPI's default Linux wheels are the newest CUDA 13 build
  elif (( major == 12 )); then
    echo "$PT/cu128"
  elif (( major == 11 )); then
    warn "NVIDIA driver supports CUDA $cuda only; update the driver for current PyTorch. Trying CUDA 11.8 wheels."
    echo "$PT/cu118"
  else
    warn "nvidia-smi reports CUDA $cuda, which current PyTorch does not support; installing CPU PyTorch."
    echo "$PT/cpu"
  fi
}

install_torch() {
  local index="$1"
  shift
  if [[ "$index" == "pypi" ]]; then
    pip_install "$@"
  elif ! pip_install "$@" --index-url "$index"; then
    say "PyTorch index $index unreachable; falling back to PyPI wheels"
    pip_install "$@"
  fi
}

if [[ "$BACKEND" == "sherpa-onnx" ]]; then
  say "Installing sherpa-onnx (CPU)"
  pip_install sherpa-onnx numpy
  "$PY" -c 'import sherpa_onnx; print("   sherpa-onnx", sherpa_onnx.__version__)'
elif [[ "$BACKEND" == "nemotron" ]]; then
  index="${TORCH_INDEX:-}"
  if [[ -z "$index" ]]; then
    index="$(pick_torch_index)" || index="$PT/cu128"
    [[ -n "$index" ]] || index="$PT/cu128"
  fi
  say "Installing current PyTorch ($index)"
  install_torch "$index" torch
  say "Installing Hugging Face Transformers (Nemotron 3 Diarization support)"
  pip_install "transformers>=5.27.1" numpy

  say "Checking the installation"
  "$PY" - <<'PY'
import torch
from transformers import Nemotron3DiarizationForAudioFrameClassification  # noqa: F401
cuda = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if cuda else "cpu"
print(f"   torch {torch.__version__} (CUDA {torch.version.cuda}) | GPU: {cuda} ({name})")
PY

  if (( PREFETCH )); then
    say "Downloading $MODEL (public, no token; ~400 MB)"
    DIAR_MODEL="$MODEL" "$PY" - <<'PY'
import os
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
AutoProcessor.from_pretrained(os.environ["DIAR_MODEL"])
AutoModelForAudioFrameClassification.from_pretrained(os.environ["DIAR_MODEL"])
print("   ok")
PY
  fi
else
  command -v git >/dev/null || die "git is required"
  if [[ ! -d "$SRC/.git" ]]; then
    say "Cloning DiariZen into $SRC"
    mkdir -p "$(dirname "$SRC")"
    git clone --quiet "$DIARIZEN_REPO" "$SRC"
  fi
  git -C "$SRC" fetch --quiet origin "$DIARIZEN_REF" 2>/dev/null || git -C "$SRC" fetch --quiet origin
  git -C "$SRC" checkout --quiet "$DIARIZEN_REF"

  if (( CPU )); then
    index="${TORCH_INDEX:-$PT/cpu}"
  else
    index="${TORCH_INDEX:-$PT/cu121}"
  fi
  say "Installing PyTorch 2.1.1 ($index), as DiariZen pins"
  # PyPI's Linux torch 2.1.1 wheel (the fallback) is the CUDA 12.1 build; it also runs on CPU.
  install_torch "$index" "torch==2.1.1" "torchaudio==2.1.1"

  # Only the packages DiariZen inference needs (its requirements.txt also lists training/notebook
  # tools such as jupyterlab, pesq and tensorboard).
  say "Installing DiariZen and its bundled pyannote.audio fork"
  pip_install -c "$SRC/constraints.txt" \
    "numpy==1.26.4" "accelerate==1.6.0" einops scipy librosa soundfile toml tqdm torchinfo \
    psutil pandas pyyaml h5py joblib
  pip_install -c "$SRC/constraints.txt" -e "$SRC/pyannote-audio"
  pip_install -c "$SRC/constraints.txt" --no-deps -e "$SRC"

  say "Checking the installation"
  "$PY" - <<'PY'
import torch
from diarizen.pipelines.inference import DiariZenPipeline  # noqa: F401
cuda = torch.cuda.is_available()
name = torch.cuda.get_device_name(0) if cuda else "cpu"
print(f"   torch {torch.__version__} | CUDA: {cuda} ({name})")
PY

  if (( PREFETCH )); then
    say "Downloading $MODEL and the speaker-embedding model (public, no token)"
    DIARIZEN_MODEL="$MODEL" "$PY" - <<'PY'
import os
from huggingface_hub import hf_hub_download, snapshot_download
print("  ", snapshot_download(os.environ["DIARIZEN_MODEL"]))
print("  ", hf_hub_download("pyannote/wespeaker-voxceleb-resnet34-LM", "pytorch_model.bin"))
PY
  fi
fi

if (( SHERPA )); then
  say "Installing the sherpa-onnx CPU backend"
  pip_install sherpa-onnx
fi

say "Done. Diarize with: ./scripts/diarize_rttm.sh movie.mp4 --backend $BACKEND"
