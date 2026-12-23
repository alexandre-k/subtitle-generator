#!/usr/bin/env bash
# setup_diarize.sh: one-time, token-free install of the DiariZen speaker diarization backend used by
# scripts/diarize_rttm.sh (default backend). No Hugging Face account, token, or gated model is needed:
# DiariZen (BUT-FIT/diarizen-wavlm-large-s80-md-v2) and its speaker-embedding model
# (pyannote/wespeaker-voxceleb-resnet34-LM) are public repositories.
#
# Usage:
#   ./scripts/setup_diarize.sh                 # CUDA 12.1 PyTorch (RTX 20xx/30xx/40xx, 4 GB VRAM is enough)
#   ./scripts/setup_diarize.sh --cpu           # CPU-only PyTorch wheels (smaller download)
#   ./scripts/setup_diarize.sh --no-prefetch   # skip downloading the model weights now
#   ./scripts/setup_diarize.sh --sherpa        # also install the lightweight CPU sherpa-onnx fallback
set -euo pipefail

VENV="${DIARIZEN_VENV:-$HOME/.venvs/diarizen}"
SRC="${DIARIZEN_SRC:-$HOME/.local/share/subs-rs/DiariZen}"
# Pinned DiariZen commit (main as of 2026-08-04) so installs stay reproducible.
DIARIZEN_REPO="https://github.com/BUTSpeechFIT/DiariZen.git"
DIARIZEN_REF="844f5555b0a98acd0931511fc641a8c5b8ba92c7"
MODEL="${DIARIZEN_MODEL:-BUT-FIT/diarizen-wavlm-large-s80-md-v2}"
PY_VERSION="3.10"
TORCH_INDEX="https://download.pytorch.org/whl/cu121"
PREFETCH=1
SHERPA=0

say()  { printf '\e[1;32m==>\e[0m %s\n' "$*"; }
die()  { printf '\e[1;31mxx\e[0m  %s\n' "$*" >&2; exit 1; }

while (( $# > 0 )); do
  case "$1" in
    --cpu) TORCH_INDEX="https://download.pytorch.org/whl/cpu"; shift ;;
    --venv) VENV="${2:?missing value for $1}"; shift 2 ;;
    --src) SRC="${2:?missing value for $1}"; shift 2 ;;
    --model) MODEL="${2:?missing value for $1}"; shift 2 ;;
    --no-prefetch) PREFETCH=0; shift ;;
    --sherpa) SHERPA=1; shift ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

command -v git >/dev/null || die "git is required"

# DiariZen pins torch 2.1.1, which ships wheels for Python 3.8-3.11 only. Prefer uv (downloads a
# private Python 3.10 without touching the system), else use an installed python3.10.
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

if [[ ! -d "$SRC/.git" ]]; then
  say "Cloning DiariZen into $SRC"
  mkdir -p "$(dirname "$SRC")"
  git clone --quiet "$DIARIZEN_REPO" "$SRC"
fi
git -C "$SRC" fetch --quiet origin "$DIARIZEN_REF" 2>/dev/null || git -C "$SRC" fetch --quiet origin
git -C "$SRC" checkout --quiet "$DIARIZEN_REF"

say "Installing PyTorch 2.1.1 ($TORCH_INDEX)"
if ! pip_install "torch==2.1.1" "torchaudio==2.1.1" --index-url "$TORCH_INDEX"; then
  # PyPI's Linux torch 2.1.1 wheel is the CUDA 12.1 build (it also runs on CPU).
  say "PyTorch index unreachable; falling back to PyPI wheels"
  pip_install "torch==2.1.1" "torchaudio==2.1.1"
fi

# Only the packages DiariZen inference needs (its requirements.txt also lists training/notebook
# tools such as jupyterlab, pesq and tensorboard).
say "Installing DiariZen and its bundled pyannote.audio fork"
pip_install -c "$SRC/constraints.txt" \
  "numpy==1.26.4" "accelerate==1.6.0" einops scipy librosa soundfile toml tqdm torchinfo \
  psutil pandas pyyaml h5py joblib
pip_install -c "$SRC/constraints.txt" -e "$SRC/pyannote-audio"
pip_install -c "$SRC/constraints.txt" --no-deps -e "$SRC"

if (( SHERPA )); then
  say "Installing the sherpa-onnx CPU fallback backend"
  pip_install sherpa-onnx
fi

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

say "Done. Diarize with: ./scripts/diarize_rttm.sh movie.mp4   (backend: diarizen)"
