#!/usr/bin/env bash
# setup_diarize.sh: optional wrapper that installs a diarization backend ahead of time. subs-rs
# does this itself on first use (`subs-rs --diarize`, the GUI, or scripts/diarize_rttm.sh), with
# uv (downloaded if missing) and a private Python, so nothing has to be installed beforehand.
#
#   nemotron (default)  NVIDIA Nemotron 3 Diarization on a current PyTorch (venv ~/.venvs/nemotron)
#   diarizen            DiariZen WavLM-Large-s80-v2 (torch 2.1.1, venv ~/.venvs/diarizen; needs git;
#                       weights are non-commercial)
#   sherpa-onnx         Light CPU-only backend (venv ~/.venvs/sherpa-onnx)
#
# Usage:
#   ./scripts/setup_diarize.sh                       # Nemotron, PyTorch build picked from nvidia-smi
#   ./scripts/setup_diarize.sh --cpu                 # CPU-only PyTorch wheels (smaller download)
#   ./scripts/setup_diarize.sh --backend diarizen    # DiariZen instead
#   ./scripts/setup_diarize.sh --torch-index URL     # force a PyTorch wheel index (e.g. .../whl/cu126)
#   ./scripts/setup_diarize.sh --no-prefetch         # skip downloading the model weights now
#   ./scripts/setup_diarize.sh --sherpa              # also install the light sherpa-onnx CPU backend
set -euo pipefail

backend="nemotron"
args=()
sherpa=0
while (( $# > 0 )); do
  case "$1" in
    --backend) backend="${2:?missing value for $1}"; shift 2 ;;
    --cpu) args+=(--device cpu); shift ;;
    --torch-index) args+=(--torch-index "${2:?missing value for $1}"); shift 2 ;;
    --model) args+=(--model "${2:?missing value for $1}"); shift 2 ;;
    --venv) venv="${2:?missing value for $1}"; shift 2 ;;
    --src) export DIARIZEN_SRC="${2:?missing value for $1}"; shift 2 ;;
    --no-prefetch) export SUBS_RS_NO_PREFETCH=1; shift ;;
    --sherpa) sherpa=1; shift ;;
    -h|--help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "setup_diarize.sh: unknown option: $1" >&2; exit 1 ;;
  esac
done
if [[ -n "${venv:-}" ]]; then
  case "$backend" in
    nemotron) export NEMOTRON_VENV="$venv" ;;
    diarizen) export DIARIZEN_VENV="$venv" ;;
    sherpa-onnx) export SHERPA_VENV="$venv" ;;
  esac
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"$here/diarize_rttm.sh" --setup-only --backend "$backend" "${args[@]}"
if (( sherpa )); then
  "$here/diarize_rttm.sh" --setup-only --backend sherpa-onnx
fi
