#!/usr/bin/env bash
# diarize_rttm.sh: optional wrapper around `subs-rs --diarize-only`, kept for scripts that call it.
# subs-rs does the work in Rust on Linux, macOS and Windows (no Bash, flock or Python needed
# beforehand): it extracts a 16 kHz mono WAV with ffmpeg, sets up the backend's venv with uv on
# first use, and writes a standard RTTM file for `subs-rs --diarize-rttm <file.rttm>`.
#
# Usage:
#   ./scripts/diarize_rttm.sh --setup-only   # optional: install the backend now (else on first use)
#   ./scripts/diarize_rttm.sh movie.mp4
#   ./scripts/diarize_rttm.sh movie.mkv --audio-stream 1 --min-speakers 2 --max-speakers 8
#   ./scripts/diarize_rttm.sh movie.mp4 --start 25:00 --duration 10m
#   ./scripts/diarize_rttm.sh movie.mp4 --backend sherpa-onnx
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: diarize_rttm.sh <MEDIA> [OPTIONS]

Options (passed on to `subs-rs --diarize-only`):
  -o, --out <PATH>          Output RTTM path (default: <media_stem>.rttm next to input)
  --audio-stream <IDX>      Audio track index (ffmpeg -map 0:a:<IDX>) to match subs-rs
  --start, --from <TIME>    Start timestamp (e.g. 10:00, 01:15:30, 10m, 600); RTTM times stay media-synced
  --duration <TIME>         Duration to diarize from --start (conflicts with --end)
  --end <TIME>              End timestamp (conflicts with --duration)
  --backend <NAME>          nemotron (default), diarizen, sherpa-onnx, or pyannote
  --min-speakers <N>        Optional minimum speaker hint
  --max-speakers <N>        Optional maximum speaker hint
  --device <MODE>           auto (default), cuda, mps, or cpu
  --model <REPO|DIR>        Model for nemotron or diarizen
  --batch-size <N>          DiariZen batch size (default: 8)
  --cluster-threshold <F>   sherpa-onnx clustering threshold (default: 0.5; lower = more speakers)
  --torch-index <URL>       PyTorch wheel index for the first-run setup
  --llm-url <URL>           Local llama-swap URL to unload before GPU diarization
  --no-unload-llm           Skip unloading local llama-swap before GPU diarization
  --model-dir <DIR>         sherpa-onnx model directory (default: <cache>/subs-rs/sherpa-onnx)
  --keep-wav                Keep the extracted 16 kHz mono WAV (<media_stem>.16k.wav)
  --setup-only              Only make sure the backend's Python environment is installed, then exit
  --no-setup                Fail instead of installing anything (also SUBS_RS_OFFLINE=1)
  -h, --help                Show this help and exit

Set SUBS_RS_BIN to choose the subs-rs binary (default: this checkout's target/release/subs-rs,
then ~/.local/bin/subs-rs, then subs-rs on PATH).
EOF
}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
find_subs_rs() {
  local c
  for c in "${SUBS_RS_BIN:-}" "$here/target/release/subs-rs" "$HOME/.local/bin/subs-rs" \
    "$here/target/debug/subs-rs"; do
    if [[ -n "$c" && -x "$c" ]]; then
      echo "$c"
      return
    fi
  done
  command -v subs-rs || { echo "diarize_rttm.sh: subs-rs not found (set SUBS_RS_BIN)" >&2; exit 1; }
}

args=(--diarize-only)
while (( $# > 0 )); do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -o|--out) args+=(--out "${2:?missing value for $1}"); shift 2 ;;
    --backend) args+=(--diarize-backend "${2:?missing value for $1}"); shift 2 ;;
    --device) args+=(--diarize-device "${2:?missing value for $1}"); shift 2 ;;
    --model) args+=(--diarize-model "${2:?missing value for $1}"); shift 2 ;;
    --batch-size) args+=(--diarize-batch-size "${2:?missing value for $1}"); shift 2 ;;
    --audio-stream|--start|--from|--duration|--end|--min-speakers|--max-speakers|\
    --cluster-threshold|--torch-index|--llm-url)
      args+=("$1" "${2:?missing value for $1}"); shift 2 ;;
    --model-dir) export SHERPA_MODEL_DIR="${2:?missing value for $1}"; shift 2 ;;
    --keep-wav) export SUBS_RS_KEEP_WAV=1; shift ;;
    --no-unload-llm) args+=(--no-unload-llm); shift ;;
    --no-setup) args+=(--offline); shift ;;
    # --prepare --diarize-only: check ffmpeg and set up the backend, without the Whisper models.
    --setup-only) args+=(--prepare); shift ;;
    -*) echo "diarize_rttm.sh: unknown option: $1" >&2; usage >&2; exit 1 ;;
    *) args+=("$1"); shift ;;
  esac
done

exec "$(find_subs_rs)" "${args[@]}"
