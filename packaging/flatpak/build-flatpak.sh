#!/usr/bin/env bash
# Build a single-file Flatpak bundle (.flatpak) for subs-rs + subs-rs-gui + static ffmpeg.
# Usage:
#   ./packaging/flatpak/build-flatpak.sh [--bin-dir <dir>] [--ffmpeg <path>] [--out <path>]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
FLATPAK_DIR="$ROOT/packaging/flatpak"
BIN_DIR=""
FFMPEG_PATH=""
OUT="$ROOT/dist/subs-rs-linux-x86_64.flatpak"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --ffmpeg) FFMPEG_PATH="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,5p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

command -v flatpak >/dev/null || { echo "flatpak is required" >&2; exit 1; }
command -v flatpak-builder >/dev/null || { echo "flatpak-builder is required" >&2; exit 1; }

SUBS_BIN="${BIN_DIR:+$BIN_DIR/subs-rs}"
GUI_BIN="${BIN_DIR:+$BIN_DIR/subs-rs-gui}"
[[ -z "$SUBS_BIN" ]] && SUBS_BIN="$ROOT/target/release/subs-rs"
[[ -z "$GUI_BIN" ]] && GUI_BIN="$ROOT/gui/target/release/subs-rs-gui"

[[ -x "$SUBS_BIN" ]] || { echo "Missing subs-rs binary at $SUBS_BIN" >&2; exit 1; }
[[ -x "$GUI_BIN" ]] || { echo "Missing subs-rs-gui binary at $GUI_BIN" >&2; exit 1; }

STAGE="$FLATPAK_DIR/stage"
BUILD_DIR="$FLATPAK_DIR/.build"
REPO_DIR="$FLATPAK_DIR/.repo"
trap 'rm -rf "$STAGE" "$BUILD_DIR" "$REPO_DIR"' EXIT

mkdir -p "$STAGE" "$(dirname "$OUT")"
cp "$SUBS_BIN" "$STAGE/subs-rs"
cp "$GUI_BIN" "$STAGE/subs-rs-gui"
chmod +x "$STAGE/subs-rs" "$STAGE/subs-rs-gui"

if [[ -n "$FFMPEG_PATH" ]]; then
  cp "$FFMPEG_PATH" "$STAGE/ffmpeg"
  chmod +x "$STAGE/ffmpeg"
else
  python3 "$ROOT/packaging/fetch_ffmpeg.py" "$STAGE/ffmpeg" --os linux --arch x86_64
fi

flatpak remote-add --user --if-not-exists flathub https://dl.flathub.org/repo/flathub.flatpakrepo
flatpak install --user --noninteractive --or-update flathub org.freedesktop.Platform//24.08 org.freedesktop.Sdk//24.08

flatpak-builder --force-clean --user --repo="$REPO_DIR" "$BUILD_DIR" \
  "$FLATPAK_DIR/io.github.alexandre_k.SubtitleGenerator.yml"

flatpak build-bundle "$REPO_DIR" "$OUT" io.github.alexandre_k.SubtitleGenerator
echo "Created Flatpak bundle: $OUT"
echo "Install with: flatpak install --user \"$OUT\""
echo "Run with:     flatpak run io.github.alexandre_k.SubtitleGenerator"
