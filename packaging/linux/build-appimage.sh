#!/usr/bin/env bash
# Build a self-contained Linux x86_64 AppImage for subs-rs + subs-rs-gui + static ffmpeg.
# Usage:
#   ./packaging/linux/build-appimage.sh [--bin-dir <dir>] [--ffmpeg <path>|--no-ffmpeg] [--out <path>]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN_DIR=""
FFMPEG_PATH=""
BUNDLE_FFMPEG=1
OUT="$ROOT/dist/subs-rs-linux-x86_64.AppImage"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --ffmpeg) FFMPEG_PATH="$2"; shift 2 ;;
    --no-ffmpeg) BUNDLE_FFMPEG=0; shift ;;
    --out) OUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,5p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SUBS_BIN="${BIN_DIR:+$BIN_DIR/subs-rs}"
GUI_BIN="${BIN_DIR:+$BIN_DIR/subs-rs-gui}"
[[ -z "$SUBS_BIN" ]] && SUBS_BIN="$ROOT/target/release/subs-rs"
[[ -z "$GUI_BIN" ]] && GUI_BIN="$ROOT/gui/target/release/subs-rs-gui"

[[ -x "$SUBS_BIN" ]] || { echo "Missing subs-rs binary at $SUBS_BIN (build with: cargo build --release --features vulkan)" >&2; exit 1; }
[[ -x "$GUI_BIN" ]] || { echo "Missing subs-rs-gui binary at $GUI_BIN (build with: cargo build --release --manifest-path gui/Cargo.toml)" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

APPDIR="$WORK/subs-rs.AppDir"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" \
  "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
  "$(dirname "$OUT")"

cp "$SUBS_BIN" "$APPDIR/usr/bin/subs-rs"
cp "$GUI_BIN" "$APPDIR/usr/bin/subs-rs-gui"
chmod +x "$APPDIR/usr/bin/subs-rs" "$APPDIR/usr/bin/subs-rs-gui"

if [[ "$BUNDLE_FFMPEG" -eq 1 ]]; then
  if [[ -n "$FFMPEG_PATH" ]]; then
    cp "$FFMPEG_PATH" "$APPDIR/usr/bin/ffmpeg"
    chmod +x "$APPDIR/usr/bin/ffmpeg"
  else
    python3 "$ROOT/packaging/fetch_ffmpeg.py" "$APPDIR/usr/bin/ffmpeg" --os linux --arch x86_64
  fi
fi

# Bundle libvulkan.so.1 if present so the AppImage runs even on minimal distros without libvulkan1.
# Host Vulkan ICDs in /usr/share/vulkan/icd.d are still discovered dynamically at runtime.
for candidate in /usr/lib/x86_64-linux-gnu/libvulkan.so.1 /usr/lib64/libvulkan.so.1 /usr/lib/libvulkan.so.1; do
  if [[ -e "$candidate" ]]; then
    cp -L "$candidate" "$APPDIR/usr/lib/libvulkan.so.1"
    break
  fi
done

cp "$ROOT/packaging/linux/subs-rs.desktop" "$APPDIR/subs-rs.desktop"
cp "$ROOT/packaging/linux/subs-rs.desktop" "$APPDIR/usr/share/applications/subs-rs.desktop"
cp "$ROOT/packaging/linux/subs-rs.svg" "$APPDIR/subs-rs.svg"
cp "$ROOT/packaging/linux/subs-rs.svg" "$APPDIR/usr/share/icons/hicolor/scalable/apps/subs-rs.svg"
ln -sf subs-rs.svg "$APPDIR/.DirIcon"

cat > "$APPDIR/AppRun" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export PATH="${HERE}/usr/bin:${PATH}"
export LD_LIBRARY_PATH="${HERE}/usr/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Allow invoking the CLI directly via `subs-rs.AppImage --cli ...` or a `subs-rs` symlink.
if [[ "$(basename "${ARGV0:-$0}")" == "subs-rs" ]]; then
  exec "${HERE}/usr/bin/subs-rs" "$@"
fi
if [[ "${1:-}" == "--cli" ]]; then
  shift
  exec "${HERE}/usr/bin/subs-rs" "$@"
fi
exec "${HERE}/usr/bin/subs-rs-gui" "$@"
EOF
chmod +x "$APPDIR/AppRun"

APPIMAGETOOL="${APPIMAGETOOL:-}"
if [[ -z "$APPIMAGETOOL" ]]; then
  if command -v appimagetool >/dev/null 2>&1; then
    APPIMAGETOOL="appimagetool"
  else
    CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/subs-rs/packaging"
    mkdir -p "$CACHE_DIR"
    APPIMAGETOOL="$CACHE_DIR/appimagetool-x86_64.AppImage"
    if [[ ! -x "$APPIMAGETOOL" ]]; then
      echo "Downloading appimagetool-x86_64.AppImage ..."
      curl -fsSL "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage" -o "$APPIMAGETOOL.part"
      chmod +x "$APPIMAGETOOL.part"
      mv "$APPIMAGETOOL.part" "$APPIMAGETOOL"
    fi
  fi
fi

ARCH=x86_64 "$APPIMAGETOOL" --appimage-extract-and-run "$APPDIR" "$OUT"
chmod +x "$OUT"
echo "Created AppImage: $OUT"
