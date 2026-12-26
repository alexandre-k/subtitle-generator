#!/usr/bin/env bash
# Package subs-rs + subs-rs-gui + static ffmpeg into a macOS SubMaker.app and .dmg.
# Usage:
#   ./packaging/macos/build-dmg.sh [--bin-dir <dir>] [--ffmpeg <path>] [--out <path>]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN_DIR=""
FFMPEG_PATH=""
OUT="$ROOT/dist/subs-rs-macos-arm64.dmg"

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

SUBS_BIN="${BIN_DIR:+$BIN_DIR/subs-rs}"
GUI_BIN="${BIN_DIR:+$BIN_DIR/subs-rs-gui}"
[[ -z "$SUBS_BIN" ]] && SUBS_BIN="$ROOT/target/release/subs-rs"
[[ -z "$GUI_BIN" ]] && GUI_BIN="$ROOT/gui/target/release/subs-rs-gui"

[[ -x "$SUBS_BIN" ]] || { echo "Missing subs-rs binary at $SUBS_BIN" >&2; exit 1; }
[[ -x "$GUI_BIN" ]] || { echo "Missing subs-rs-gui binary at $GUI_BIN" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

APP="$WORK/SubMaker.app"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$(dirname "$OUT")"

cp "$SUBS_BIN" "$APP/Contents/MacOS/subs-rs"
cp "$GUI_BIN" "$APP/Contents/MacOS/subs-rs-gui"
chmod +x "$APP/Contents/MacOS/subs-rs" "$APP/Contents/MacOS/subs-rs-gui"

if [[ -n "$FFMPEG_PATH" ]]; then
  cp "$FFMPEG_PATH" "$APP/Contents/MacOS/ffmpeg"
  chmod +x "$APP/Contents/MacOS/ffmpeg"
else
  python3 "$ROOT/packaging/fetch_ffmpeg.py" "$APP/Contents/MacOS/ffmpeg" --os darwin --arch "$(uname -m)"
fi

cat > "$APP/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>SubMaker</string>
  <key>CFBundleDisplayName</key>
  <string>SubMaker (subs-rs)</string>
  <key>CFBundleIdentifier</key>
  <string>io.github.alexandre-k.SubtitleGenerator</string>
  <key>CFBundleVersion</key>
  <string>0.1.0</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.0</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>subs-rs-gui</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
EOF

# Ad-hoc sign so macOS Gatekeeper handles the local bundle cleanly
codesign --force --deep --sign - "$APP" 2>/dev/null || true

ln -s /Applications "$WORK/Applications"
rm -f "$OUT"
hdiutil create -volname "SubMaker" -srcfolder "$WORK" -ov -format UDZO "$OUT"
echo "Created macOS DMG: $OUT"
