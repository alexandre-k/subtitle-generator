#!/usr/bin/env bash
# setup.sh: build subs-rs (with CUDA) and subs-rs-gui inside a container that has NVIDIA's CUDA
# compiler, and install launchers for both in ~/.local/bin. Run from this folder.
#   ./setup.sh            build (first time ~5 GB container + ~10 min compile)
#   ./setup.sh --rebuild  rebuild after changing the code
# Afterwards:  subs-rs movie.mkv   or   subs-rs-gui
# Models, ffmpeg, uv and the diarization Python environments are not installed here: subs-rs
# fetches whatever is missing on first use (`subs-rs --prepare [--diarize]` does it ahead of time).
set -euo pipefail

BOX="cuda-dev"
HERE="$(cd "$(dirname "$0")" && pwd)"
TAGS=(13.0.2-devel-ubuntu24.04 13.0.1-devel-ubuntu24.04 13.0.0-devel-ubuntu24.04 12.9.1-devel-ubuntu24.04 12.8.1-devel-ubuntu24.04)
export PATH="$HOME/.local/bin:$PATH"

say()  { printf '\e[1;32m==>\e[0m %s\n' "$*"; }
warn() { printf '\e[1;33m!!\e[0m  %s\n' "$*" >&2; }
die()  { printf '\e[1;31mxx\e[0m  %s\n' "$*" >&2; exit 1; }
fmt_s() { (( $1 >= 60 )) && printf '%dm %02ds' $(( $1 / 60 )) $(( $1 % 60 )) || printf '%ds' "$1"; }
SETUP_START=$SECONDS
TIMINGS=()
rec_time() { TIMINGS+=("$(printf '  %-24s: %s' "$1" "$(fmt_s "$2")")"); }

[[ -f "$HERE/Cargo.toml" ]] || die "Run this from the subs-rs folder."
command -v distrobox >/dev/null || die "distrobox not found; install distrobox first."
command -v podman >/dev/null || command -v docker >/dev/null || command -v lilipod >/dev/null \
  || die "No container manager (podman/docker/lilipod) found. Run ./setup.sh from the host, not inside a toolbox/container."
free=$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')
(( free >= 8 )) || die "Only ${free} GB free; the CUDA build container needs about 6 GB."

# Load NVIDIA compute module only if /dev/nvidia-uvm is missing (avoids sudo when GPU is already awake)
if [[ ! -e /dev/nvidia-uvm ]] && modinfo nvidia_uvm >/dev/null 2>&1; then
  say "Loading NVIDIA compute driver (nvidia_uvm)"
  sudo modprobe nvidia_uvm && sudo nvidia-modprobe -u -c=0 2>/dev/null || true
fi

if ! distrobox list 2>/dev/null | awk -F'|' '{gsub(/ /,"",$2); print $2}' | grep -qx "$BOX"; then
  t0=$SECONDS
  image=""
  for t in "${TAGS[@]}"; do
    say "Trying NVIDIA's CUDA image nvidia/cuda:$t"
    if podman pull "docker.io/nvidia/cuda:$t"; then image="docker.io/nvidia/cuda:$t"; break; fi
  done
  [[ -n "$image" ]] || die "Could not download an nvidia/cuda devel image (check the internet connection)."
  say "Creating the '$BOX' container from $image (with GPU access)"
  distrobox create --yes --name "$BOX" --nvidia --image "$image" \
    --additional-packages "build-essential cmake clang libclang-dev pkg-config curl ffmpeg git"
  rec_time "Container image/create" $(( SECONDS - t0 ))
fi

t0=$SECONDS
if [[ "$(podman inspect --format '{{.State.Status}}' "$BOX" 2>/dev/null || true)" != running ]]; then
  podman start "$BOX" >/dev/null
fi
started=$(podman inspect --format '{{.State.StartedAt.Unix}}' "$BOX")
if ! grep -qx "container_setup_done" < <(podman logs --since "$started" "$BOX" 2>&1); then
  say "Finishing '$BOX' container setup (installing Ubuntu packages and creating user '$USER') ..."
  podman logs --tail 10 -f "$BOX" &
  log_pid=$!
  trap 'kill "$log_pid" 2>/dev/null || true' EXIT INT TERM
  until grep -qx "container_setup_done" < <(podman logs --since "$started" "$BOX" 2>&1); do
    [[ "$(podman inspect --format '{{.State.Status}}' "$BOX" 2>/dev/null || true)" == running ]] || {
      kill "$log_pid" 2>/dev/null || true
      die "Container '$BOX' stopped during setup (check: podman logs $BOX)."
    }
    sleep 1
  done
  kill "$log_pid" 2>/dev/null || true
  wait "$log_pid" 2>/dev/null || true
  trap - EXIT INT TERM
  rec_time "Container setup" $(( SECONDS - t0 ))
fi

say "Building (CUDA, for the RTX 3050 Ti's architecture only, to keep the build short)"
t0=$SECONDS
distrobox enter "$BOX" -- bash -lc "
  set -e
  if ! command -v cargo >/dev/null && [ ! -x \"\$HOME/.cargo/bin/cargo\" ]; then
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal
  fi
  . \"\$HOME/.cargo/env\"
  cd '$HERE'
  export CMAKE_CUDA_ARCHITECTURES=86 CUDA_PATH=/usr/local/cuda
  # Ignore host ~/.cargo/config.toml tools (e.g. sccache, mold) not installed in the container
  export CARGO_BUILD_RUSTC_WRAPPER="" RUSTC_WRAPPER="" RUSTFLAGS="" CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=cc
  [ \"${1:-}\" = --rebuild ] && cargo clean -p whisper-rs-sys || true
  cargo build --release --features cuda
  cargo build --release --manifest-path gui/Cargo.toml
  cargo build --release --manifest-path gui/Cargo.toml --features geek --target-dir gui/target-geek
"
rec_time "CUDA Cargo build" $(( SECONDS - t0 ))

mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/subs-rs" <<EOF
#!/usr/bin/env bash
# launcher: runs subs-rs inside the '$BOX' container (it needs the CUDA libraries there)
export SUBS_RS_LAUNCH_NS="\${SUBS_RS_LAUNCH_NS:-\$(date +%s%N)}"
args=(); for x in "\$@"; do [[ -e "\$x" ]] && x="\$(realpath "\$x")"; args+=("\$x"); done
if ! command -v podman >/dev/null 2>&1 && ! command -v docker >/dev/null 2>&1 && ! command -v lilipod >/dev/null 2>&1; then
  if [[ -f /run/.containerenv ]]; then
    SELF="\$(realpath "\$0")"
    if command -v flatpak-spawn >/dev/null 2>&1; then
      exec flatpak-spawn --host env "SUBS_RS_LAUNCH_NS=\$SUBS_RS_LAUNCH_NS" "\$SELF" "\${args[@]}"
    elif command -v distrobox-host-exec >/dev/null 2>&1; then
      exec distrobox-host-exec env "SUBS_RS_LAUNCH_NS=\$SUBS_RS_LAUNCH_NS" "\$SELF" "\${args[@]}"
    fi
  fi
fi
if [[ ! -e /dev/nvidia-uvm ]] && modinfo nvidia_uvm >/dev/null 2>&1; then
  sudo modprobe nvidia_uvm && sudo nvidia-modprobe -u -c=0 2>/dev/null || true
fi
DISTROBOX="\$(command -v distrobox || true)"
if [[ -z "\$DISTROBOX" && -x "\$HOME/.local/bin/distrobox" ]]; then
  DISTROBOX="\$HOME/.local/bin/distrobox"
fi
export PATH="\$HOME/.local/bin:\$PATH"
exec "\${DISTROBOX:-distrobox}" enter $BOX -- '$HERE/target/release/subs-rs' "\${args[@]}"
EOF
chmod +x "$HOME/.local/bin/subs-rs"

# The GUI needs no CUDA: it runs on the host and calls the subs-rs launcher above.
# subs-rs-gui is the standard UI, subs-rs-gui-geek the full-featured one.
install_gui_launcher() { # name, binary
  cat > "$HOME/.local/bin/$1" <<EOF
#!/usr/bin/env bash
# launcher: runs $1 from '$HERE' (it finds subs-rs in ~/.local/bin)
cd '$HERE' && exec '$2' "\$@"
EOF
  chmod +x "$HOME/.local/bin/$1"
}
install_gui_launcher subs-rs-gui "$HERE/gui/target/release/subs-rs-gui"
install_gui_launcher subs-rs-gui-geek "$HERE/gui/target-geek/release/subs-rs-gui"

# No ffmpeg check here: subs-rs uses the system ffmpeg when it has the eac3 decoder and otherwise
# downloads a static build with full codecs on first use (unless --offline).

t0=$SECONDS
say "Checking that the CUDA build sees the GPU"
distrobox enter "$BOX" -- nvidia-smi -L || die "The container cannot see the GPU."
rec_time "GPU check" $(( SECONDS - t0 ))

say "Timing:"
for line in "${TIMINGS[@]}"; do printf '%s\n' "$line"; done
printf '  %-24s: %s\n' "Total" "$(fmt_s $(( SECONDS - SETUP_START )))"
say "Done. Try:  subs-rs ~/Videos/movie.mkv   or   subs-rs-gui     (subs-rs --help for options)"
say "The first run downloads the Whisper model (~550 MB) and the VAD model; 'subs-rs --prepare' does it now."
