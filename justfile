# Run `just` with no arguments to list available recipes
default:
    @just --list

# Env overrides to bypass host ~/.cargo/config.toml tools (e.g. sccache, mold)
export CARGO_BUILD_RUSTC_WRAPPER := ""
export RUSTC_WRAPPER := ""
export RUSTFLAGS := ""
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER := "cc"

box := "cuda-dev"
bin := env("HOME") / ".local/bin"
cuda_arch := env("CUDA_ARCH", "86")
cuda_image := "docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04"

# Run full setup: check ffmpeg, build CLI, build both GUIs
all: check-ffmpeg cli gui
    @echo "Done. Commands: subs-rs | subs-rs-gui | subs-rs-gui-geek"

# Ensure the CUDA distrobox container exists (run on host, not inside a toolbox)
box:
    #!/usr/bin/env bash
    set -euo pipefail
    if ! distrobox list 2>/dev/null | awk -F'|' '{gsub(/ /,"",$2); print $2}' | grep -qx "{{box}}"; then
        distrobox create --yes --name "{{box}}" --nvidia \
            --image "{{cuda_image}}" \
            --additional-packages "build-essential cmake clang libclang-dev pkg-config curl ffmpeg git"
    fi

# Build the CLI (CUDA in distrobox on Linux+NVIDIA, Metal on macOS, CPU fallback)
cli rebuild="":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p "{{bin}}"
    if [[ "$(uname -s)" == "Darwin" ]]; then
        cargo build --release --manifest-path Cargo.toml --features metal
        cp target/release/subs-rs "{{bin}}/subs-rs"
    elif command -v distrobox >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
        just box
        clean=""
        [[ "{{rebuild}}" == "rebuild" ]] && clean="cargo clean -p whisper-rs-sys &&"
        distrobox enter "{{box}}" -- bash -lc "
            set -e
            [ -f \"\$HOME/.cargo/env\" ] && . \"\$HOME/.cargo/env\"
            command -v cargo >/dev/null || { curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal; . \"\$HOME/.cargo/env\"; }
            cd '$(pwd)'
            $clean CMAKE_CUDA_ARCHITECTURES={{cuda_arch}} CUDA_PATH=/usr/local/cuda cargo build --release --features cuda
        "
        printf '#!/usr/bin/env bash\nexec distrobox enter %s -- "%s/target/release/subs-rs" "$@"\n' "{{box}}" "$(pwd)" > "{{bin}}/subs-rs"
        chmod +x "{{bin}}/subs-rs"
    else
        cargo build --release --manifest-path Cargo.toml
        cp target/release/subs-rs "{{bin}}/subs-rs"
    fi

# Build both GUI variants on the host (standard + geek)
gui:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p "{{bin}}"
    cargo build --release --manifest-path gui/Cargo.toml
    cp gui/target/release/subs-rs-gui "{{bin}}/subs-rs-gui"
    cargo build --release --manifest-path gui/Cargo.toml --features geek
    cp gui/target/release/subs-rs-gui "{{bin}}/subs-rs-gui-geek"

# Build only one GUI variant: `just gui-std` or `just gui-geek`
gui-std:
    mkdir -p "{{bin}}"
    cargo build --release --manifest-path gui/Cargo.toml
    cp gui/target/release/subs-rs-gui "{{bin}}/subs-rs-gui"

gui-geek:
    mkdir -p "{{bin}}"
    cargo build --release --manifest-path gui/Cargo.toml --features geek
    cp gui/target/release/subs-rs-gui "{{bin}}/subs-rs-gui-geek"

# Build a self-contained Linux AppImage (requires release binaries)
appimage:
    ./packaging/linux/build-appimage.sh

# Build a single-file Linux Flatpak bundle (requires flatpak, flatpak-builder, and release binaries)
flatpak:
    ./packaging/flatpak/build-flatpak.sh

# Check ffmpeg and Dolby Digital Plus (eac3) support
check-ffmpeg:
    #!/usr/bin/env bash
    if ! command -v ffmpeg >/dev/null 2>&1; then
        echo "!! ffmpeg not found (needed for diarization)"
        [[ "$(uname -s)" == "Darwin" ]] && echo "   brew install ffmpeg"
        [[ -e /run/ostree-booted ]] && echo "   rpm-ostree install ffmpeg-free libavcodec-freeworld && systemctl reboot"
        command -v apt >/dev/null 2>&1 && echo "   sudo apt install ffmpeg"
    elif ! ffmpeg -decoders 2>/dev/null | grep -qw eac3; then
        echo "!! ffmpeg lacks the 'eac3' decoder."
        [[ -e /run/ostree-booted ]] \
            && echo "   rpm-ostree install libavcodec-freeworld && systemctl reboot" \
            || echo "   Fedora: sudo dnf install libavcodec-freeworld (RPM Fusion Free)"
    fi
