if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg not found. Install with: winget install Gyan.FFmpeg"
}

cargo build --release --manifest-path Cargo.toml          # or --features cuda if CUDA Toolkit is installed
cargo build --release --manifest-path gui\Cargo.toml
Copy-Item gui\target\release\subs-rs-gui.exe "$env:USERPROFILE\.cargo\bin\subs-rs-gui.exe" -Force

cargo build --release --manifest-path gui\Cargo.toml --features geek
Copy-Item gui\target\release\subs-rs-gui.exe "$env:USERPROFILE\.cargo\bin\subs-rs-gui-geek.exe" -Force
