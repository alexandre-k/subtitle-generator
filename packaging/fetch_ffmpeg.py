#!/usr/bin/env python3
"""Fetch the static ffmpeg binary from PyPI's imageio-ffmpeg wheel (SHA-256 verified)."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import stat
import tempfile
import urllib.request
import zipfile

PACKAGE = "imageio-ffmpeg"
VERSION = "0.8.2"


def wheel_matches(filename: str, target_os: str, target_arch: str) -> bool:
    if not filename.endswith(".whl"):
        return False
    tag = filename[:-4].rsplit("-", 1)[-1]
    parts = tag.split(".")
    if target_os == "linux" and target_arch in ("x86_64", "amd64"):
        return any("manylinux" in p and ("x86_64" in p or "amd64" in p) for p in parts)
    if target_os == "linux" and target_arch in ("aarch64", "arm64"):
        return any("manylinux" in p and ("aarch64" in p or "arm64" in p) for p in parts)
    if target_os == "darwin" and target_arch in ("arm64", "aarch64"):
        return any("macosx" in p and ("arm64" in p or "universal2" in p) for p in parts)
    if target_os == "darwin" and target_arch in ("x86_64", "amd64"):
        return any("macosx" in p and ("x86_64" in p or "universal2" in p) for p in parts)
    if target_os == "windows" and target_arch in ("x86_64", "amd64"):
        return any(p in ("win_amd64", "win64") for p in parts)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download static ffmpeg from imageio-ffmpeg.")
    parser.add_argument("dest", help="Destination binary path")
    parser.add_argument("--os", dest="target_os", default=platform.system().lower())
    parser.add_argument("--arch", dest="target_arch", default=platform.machine().lower())
    args = parser.parse_args()

    meta_url = f"https://pypi.org/pypi/{PACKAGE}/{VERSION}/json"
    with urllib.request.urlopen(meta_url, timeout=60) as resp:
        meta = json.load(resp)

    entry = next(
        (u for u in meta.get("urls", []) if wheel_matches(u.get("filename", ""), args.target_os, args.target_arch)),
        None,
    )
    if entry is None:
        raise SystemExit(f"No matching {PACKAGE}=={VERSION} wheel for {args.target_os}/{args.target_arch}")

    url = entry["url"]
    expected_sha256 = entry["digests"]["sha256"]

    os.makedirs(os.path.dirname(os.path.abspath(args.dest)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        whl_path = os.path.join(tmp, entry["filename"])
        print(f"Downloading {entry['filename']} ...")
        urllib.request.urlretrieve(url, whl_path)
        actual = hashlib.sha256(open(whl_path, "rb").read()).hexdigest()
        if actual != expected_sha256:
            raise SystemExit(f"SHA-256 mismatch: expected {expected_sha256}, got {actual}")

        with zipfile.ZipFile(whl_path) as zf:
            member = next(
                (n for n in zf.namelist() if "/binaries/" in n and os.path.basename(n).startswith("ffmpeg-")),
                None,
            )
            if member is None:
                raise SystemExit("ffmpeg binary not found inside wheel")
            tmp_out = args.dest + ".part"
            with zf.open(member) as src, open(tmp_out, "wb") as dst:
                shutil.copyfileobj(src, dst)
            os.chmod(tmp_out, os.stat(tmp_out).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            os.replace(tmp_out, args.dest)
    print(f"Saved static ffmpeg to {args.dest}")


if __name__ == "__main__":
    main()
