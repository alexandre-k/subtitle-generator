//! Portable helper programs fetched on first use: a static `ffmpeg` with full codecs and `uv`
//! (which installs Python and the diarization venvs). Nothing has to be installed beforehand.
//!
//! Both come as official wheels from PyPI, which publishes a SHA-256 for every file and works the
//! same way on Linux, macOS and Windows: `imageio-ffmpeg` (static FFmpeg builds, including the
//! `eac3` decoder) and `uv` (Astral's standalone binary). The wheel is downloaded to `.part` and
//! checked against PyPI's SHA-256, the one program is unpacked to `<name>.part`, made executable
//! and renamed into `tools_dir()`. `<name>.lock` keeps two runs from fetching the same tool.

use std::io::Read;
use std::path::{Path, PathBuf};

/// A program shipped inside a PyPI wheel.
pub struct WheelTool {
    /// Program name without extension (`ffmpeg`, `uv`).
    pub name: &'static str,
    pub package: &'static str,
    /// Pinned version, so every install gets the same build.
    pub version: &'static str,
    /// Picks the program's entry inside the wheel (a zip file).
    pub member: fn(&str) -> bool,
}

pub const FFMPEG: WheelTool = WheelTool {
    name: "ffmpeg",
    package: "imageio-ffmpeg",
    version: "0.8.2",
    member: |entry| {
        entry
            .rsplit('/')
            .next()
            .is_some_and(|f| f.starts_with("ffmpeg-"))
            && entry.contains("/binaries/")
    },
};

pub const UV: WheelTool = WheelTool {
    name: "uv",
    package: "uv",
    version: "0.14.0",
    member: |entry| entry.ends_with("/scripts/uv") || entry.ends_with("/scripts/uv.exe"),
};

/// Folder for downloaded programs: `$SUBS_RS_TOOLS_DIR`, else the OS cache folder +
/// `subs-rs/bin` (`~/.cache` on Linux, `~/Library/Caches` on macOS, `%LOCALAPPDATA%` on Windows).
pub fn tools_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("SUBS_RS_TOOLS_DIR").filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("subs-rs")
        .join("bin")
}

/// `name` with the platform's executable extension (`.exe` on Windows).
pub fn exe_name(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// Where a downloaded copy of `tool` lives.
pub fn cached_path(tool: &WheelTool) -> PathBuf {
    tools_dir().join(exe_name(tool.name))
}

/// Find `name` (with `.exe` on Windows) in the folders of `PATH`.
pub fn find_on_path(name: &str) -> Option<PathBuf> {
    let file = exe_name(name);
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(&file))
        .find(|p| p.is_file())
}

/// Download environment variable `SUBS_RS_OFFLINE=1` means the same as `--offline`.
pub fn offline_env() -> bool {
    std::env::var_os("SUBS_RS_OFFLINE").is_some_and(|v| !v.is_empty() && v != "0")
}

/// True when a wheel file name is built for this OS and CPU (`os`/`arch` as in
/// `std::env::consts`).
pub fn wheel_fits(filename: &str, os: &str, arch: &str) -> bool {
    let Some(tag) = filename
        .strip_suffix(".whl")
        .and_then(|f| f.rsplit('-').next())
    else {
        return false;
    };
    let tags: Vec<&str> = tag.split('.').collect();
    let any = |pred: &dyn Fn(&str) -> bool| tags.iter().any(|t| pred(t));
    match (os, arch) {
        ("linux", "x86_64") => any(&|t| t.starts_with("manylinux") && t.ends_with("_x86_64")),
        ("linux", "aarch64") => any(&|t| t.starts_with("manylinux") && t.ends_with("_aarch64")),
        ("macos", "x86_64") => any(&|t| t.starts_with("macosx") && t.ends_with("_x86_64")),
        ("macos", "aarch64") => any(&|t| t.starts_with("macosx") && t.ends_with("_arm64")),
        ("windows", "x86_64") => any(&|t| t == "win_amd64"),
        ("windows", "aarch64") => any(&|t| t == "win_arm64"),
        _ => false,
    }
}

/// Pick this platform's wheel from PyPI's JSON for one release: `(url, sha256, filename)`.
fn pick_wheel(json: &serde_json::Value, os: &str, arch: &str) -> Option<(String, String, String)> {
    json.get("urls")?.as_array()?.iter().find_map(|f| {
        let name = f.get("filename")?.as_str()?;
        if !wheel_fits(name, os, arch) {
            return None;
        }
        let url = f.get("url")?.as_str()?;
        let sha = f.get("digests")?.get("sha256")?.as_str()?;
        Some((url.to_string(), sha.to_string(), name.to_string()))
    })
}

fn pypi_base() -> String {
    std::env::var("SUBS_RS_PYPI_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "https://pypi.org".into())
        .trim_end_matches('/')
        .to_string()
}

/// Download `tool` into `dest` unless it is already there. Safe to call from several processes at
/// once: the second waits on the lock and then finds the file in place.
pub fn fetch(tool: &WheelTool, dest: &Path) -> Result<(), String> {
    let label = exe_name(tool.name);
    let _lock = crate::models::lock_for(dest, &format!("another download of {label}"))?;
    if crate::models::is_present(dest) {
        return Ok(());
    }
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let index = format!(
        "{}/pypi/{}/{}/json",
        pypi_base(),
        tool.package,
        tool.version
    );
    let json: serde_json::Value = crate::models::http_client()?
        .get(&index)
        .send()
        .and_then(|r| r.error_for_status())
        .and_then(|r| r.json())
        .map_err(|e| format!("could not read {index}: {e}"))?;
    let (url, sha, wheel_name) = pick_wheel(&json, os, arch).ok_or_else(|| {
        format!(
            "{} {} has no build for {os}/{arch}",
            tool.package, tool.version
        )
    })?;

    let dir = dest
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let wheel_part = dir.join(format!("{wheel_name}.part"));
    let exe_part = dir.join(format!("{label}.part"));
    let result = crate::models::download_to_part(&url, &wheel_part, &wheel_name, Some(&sha))
        .and_then(|()| extract_member(&wheel_part, tool.member, &exe_part))
        .and_then(|()| make_executable(&exe_part))
        .and_then(|()| {
            std::fs::rename(&exe_part, dest)
                .map_err(|e| format!("could not move {} into place: {e}", exe_part.display()))
        });
    let _ = std::fs::remove_file(&wheel_part);
    if result.is_err() {
        let _ = std::fs::remove_file(&exe_part);
    } else {
        eprintln!("  Installed {label} into {}", dir.display());
    }
    result
}

/// Copy the zip entry chosen by `member` out of `zip_path` into `out`.
fn extract_member(zip_path: &Path, member: fn(&str) -> bool, out: &Path) -> Result<(), String> {
    let file = std::fs::File::open(zip_path)
        .map_err(|e| format!("could not open {}: {e}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("{} is not a zip: {e}", zip_path.display()))?;
    let name = archive
        .file_names()
        .filter_map(|n| n.ok())
        .find(|n| member(n))
        .map(|n| n.into_owned())
        .ok_or_else(|| format!("{} does not contain the program", zip_path.display()))?;
    let mut entry = archive
        .by_name(&name)
        .map_err(|e| format!("could not read {name}: {e}"))?;
    let mut dst = std::fs::File::create(out)
        .map_err(|e| format!("could not create {}: {e}", out.display()))?;
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = entry
            .read(&mut buf)
            .map_err(|e| format!("could not unpack {name}: {e}"))?;
        if n == 0 {
            break;
        }
        std::io::Write::write_all(&mut dst, &buf[..n])
            .map_err(|e| format!("could not write {}: {e}", out.display()))?;
    }
    dst.sync_all()
        .map_err(|e| format!("could not flush {}: {e}", out.display()))
}

#[cfg(unix)]
fn make_executable(path: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755))
        .map_err(|e| format!("could not make {} executable: {e}", path.display()))
}

#[cfg(not(unix))]
fn make_executable(_path: &Path) -> Result<(), String> {
    Ok(())
}

/// Path to `uv`: `$SUBS_RS_UV`, `uv` on `PATH`, the cached copy, or a fresh download (unless
/// `offline`).
pub fn resolve_uv(offline: bool) -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("SUBS_RS_UV").filter(|p| !p.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    resolve_uv_with(find_on_path("uv"), &cached_path(&UV), offline, |dest| {
        eprintln!("uv not found; downloading it (one time) ...");
        fetch(&UV, dest)
    })
}

fn resolve_uv_with(
    system: Option<PathBuf>,
    cached: &Path,
    offline: bool,
    download: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<PathBuf, String> {
    if let Some(p) = system {
        return Ok(p);
    }
    if crate::models::is_present(cached) {
        return Ok(cached.to_path_buf());
    }
    if offline {
        return Err(format!(
            "uv is not installed and --offline is set (it would be downloaded to {})",
            cached.display()
        ));
    }
    download(cached)?;
    Ok(cached.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wheels_match_os_and_cpu() {
        let uv_linux = "uv-0.14.0-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl";
        assert!(wheel_fits(uv_linux, "linux", "x86_64"));
        assert!(!wheel_fits(uv_linux, "linux", "aarch64"));
        assert!(!wheel_fits(
            "uv-0.14.0-py3-none-musllinux_1_1_x86_64.whl",
            "linux",
            "x86_64"
        ));
        assert!(wheel_fits(
            "imageio_ffmpeg-0.8.2-py3-none-macosx_12_0_arm64.whl",
            "macos",
            "aarch64"
        ));
        assert!(wheel_fits(
            "uv-0.14.0-py3-none-win_amd64.whl",
            "windows",
            "x86_64"
        ));
        assert!(!wheel_fits(
            "uv-0.14.0-py3-none-win32.whl",
            "windows",
            "x86_64"
        ));
        assert!(!wheel_fits("uv-0.14.0.tar.gz", "linux", "x86_64"));
    }

    #[test]
    fn members_pick_the_program() {
        assert!((FFMPEG.member)(
            "imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
        ));
        assert!((FFMPEG.member)(
            "imageio_ffmpeg/binaries/ffmpeg-win-x86_64-v9.0.2.exe"
        ));
        assert!(!(FFMPEG.member)("imageio_ffmpeg/binaries/README.md"));
        assert!((UV.member)("uv-0.14.0.data/scripts/uv"));
        assert!((UV.member)("uv-0.14.0.data/scripts/uv.exe"));
        assert!(!(UV.member)("uv-0.14.0.data/scripts/uvx"));
    }

    #[test]
    fn uv_path_prefers_path_then_cache_and_respects_offline() {
        let dir = std::env::temp_dir().join(format!("subs-rs-uv-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cached = dir.join(exe_name("uv"));
        let never = |_: &Path| -> Result<(), String> { panic!("must not download") };

        let system = PathBuf::from("/usr/bin/uv");
        assert_eq!(
            resolve_uv_with(Some(system.clone()), &cached, false, never).unwrap(),
            system
        );
        let err = resolve_uv_with(None, &cached, true, never).unwrap_err();
        assert!(err.contains("--offline"), "{err}");

        let got = resolve_uv_with(None, &cached, false, |dest| {
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
            std::fs::write(dest, b"#!/bin/sh\n").map_err(|e| e.to_string())
        })
        .unwrap();
        assert_eq!(got, cached);
        // Now cached: found even offline, without downloading.
        assert_eq!(resolve_uv_with(None, &cached, true, never).unwrap(), cached);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tool_lock_serializes_two_fetchers() {
        let dir = std::env::temp_dir().join(format!("subs-rs-lock-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let target = dir.join(exe_name("uv"));
        let held = crate::models::lock_for(&target, "test").unwrap();
        assert!(dir.join(format!("{}.lock", exe_name("uv"))).is_file());
        let (tx, rx) = std::sync::mpsc::channel();
        let t2 = target.clone();
        let waiter = std::thread::spawn(move || {
            let _l = crate::models::lock_for(&t2, "test").unwrap();
            tx.send(()).unwrap();
        });
        // While the first lock is held, the second caller waits.
        assert!(rx
            .recv_timeout(std::time::Duration::from_millis(300))
            .is_err());
        drop(held);
        rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
        waiter.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fetch_unpacks_a_checked_wheel_from_a_local_index() {
        use sha2::Digest;
        let dir = std::env::temp_dir().join(format!("subs-rs-fetch-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // A tiny wheel holding `pkg-1.0.data/scripts/uv`.
        let mut zbuf = std::io::Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut zbuf);
            zw.start_file::<_, ()>(
                "pkg-1.0.data/scripts/uv",
                zip::write::FileOptions::default(),
            )
            .unwrap();
            std::io::Write::write_all(&mut zw, b"uv-binary").unwrap();
            zw.finish().unwrap();
        }
        let wheel = zbuf.into_inner();
        let sha: String = sha2::Sha256::digest(&wheel)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let wheel_url = crate::models::tests::serve("200 OK", wheel, 1);
        let tag = match (std::env::consts::OS, std::env::consts::ARCH) {
            ("linux", "x86_64") => "manylinux2014_x86_64",
            ("linux", "aarch64") => "manylinux2014_aarch64",
            ("macos", "x86_64") => "macosx_10_12_x86_64",
            ("macos", "aarch64") => "macosx_11_0_arm64",
            ("windows", "x86_64") => "win_amd64",
            _ => return, // no wheel tag for this test host
        };
        let index = serde_json::json!({"urls": [{
            "filename": format!("uv-1.0-py3-none-{tag}.whl"),
            "url": format!("{wheel_url}/uv.whl"),
            "digests": {"sha256": sha},
        }]});
        let index_url = crate::models::tests::serve("200 OK", index.to_string().into_bytes(), 1);
        std::env::set_var("SUBS_RS_PYPI_URL", &index_url);
        let dest = dir.join(exe_name("uv"));
        fetch(&UV, &dest).unwrap();
        std::env::remove_var("SUBS_RS_PYPI_URL");
        assert_eq!(std::fs::read(&dest).unwrap(), b"uv-binary");
        assert!(std::fs::read_dir(&dir).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".part")));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&dest).unwrap().permissions().mode();
            assert_eq!(mode & 0o111, 0o111);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
