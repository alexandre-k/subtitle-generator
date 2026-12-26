//! Runtime checks for external tools, with install steps for the user's OS, and the `ffmpeg`
//! subs-rs uses: the system one when it can decode `eac3`, else a static build it downloads once
//! (see `tools.rs`).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// What `ffmpeg -decoders` showed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FfmpegStatus {
    Missing,
    NoEac3,
    Ok,
}

/// Check that the `ffmpeg` at `program` runs and has the `eac3` (Dolby Digital Plus) decoder that
/// many films use.
pub fn check_ffmpeg_at(program: &Path) -> FfmpegStatus {
    let out = Command::new(program)
        .args(["-hide_banner", "-decoders"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output();
    match out {
        Ok(o) if o.status.success() => {
            if decoders_have_eac3(&String::from_utf8_lossy(&o.stdout)) {
                FfmpegStatus::Ok
            } else {
                FfmpegStatus::NoEac3
            }
        }
        _ => FfmpegStatus::Missing,
    }
}

/// The `ffmpeg` every step of this run uses (Whisper's audio decoding and diarization), resolved
/// once: see `resolve_ffmpeg_with`.
pub fn resolve_ffmpeg(offline: bool) -> Result<PathBuf, String> {
    static RESOLVED: OnceLock<Result<PathBuf, String>> = OnceLock::new();
    RESOLVED
        .get_or_init(|| {
            if let Some(p) = std::env::var_os("SUBS_RS_FFMPEG").filter(|p| !p.is_empty()) {
                return Ok(PathBuf::from(p));
            }
            let offline = offline || crate::tools::offline_env();
            let system_or_bundled = crate::tools::find_on_path("ffmpeg").or_else(|| {
                std::env::current_exe()
                    .ok()
                    .and_then(|p| p.parent().map(|d| d.join(crate::tools::exe_name("ffmpeg"))))
                    .filter(|p| p.is_file())
            });
            resolve_ffmpeg_with(
                system_or_bundled,
                &crate::tools::cached_path(&crate::tools::FFMPEG),
                offline,
                detect_platform(),
                |dest| crate::tools::fetch(&crate::tools::FFMPEG, dest),
            )
        })
        .clone()
}

/// Pick `ffmpeg`: the system one (`system`, from `PATH`) when it decodes `eac3`, else the
/// downloaded static build at `cached`, fetched with `download` when it is missing (never with
/// `offline`). Falls back to a system `ffmpeg` without `eac3`, with a warning, when the download is
/// not possible; with no `ffmpeg` at all the error gives the install steps for `platform`.
pub fn resolve_ffmpeg_with(
    system: Option<PathBuf>,
    cached: &Path,
    offline: bool,
    platform: Platform,
    download: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<PathBuf, String> {
    let system_status = system.as_deref().map(check_ffmpeg_at);
    if system_status == Some(FfmpegStatus::Ok) {
        return Ok(system.unwrap());
    }
    if crate::models::is_present(cached) && check_ffmpeg_at(cached) == FfmpegStatus::Ok {
        return Ok(cached.to_path_buf());
    }
    let usable_system = system.filter(|_| system_status == Some(FfmpegStatus::NoEac3));
    let fallback = |why: String| -> Result<PathBuf, String> {
        match &usable_system {
            Some(p) => {
                eprintln!(
                    "subs-rs: warning: {why}; using {} without the eac3 decoder (Dolby Digital Plus \
                     tracks will fail). {}",
                    p.display(),
                    ffmpeg_install_hint(platform, true)
                );
                Ok(p.clone())
            }
            None => Err(format!("{why}. {}", ffmpeg_install_hint(platform, false))),
        }
    };
    if offline {
        return fallback(format!(
            "no ffmpeg with the eac3 decoder found and --offline is set (it would be downloaded \
             to {})",
            cached.display()
        ));
    }
    if usable_system.is_some() {
        eprintln!(
            "The system ffmpeg has no eac3 (Dolby Digital Plus) decoder; downloading a static \
             ffmpeg with full codecs (one time) ..."
        );
    } else {
        eprintln!("ffmpeg not found; downloading a static ffmpeg with full codecs (one time) ...");
    }
    match download(cached) {
        Ok(()) => match check_ffmpeg_at(cached) {
            FfmpegStatus::Ok => Ok(cached.to_path_buf()),
            FfmpegStatus::NoEac3 if usable_system.is_none() => {
                eprintln!("subs-rs: warning: the downloaded ffmpeg has no eac3 decoder");
                Ok(cached.to_path_buf())
            }
            _ => fallback(format!(
                "the downloaded ffmpeg at {} does not run",
                cached.display()
            )),
        },
        Err(e) => fallback(format!("could not download ffmpeg: {e}")),
    }
}

/// True when a `ffmpeg -decoders` listing has a decoder named exactly `eac3`.
pub fn decoders_have_eac3(listing: &str) -> bool {
    listing
        .lines()
        .any(|l| l.split_whitespace().nth(1) == Some("eac3"))
}

/// Which Linux family the install hint is for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Platform {
    FedoraAtomic,
    Fedora,
    Debian,
    Arch,
    OtherLinux,
    MacOs,
    Windows,
    Other,
}

/// Detect the platform: `/run/ostree-booted` marks Fedora Atomic (Silverblue, Kinoite, Sway Atomic),
/// otherwise `/etc/os-release` `ID` / `ID_LIKE` decides.
pub fn detect_platform() -> Platform {
    if cfg!(target_os = "macos") {
        return Platform::MacOs;
    }
    if cfg!(target_os = "windows") {
        return Platform::Windows;
    }
    if !cfg!(target_os = "linux") {
        return Platform::Other;
    }
    let os_release = std::fs::read_to_string("/etc/os-release").unwrap_or_default();
    linux_platform(
        &os_release,
        std::path::Path::new("/run/ostree-booted").exists(),
    )
}

pub fn linux_platform(os_release: &str, ostree_booted: bool) -> Platform {
    let field = |key: &str| -> String {
        os_release
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{key}=")))
            .unwrap_or_default()
            .trim_matches('"')
            .to_ascii_lowercase()
    };
    let ids = format!("{} {}", field("ID"), field("ID_LIKE"));
    let has = |name: &str| ids.split_whitespace().any(|t| t == name);
    if has("fedora") {
        if ostree_booted {
            Platform::FedoraAtomic
        } else {
            Platform::Fedora
        }
    } else if has("debian") || has("ubuntu") {
        Platform::Debian
    } else if has("arch") {
        Platform::Arch
    } else {
        Platform::OtherLinux
    }
}

/// Install steps for a missing `ffmpeg` (`missing_eac3 = false`) or one without `eac3`.
pub fn ffmpeg_install_hint(platform: Platform, missing_eac3: bool) -> String {
    let fusion = "sudo dnf install https://mirrors.rpmfusion.org/free/fedora/rpmfusion-free-release-$(rpm -E %fedora).noarch.rpm";
    let lines: Vec<String> = match (platform, missing_eac3) {
        (Platform::FedoraAtomic, false) => {
            vec!["rpm-ostree install ffmpeg-free libavcodec-freeworld && systemctl reboot".into()]
        }
        (Platform::FedoraAtomic, true) => {
            vec!["rpm-ostree install libavcodec-freeworld && systemctl reboot".into()]
        }
        (Platform::Fedora, false) => vec![
            fusion.into(),
            "sudo dnf install ffmpeg-free libavcodec-freeworld".into(),
        ],
        (Platform::Fedora, true) => vec![
            fusion.into(),
            "sudo dnf install libavcodec-freeworld".into(),
        ],
        (Platform::Debian, _) => vec!["sudo apt install ffmpeg".into()],
        (Platform::Arch, _) => vec!["sudo pacman -S ffmpeg".into()],
        (Platform::MacOs, _) => vec!["brew install ffmpeg".into()],
        (Platform::Windows, _) => {
            vec!["winget install Gyan.FFmpeg   (then open a new terminal)".into()]
        }
        (Platform::OtherLinux | Platform::Other, _) => {
            vec!["install ffmpeg (with the eac3 decoder) from your package manager or https://ffmpeg.org/download.html".into()]
        }
    };
    let head = if missing_eac3 {
        "ffmpeg lacks the 'eac3' (Dolby Digital Plus) decoder that many films use. To add it:"
    } else {
        "ffmpeg was not found. To install it:"
    };
    let mut out = String::from(head);
    for l in lines {
        out.push_str("\n    ");
        out.push_str(&l);
    }
    if matches!(platform, Platform::FedoraAtomic | Platform::Fedora) {
        out.push_str(
            "\n  (also run the dnf commands inside any toolbox/distrobox where subs-rs runs)",
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eac3_detection_matches_decoder_name_only() {
        let listing = " A....D aac                  AAC (Advanced Audio Coding)\n A....D eac3                 ATSC A/52 E-AC-3\n";
        assert!(decoders_have_eac3(listing));
        let without = " A....D ac3                  ATSC A/52A (AC-3)\n A....D ac3_fixed  ... eac3 mentioned\n";
        assert!(!decoders_have_eac3(without));
    }

    #[test]
    fn linux_platforms_and_hints() {
        let fedora = "NAME=\"Fedora Linux\"\nID=fedora\nVERSION_ID=43\n";
        assert_eq!(linux_platform(fedora, true), Platform::FedoraAtomic);
        assert_eq!(linux_platform(fedora, false), Platform::Fedora);
        assert_eq!(
            linux_platform("ID=ubuntu\nID_LIKE=debian\n", false),
            Platform::Debian
        );
        assert_eq!(
            linux_platform("ID=pop\nID_LIKE=\"ubuntu debian\"\n", false),
            Platform::Debian
        );
        assert_eq!(
            linux_platform("ID=endeavouros\nID_LIKE=arch\n", false),
            Platform::Arch
        );
        assert_eq!(linux_platform("ID=nixos\n", false), Platform::OtherLinux);

        assert!(ffmpeg_install_hint(Platform::FedoraAtomic, true)
            .contains("rpm-ostree install libavcodec-freeworld"));
        assert!(ffmpeg_install_hint(Platform::Fedora, true).contains("rpmfusion-free-release"));
        assert!(ffmpeg_install_hint(Platform::Debian, false).contains("sudo apt install ffmpeg"));
        assert!(ffmpeg_install_hint(Platform::MacOs, false).contains("brew install ffmpeg"));
        assert!(
            ffmpeg_install_hint(Platform::Windows, false).contains("winget install Gyan.FFmpeg")
        );
        assert!(ffmpeg_install_hint(Platform::Windows, false).starts_with("ffmpeg was not found"));
    }

    /// A stand-in `ffmpeg` script whose `-decoders` listing has `eac3` or not.
    #[cfg(unix)]
    fn fake_ffmpeg(path: &Path, with_eac3: bool) {
        use std::os::unix::fs::PermissionsExt;
        let decoders = if with_eac3 {
            " A....D ac3   ATSC A/52A (AC-3)\n A....D eac3  ATSC A/52B (AC-3, E-AC-3)"
        } else {
            " A....D ac3   ATSC A/52A (AC-3)"
        };
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, format!("#!/bin/sh\nprintf '%b\\n' '{decoders}'\n")).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn ffmpeg_resolution_prefers_system_with_eac3_else_downloads() {
        let dir = std::env::temp_dir().join(format!("subs-rs-ffmpeg-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let good = dir.join("sys-good/ffmpeg");
        let free = dir.join("sys-free/ffmpeg");
        fake_ffmpeg(&good, true);
        fake_ffmpeg(&free, false);
        assert_eq!(check_ffmpeg_at(&good), FfmpegStatus::Ok);
        assert_eq!(check_ffmpeg_at(&free), FfmpegStatus::NoEac3);
        assert_eq!(check_ffmpeg_at(&dir.join("none")), FfmpegStatus::Missing);
        let never = |_: &Path| -> Result<(), String> { panic!("must not download") };
        let p = Platform::Fedora;

        // System ffmpeg with eac3: used as is, no download.
        let cached = dir.join("cache/ffmpeg");
        let got = resolve_ffmpeg_with(Some(good.clone()), &cached, false, p, never).unwrap();
        assert_eq!(got, good);

        // System ffmpeg without eac3 (Fedora's ffmpeg-free): the static build is fetched.
        let mut fetched = false;
        let got = resolve_ffmpeg_with(Some(free.clone()), &cached, false, p, |dest| {
            fetched = true;
            fake_ffmpeg(dest, true);
            Ok(())
        })
        .unwrap();
        assert!(fetched);
        assert_eq!(got, cached);
        // Next run: the cached copy is used, even offline.
        let got = resolve_ffmpeg_with(Some(free.clone()), &cached, true, p, never).unwrap();
        assert_eq!(got, cached);

        // Offline with no cached copy: a system ffmpeg without eac3 still works (with a warning)...
        let empty = dir.join("cache2/ffmpeg");
        let got = resolve_ffmpeg_with(Some(free.clone()), &empty, true, p, never).unwrap();
        assert_eq!(got, free);
        // ...and with no ffmpeg at all it fails with the install steps.
        let err = resolve_ffmpeg_with(None, &empty, true, p, never).unwrap_err();
        assert!(err.contains("--offline"), "{err}");
        assert!(
            err.contains("sudo dnf install ffmpeg-free libavcodec-freeworld"),
            "{err}"
        );

        // A failed download falls back to the install steps too.
        let err = resolve_ffmpeg_with(None, &empty, false, Platform::Debian, |_| {
            Err("network down".into())
        })
        .unwrap_err();
        assert!(err.contains("network down") && err.contains("sudo apt install ffmpeg"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
