//! Runtime checks for external tools, with install steps for the user's OS.

use std::process::{Command, Stdio};

/// What `ffmpeg -decoders` showed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FfmpegStatus {
    Missing,
    NoEac3,
    Ok,
}

/// Check that `ffmpeg` runs and has the `eac3` (Dolby Digital Plus) decoder that many films use.
pub fn check_ffmpeg() -> FfmpegStatus {
    let out = Command::new("ffmpeg")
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
}
