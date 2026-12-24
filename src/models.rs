//! Model files: where they live (per-OS cache folder) and fetching missing ones on first use.
//!
//! Whisper and Silero VAD `ggml-*.bin` files are downloaded in pure Rust (no `curl`, so this also
//! works on Windows) to `<file>.part` and renamed into place only once complete, so an interrupted
//! download never leaves a truncated model behind. A `<file>.lock` file lock keeps two processes
//! (for example two GUI jobs) from downloading the same file at the same time.

use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const WHISPER_MODEL: &str = "ggml-large-v3-turbo-q5_0.bin";
pub const VAD_MODEL: &str = "ggml-silero-v6.2.0.bin";

const WHISPER_REPO: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main";
const VAD_REPO: &str = "https://huggingface.co/ggml-org/whisper-vad/resolve/main";

/// Folders searched for model files, in order: the OS cache folder (`~/.cache` on Linux,
/// `~/Library/Caches` on macOS, `%LOCALAPPDATA%` on Windows) + `whisper-cpp`, then the legacy
/// `~/.cache/whisper-cpp` used by earlier versions. New downloads go to the first one.
pub fn model_dirs() -> Vec<PathBuf> {
    let mut dirs_out: Vec<PathBuf> = Vec::new();
    if let Some(cache) = dirs::cache_dir() {
        dirs_out.push(cache.join("whisper-cpp"));
    }
    if let Some(home) = dirs::home_dir() {
        let legacy = home.join(".cache").join("whisper-cpp");
        if !dirs_out.contains(&legacy) {
            dirs_out.push(legacy);
        }
    }
    if dirs_out.is_empty() {
        dirs_out.push(std::env::temp_dir().join("whisper-cpp"));
    }
    dirs_out
}

/// Path of a model file by name: an existing non-empty copy in any of `model_dirs()`, else where
/// a download would put it.
pub fn default_model_path(name: &str) -> PathBuf {
    let dirs_list = model_dirs();
    dirs_list
        .iter()
        .map(|d| d.join(name))
        .find(|p| is_present(p))
        .unwrap_or_else(|| dirs_list[0].join(name))
}

/// True when `path` is a non-empty file.
pub fn is_present(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

/// Download URL for a known whisper.cpp model file name: `ggml-silero-*.bin` from
/// `ggml-org/whisper-vad`, any other `ggml-*.bin` from `ggerganov/whisper.cpp`.
pub fn known_model_url(file_name: &str) -> Option<String> {
    let valid = file_name.starts_with("ggml-")
        && file_name.ends_with(".bin")
        && file_name.len() > "ggml-.bin".len()
        && file_name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    if !valid {
        return None;
    }
    let repo = if file_name.starts_with("ggml-silero-") {
        VAD_REPO
    } else {
        WHISPER_REPO
    };
    Some(format!("{repo}/{file_name}"))
}

/// Make sure the model at `path` exists, downloading it when it is missing or empty and its file
/// name is a known whisper.cpp model. Returns `Ok(true)` when it downloaded the file.
/// With `offline`, a missing model is an error instead of a download.
pub fn ensure_model(path: &Path, offline: bool) -> Result<bool, String> {
    if is_present(path) {
        return Ok(false);
    }
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let Some(url) = known_model_url(&name) else {
        return Err(format!(
            "model not found: {} (not a known whisper.cpp file name, so it cannot be downloaded)",
            path.display()
        ));
    };
    if offline {
        return Err(format!(
            "model not found: {} (--offline: not downloading {url})",
            path.display()
        ));
    }
    download_file(&url, path).map(|()| true)
}

/// Download `url` to `dest` atomically (`<dest>.part`, then rename), printing progress to stderr.
/// Another process downloading the same file is waited for through `<dest>.lock`.
pub fn download_file(url: &str, dest: &Path) -> Result<(), String> {
    let dir = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into());

    let lock_path = dir.join(format!("{name}.lock"));
    let lock = File::create(&lock_path)
        .map_err(|e| format!("could not create {}: {e}", lock_path.display()))?;
    if lock.try_lock().is_err() {
        eprintln!("Waiting for another download of {name} to finish ...");
        lock.lock()
            .map_err(|e| format!("could not lock {}: {e}", lock_path.display()))?;
    }
    if is_present(dest) {
        return Ok(()); // the other process finished it
    }

    let part = dir.join(format!("{name}.part"));
    let result = download_to_part(url, &part, &name).and_then(|()| {
        std::fs::rename(&part, dest)
            .map_err(|e| format!("could not move {} into place: {e}", part.display()))
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    drop(lock);
    let _ = std::fs::remove_file(&lock_path);
    result
}

fn download_to_part(url: &str, part: &Path, name: &str) -> Result<(), String> {
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(None::<Duration>) // large models: no overall deadline, only a connect timeout
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| format!("could not download {url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("could not download {url}: HTTP {}", resp.status()));
    }
    let total = resp.content_length().filter(|&t| t > 0);
    match total {
        Some(t) => eprintln!("Downloading {name} ({}) from {url} ...", fmt_mb(t)),
        None => eprintln!("Downloading {name} from {url} ..."),
    }

    let mut file =
        File::create(part).map_err(|e| format!("could not create {}: {e}", part.display()))?;
    let t0 = Instant::now();
    let mut buf = vec![0u8; 256 * 1024];
    let mut done = 0u64;
    let mut progress = Progress::default();
    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("download of {name} interrupted: {e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])
            .map_err(|e| format!("could not write {}: {e}", part.display()))?;
        done += n as u64;
        if let Some(line) = progress.line(done, total) {
            eprintln!("{line}");
        }
    }
    if let Some(t) = total {
        if done != t {
            return Err(format!(
                "download of {name} incomplete: got {} of {}",
                fmt_mb(done),
                fmt_mb(t)
            ));
        }
    }
    file.sync_all()
        .map_err(|e| format!("could not flush {}: {e}", part.display()))?;
    eprintln!(
        "  Downloaded {name} ({}) in {}",
        fmt_mb(done),
        crate::fmt_dur(t0.elapsed().as_secs_f64())
    );
    Ok(())
}

fn fmt_mb(bytes: u64) -> String {
    format!("{:.1} MB", bytes as f64 / 1_000_000.0)
}

/// Throttles progress lines: every 5% with a known size, every 25 MB otherwise. Each update is a
/// full line (no `\r`) starting with `Download`, so the GUI log shows it as it arrives and does not
/// mistake it for Whisper's own `NN%` progress.
#[derive(Default)]
struct Progress {
    last_pct: Option<u64>,
    last_bytes: u64,
}

impl Progress {
    fn line(&mut self, done: u64, total: Option<u64>) -> Option<String> {
        match total {
            Some(t) => {
                let pct = (done.saturating_mul(100) / t).min(100);
                let step = pct / 5 * 5;
                if self.last_pct.is_some_and(|p| p >= step) || (step == 0 && done < t) {
                    return None;
                }
                self.last_pct = Some(step);
                Some(format!(
                    "  Download {step:3}%  ({} / {})",
                    fmt_mb(done),
                    fmt_mb(t)
                ))
            }
            None => {
                if done < self.last_bytes + 25_000_000 {
                    return None;
                }
                self.last_bytes = done;
                Some(format!("  Download {} so far", fmt_mb(done)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::BufRead;
    use std::net::TcpListener;

    #[test]
    fn known_model_urls_and_rejects_other_names() {
        assert_eq!(
            known_model_url(WHISPER_MODEL).unwrap(),
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin"
        );
        assert_eq!(
            known_model_url(VAD_MODEL).unwrap(),
            "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin"
        );
        assert!(known_model_url("my-model.bin").is_none());
        assert!(known_model_url("ggml-.bin").is_none());
        assert!(known_model_url("ggml-x/../evil.bin").is_none());
        assert!(known_model_url("ggml-base.en.txt").is_none());
    }

    #[test]
    fn model_dirs_end_in_whisper_cpp_and_default_path_uses_first() {
        let dirs_list = model_dirs();
        assert!(!dirs_list.is_empty());
        assert!(dirs_list.iter().all(|d| d.ends_with("whisper-cpp")));
        let p = default_model_path("ggml-does-not-exist-xyz.bin");
        assert_eq!(p, dirs_list[0].join("ggml-does-not-exist-xyz.bin"));
    }

    #[test]
    fn progress_lines_are_throttled() {
        let mut p = Progress::default();
        let total = Some(1000);
        assert!(p.line(10, total).is_none());
        assert_eq!(
            p.line(50, total).unwrap().trim_start(),
            "Download   5%  (0.0 MB / 0.0 MB)"
        );
        assert!(p.line(60, total).is_none());
        assert!(p.line(1000, total).unwrap().contains("100%"));
        let mut u = Progress::default();
        assert!(u.line(1_000_000, None).is_none());
        assert!(u.line(26_000_000, None).unwrap().contains("26.0 MB"));
    }

    /// Serves `body` (or a 404) once per connection on a local port.
    fn serve(status: &'static str, body: Vec<u8>, conns: usize) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            for stream in listener.incoming().take(conns) {
                let mut stream = stream.unwrap();
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 && line != "\r\n" {
                    line.clear();
                }
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        format!("http://{addr}")
    }

    #[test]
    fn download_is_atomic_and_cleans_up() {
        let dir = std::env::temp_dir().join(format!("subs-rs-dl-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let body: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        let url = serve("200 OK", body.clone(), 1);
        let dest = dir.join("ggml-test.bin");
        download_file(&format!("{url}/ggml-test.bin"), &dest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), body);
        assert!(!dir.join("ggml-test.bin.part").exists());
        assert!(!dir.join("ggml-test.bin.lock").exists());

        // Present file: ensure_model does nothing, even offline.
        assert!(!ensure_model(&dest, true).unwrap());

        // HTTP error: no file and no leftover .part.
        let url404 = serve("404 Not Found", b"nope".to_vec(), 1);
        let dest2 = dir.join("ggml-missing.bin");
        let err = download_file(&format!("{url404}/ggml-missing.bin"), &dest2).unwrap_err();
        assert!(err.contains("404"), "{err}");
        assert!(!dest2.exists());
        assert!(!dir.join("ggml-missing.bin.part").exists());

        // Offline and unknown names fail fast without touching the network.
        let err = ensure_model(&dir.join("ggml-base.bin"), true).unwrap_err();
        assert!(err.contains("--offline"), "{err}");
        let err = ensure_model(&dir.join("custom.bin"), false).unwrap_err();
        assert!(err.contains("cannot be downloaded"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
