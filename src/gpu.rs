//! Local GPU VRAM coordination between `subs-rs` (Whisper CUDA/Vulkan/Metal),
//! `scripts/diarize_rttm.sh` (`pyannote.audio`), and an OpenAI-compatible `llama-swap` server.
//!
//! Prevents `cudaMalloc failed: out of memory` on 4 GB GPUs when `llama-swap` still holds an LLM
//! from a previous subtitle translation or `llm tui` session:
//! 1. Acquires a cross-process advisory file lock (`$SUBS_RS_GPU_LOCK` or
//!    `$HOME/.cache/subs-rs/gpu-vram.lock`, shared across host and Distrobox `cuda-dev`).
//! 2. Unloads active local `llama-swap` models (`POST /api/models/unload`, fallback `GET /unload`)
//!    and polls `GET /running` until empty before Whisper allocates GPU memory.
//! 3. Optionally pauses `llama-swap` (`POST /api/models/pause`) while Whisper runs and resumes it
//!    automatically in `Drop` after `WhisperContext` / `WhisperState` are freed.

use reqwest::blocking::Client;
use serde_json::Value;
use std::fs::{File, OpenOptions};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(1);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);
const UNLOAD_POLL_INTERVAL: Duration = Duration::from_millis(150);
const UNLOAD_POLL_TIMEOUT: Duration = Duration::from_secs(10);
const CUDA_SETTLE_DELAY: Duration = Duration::from_millis(200);

/// Path to the shared advisory GPU lock file.
/// Uses `$HOME/.cache/subs-rs/gpu-vram.lock` by default so host processes (`diarize_rttm.sh`,
/// `llm tui`) and the Distrobox `cuda-dev` container (`subs-rs`) lock the exact same inode.
pub fn gpu_lock_path() -> PathBuf {
    if let Ok(p) = std::env::var("SUBS_RS_GPU_LOCK") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("subs-rs")
                .join("gpu-vram.lock");
        }
    }
    // Windows has no $HOME: use the user's home folder there.
    if let Some(home) = dirs::home_dir() {
        return home.join(".cache").join("subs-rs").join("gpu-vram.lock");
    }
    std::env::temp_dir().join("subs-rs-gpu-vram.lock")
}

/// Convert an OpenAI base URL (e.g. `http://127.0.0.1:9931/v1`) into the `llama-swap` server root
/// (e.g. `http://127.0.0.1:9931`) where `/running`, `/api/models/unload`, and `/unload` live.
pub fn llama_swap_root_url(llm_url: &str) -> String {
    let normalized = crate::translate::normalize_base_url(llm_url);
    let trimmed = normalized.trim_end_matches('/');
    if let Some(root) = trimmed.strip_suffix("/v1") {
        root.to_string()
    } else if let Some(idx) = trimmed.find("/v1/") {
        trimmed[..idx].to_string()
    } else {
        trimmed.to_string()
    }
}

/// Return `true` when `url` points to the local machine (sharing the local GPU).
pub fn is_local_url(url: &str) -> bool {
    let after_scheme = url
        .trim()
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(url.trim());
    let authority = after_scheme.split('/').next().unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = if let Some(stripped) = host_port.strip_prefix('[') {
        stripped.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "127.0.0.1" | "localhost" | "::1" | "0.0.0.0"
    )
}

/// Parse `llama-swap`'s `GET /running` JSON response (`{"running": [...]}`).
/// Returns `Some(model_names)` if the response looks like a valid `llama-swap` payload.
pub fn parse_running_models(body: &str) -> Option<Vec<String>> {
    let v: Value = serde_json::from_str(body).ok()?;
    let arr = v.get("running")?.as_array()?;
    let mut names = Vec::with_capacity(arr.len());
    for item in arr {
        if let Some(s) = item.as_str() {
            names.push(s.to_string());
        } else if let Some(obj) = item.as_object() {
            if let Some(m) = obj
                .get("model")
                .or_else(|| obj.get("id"))
                .or_else(|| obj.get("name"))
                .and_then(Value::as_str)
            {
                names.push(m.to_string());
            } else {
                names.push("unknown".to_string());
            }
        }
    }
    Some(names)
}

struct ResumeInfo {
    client: Client,
    root_url: String,
    api_key: Option<String>,
}

/// RAII guard holding the advisory GPU lock and (optionally) resuming `llama-swap` on drop.
/// Declare this **before** `WhisperContext`/`WhisperState` so Rust drops Whisper first (freeing
/// CUDA memory) before resuming `llama-swap` and releasing the GPU lock.
pub struct GpuVramGuard {
    _lock_file: Option<File>,
    resume: Option<ResumeInfo>,
}

impl Drop for GpuVramGuard {
    fn drop(&mut self) {
        if let Some(ref info) = self.resume {
            let url = format!("{}/api/models/resume", info.root_url);
            let mut req = info.client.post(&url);
            if let Some(ref k) = info.api_key {
                req = req.bearer_auth(k);
            }
            let _ = req.send();
        }
        // `_lock_file` is dropped automatically right after, releasing the kernel `flock`.
    }
}

fn acquire_lock_file() -> Option<File> {
    let path = gpu_lock_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = match OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&path)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!(
                "subs-rs: warning: could not open GPU lock {}: {e}",
                path.display()
            );
            return None;
        }
    };
    match file.try_lock() {
        Ok(()) => Some(file),
        Err(std::fs::TryLockError::WouldBlock) => {
            eprintln!(
                "Waiting for another GPU job to release {} ...",
                path.display()
            );
            match file.lock() {
                Ok(()) => Some(file),
                Err(e) => {
                    eprintln!("subs-rs: warning: could not lock {}: {e}", path.display());
                    None
                }
            }
        }
        Err(std::fs::TryLockError::Error(e)) => {
            eprintln!("subs-rs: warning: could not lock {}: {e}", path.display());
            None
        }
    }
}

fn build_control_client() -> Option<Client> {
    Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(REQUEST_TIMEOUT)
        .build()
        .ok()
}

fn query_running(client: &Client, root_url: &str, api_key: Option<&str>) -> Option<Vec<String>> {
    let url = format!("{root_url}/running");
    let mut req = client.get(&url);
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let body = resp.text().ok()?;
    parse_running_models(&body)
}

fn send_unload_request(client: &Client, root_url: &str, api_key: Option<&str>) -> bool {
    let api_url = format!("{root_url}/api/models/unload");
    let mut req = client.post(&api_url);
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    if let Ok(resp) = req.send() {
        if resp.status().is_success() {
            return true;
        }
    }
    // Fallback for older llama-swap versions (`GET /unload`).
    let legacy_url = format!("{root_url}/unload");
    let mut legacy = client.get(&legacy_url);
    if let Some(k) = api_key {
        legacy = legacy.bearer_auth(k);
    }
    legacy.send().is_ok_and(|r| r.status().is_success())
}

fn wait_until_unloaded(client: &Client, root_url: &str, api_key: Option<&str>) -> bool {
    let deadline = Instant::now() + UNLOAD_POLL_TIMEOUT;
    loop {
        match query_running(client, root_url, api_key) {
            Some(models) if models.is_empty() => {
                thread::sleep(CUDA_SETTLE_DELAY);
                return true;
            }
            None => return false,
            Some(_) => {
                if Instant::now() >= deadline {
                    return false;
                }
                thread::sleep(UNLOAD_POLL_INTERVAL);
            }
        }
    }
}

/// Acquire the shared GPU lock and unload any active local `llama-swap` models before Whisper
/// allocates CUDA/Vulkan/Metal memory.
pub fn acquire_for_whisper(
    llm_url: &str,
    api_key: Option<&str>,
    unload_llm: bool,
    pause_llm: bool,
) -> (GpuVramGuard, Option<crate::TimedStep>) {
    let t0 = Instant::now();
    let lock_file = acquire_lock_file();
    let mut resume = None;
    let mut unloaded_names: Vec<String> = Vec::new();
    let mut paused = false;

    if (unload_llm || pause_llm) && is_local_url(llm_url) {
        let root_url = llama_swap_root_url(llm_url);
        if let Some(client) = build_control_client() {
            if let Some(running) = query_running(&client, &root_url, api_key) {
                if pause_llm {
                    let pause_url = format!("{root_url}/api/models/pause");
                    let mut req = client.post(&pause_url);
                    if let Some(k) = api_key {
                        req = req.bearer_auth(k);
                    }
                    if req.send().is_ok_and(|r| r.status().is_success()) {
                        paused = true;
                        resume = Some(ResumeInfo {
                            client: client.clone(),
                            root_url: root_url.clone(),
                            api_key: api_key.map(str::to_string),
                        });
                    }
                }
                if !running.is_empty() || paused {
                    if !running.is_empty() {
                        eprintln!(
                            "Unloading local llama-swap model(s) to free GPU VRAM: {} ...",
                            running.join(", ")
                        );
                    }
                    let _ = send_unload_request(&client, &root_url, api_key);
                    if !wait_until_unloaded(&client, &root_url, api_key) && !running.is_empty() {
                        eprintln!(
                            "subs-rs: warning: timed out waiting for llama-swap to release GPU VRAM"
                        );
                    }
                    unloaded_names = running;
                }
            }
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let step = if !unloaded_names.is_empty() || elapsed >= 0.2 {
        let detail = if !unloaded_names.is_empty() {
            let suffix = if paused { ", paused" } else { "" };
            format!("unloaded {}{suffix}", unloaded_names.join(", "))
        } else if paused {
            "paused llama-swap".into()
        } else {
            "waited for GPU lock".into()
        };
        if !unloaded_names.is_empty() {
            eprintln!("  Freed GPU VRAM in {}", crate::fmt_dur(elapsed));
        }
        Some(crate::TimedStep {
            name: "GPU VRAM handoff",
            secs: elapsed,
            detail,
        })
    } else {
        None
    };

    (
        GpuVramGuard {
            _lock_file: lock_file,
            resume,
        },
        step,
    )
}

/// Acquire only the shared advisory GPU lock (e.g. while `--to` translates on local `llama-swap`,
/// preventing another `subs-rs` or `diarize_rttm.sh` process from unloading the model mid-translation).
pub fn acquire_lock_only() -> GpuVramGuard {
    GpuVramGuard {
        _lock_file: acquire_lock_file(),
        resume: None,
    }
}

/// Unload any active local `llama-swap` models (e.g. after `--to` finishes when `--unload-llm-after` is set).
pub fn unload_llama_swap(llm_url: &str, api_key: Option<&str>) -> Option<crate::TimedStep> {
    if !is_local_url(llm_url) {
        return None;
    }
    let root_url = llama_swap_root_url(llm_url);
    let client = build_control_client()?;
    let running = query_running(&client, &root_url, api_key)?;
    if running.is_empty() {
        return None;
    }
    let t0 = Instant::now();
    eprintln!(
        "Unloading local llama-swap model(s): {} ...",
        running.join(", ")
    );
    let _ = send_unload_request(&client, &root_url, api_key);
    let _ = wait_until_unloaded(&client, &root_url, api_key);
    let secs = t0.elapsed().as_secs_f64();
    Some(crate::TimedStep {
        name: "Unload LLM",
        secs,
        detail: running.join(", "),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_url_strips_v1_and_detects_local_hosts() {
        assert_eq!(
            llama_swap_root_url("http://127.0.0.1:9931/v1"),
            "http://127.0.0.1:9931"
        );
        assert_eq!(
            llama_swap_root_url("http://localhost:9931/v1/chat/completions"),
            "http://localhost:9931"
        );
        assert_eq!(
            llama_swap_root_url("http://127.0.0.1:9931"),
            "http://127.0.0.1:9931"
        );

        assert!(is_local_url("http://127.0.0.1:9931/v1"));
        assert!(is_local_url("http://localhost:8080/v1"));
        assert!(is_local_url("http://[::1]:9931/v1"));
        assert!(is_local_url("http://0.0.0.0:9931/v1"));
        assert!(!is_local_url("http://192.168.1.50:9931/v1"));
        assert!(!is_local_url("https://api.openai.com/v1"));
    }

    #[test]
    fn parse_running_models_handles_empty_objects_and_invalid() {
        assert_eq!(parse_running_models(r#"{"running":[]}"#), Some(vec![]));
        assert_eq!(
            parse_running_models(r#"{"running":[{"model":"qwen3.5-4b-q4_k_m","state":"ready"}]}"#),
            Some(vec!["qwen3.5-4b-q4_k_m".to_string()])
        );
        assert_eq!(
            parse_running_models(r#"{"running":["hy-mt2-1.8b-q4_k_m"]}"#),
            Some(vec!["hy-mt2-1.8b-q4_k_m".to_string()])
        );
        assert_eq!(parse_running_models(r#"{"status":"ok"}"#), None);
        assert_eq!(parse_running_models("not json"), None);
    }

    #[test]
    fn advisory_file_lock_blocks_second_handle_until_drop() {
        let tmp =
            std::env::temp_dir().join(format!("subs_rs_gpu_lock_test_{}.lock", std::process::id()));
        let f1 = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&tmp)
            .unwrap();
        let f2 = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&tmp)
            .unwrap();

        f1.try_lock().expect("first lock succeeds");
        assert!(matches!(
            f2.try_lock(),
            Err(std::fs::TryLockError::WouldBlock)
        ));
        drop(f1);
        // Tests that spawn processes run in parallel: a child forked in that instant briefly
        // shares the first handle until it execs, so allow a short wait for the release.
        let t0 = std::time::Instant::now();
        while f2.try_lock().is_err() {
            assert!(
                t0.elapsed() < std::time::Duration::from_secs(5),
                "second lock succeeds after first drops"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drop(f2);
        let _ = std::fs::remove_file(&tmp);
    }
}
