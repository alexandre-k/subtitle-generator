use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

const CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);
const CONTROL_TIMEOUT: Duration = Duration::from_secs(15);
const UNLOAD_POLL_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GpuTelemetry {
    pub available: bool,
    pub name: String,
    pub total_mib: u64,
    pub used_mib: u64,
    pub free_mib: u64,
    pub temp_c: Option<u32>,
    pub util_pct: Option<u32>,
    pub driver_version: String,
    pub lock_held: bool,
    pub lock_path: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LlmTelemetry {
    pub connected: bool,
    pub base_url: String,
    pub root_url: String,
    pub running_models: Vec<String>,
    pub available_models: Vec<String>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TelemetrySnapshot {
    pub gpu: GpuTelemetry,
    pub llm: LlmTelemetry,
    pub whisper_cache_dir: String,
    pub total_cache_bytes: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelRegistryItem {
    pub id: String,
    pub engine: String,
    pub role: String,
    pub quant: String,
    pub disk_bytes: Option<u64>,
    pub est_vram_bytes: Option<u64>,
    pub status: String,
    pub path: Option<String>,
    pub download_url: Option<String>,
    pub ctx_size: Option<u32>,
    pub kv_quant: Option<String>,
    pub ttl_secs: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VerifyModelResult {
    pub id: String,
    pub valid: bool,
    pub size_bytes: u64,
    pub message: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConfigYamlModel {
    pub id: String,
    pub disk_bytes: Option<u64>,
    pub ctx_size: Option<u32>,
    pub kv_quant: Option<String>,
    pub ttl_secs: Option<u32>,
}

pub fn default_llm_url() -> String {
    if let Ok(u) = std::env::var("LLM_URL") {
        let trimmed = u.trim();
        if !trimmed.is_empty() {
            return normalize_base_url(trimmed);
        }
    }
    let port = std::env::var("LLM_PORT")
        .ok()
        .filter(|p| !p.trim().is_empty())
        .unwrap_or_else(|| "9931".to_string());
    format!("http://127.0.0.1:{port}/v1")
}

pub fn normalize_base_url(url: &str) -> String {
    let mut u = url.trim().trim_end_matches('/').to_string();
    if let Some(stripped) = u.strip_suffix("/chat/completions") {
        u = stripped.trim_end_matches('/').to_string();
    }
    let after_scheme = u.split_once("://").map(|(_, rest)| rest).unwrap_or(&u);
    if !after_scheme.contains('/') {
        u.push_str("/v1");
    }
    u
}

pub fn llama_swap_root_url(llm_url: &str) -> String {
    let normalized = normalize_base_url(llm_url);
    let trimmed = normalized.trim_end_matches('/');
    if let Some(root) = trimmed.strip_suffix("/v1") {
        root.to_string()
    } else if let Some(idx) = trimmed.find("/v1/") {
        trimmed[..idx].to_string()
    } else {
        trimmed.to_string()
    }
}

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

pub fn resolve_api_key(explicit: Option<&str>) -> Option<String> {
    if let Some(k) = explicit.map(str::trim).filter(|k| !k.is_empty()) {
        return Some(k.to_string());
    }
    if let Ok(k) = std::env::var("OPENAI_API_KEY") {
        if !k.trim().is_empty() {
            return Some(k.trim().to_string());
        }
    }
    if std::env::var("LLM_NO_KEY")
        .ok()
        .is_some_and(|v| !v.is_empty())
    {
        return None;
    }
    let llm_home = std::env::var("LLM_HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .or_else(|| std::env::var("HOME").ok().map(|h| format!("{h}/llm")));
    if let Some(dir) = llm_home {
        let no_key = Path::new(&dir).join("no-key");
        let key_file = Path::new(&dir).join("api-key");
        if !no_key.exists() && key_file.is_file() {
            if let Ok(k) = std::fs::read_to_string(key_file) {
                let k = k.trim();
                if !k.is_empty() {
                    return Some(k.to_string());
                }
            }
        }
    }
    None
}

pub fn gpu_lock_path() -> PathBuf {
    if let Ok(p) = std::env::var("SUBS_RS_GPU_LOCK") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".cache/subs-rs/gpu-vram.lock");
        }
    }
    PathBuf::from("/tmp/subs-rs-gpu-vram.lock")
}

pub fn is_gpu_lock_held() -> bool {
    let path = gpu_lock_path();
    let Ok(file) = OpenOptions::new().read(true).write(true).open(&path) else {
        return false;
    };
    match file.try_lock() {
        Ok(()) => {
            drop(file);
            false
        }
        Err(std::fs::TryLockError::WouldBlock) => true,
        Err(std::fs::TryLockError::Error(_)) => false,
    }
}

/// Whisper/VAD model folder, as `subs-rs` resolves it: the OS cache folder + `whisper-cpp`
/// (`~/.cache` on Linux, `~/Library/Caches` on macOS, `%LOCALAPPDATA%` on Windows), unless the
/// default model already sits in the legacy `~/.cache/whisper-cpp`.
pub fn whisper_cache_dir() -> PathBuf {
    let mut dirs_list: Vec<PathBuf> = Vec::new();
    if let Some(cache) = dirs::cache_dir() {
        dirs_list.push(cache.join("whisper-cpp"));
    }
    if let Some(home) = dirs::home_dir() {
        let legacy = home.join(".cache").join("whisper-cpp");
        if !dirs_list.contains(&legacy) {
            dirs_list.push(legacy);
        }
    }
    if dirs_list.is_empty() {
        return std::env::temp_dir().join("whisper-cpp");
    }
    dirs_list
        .iter()
        .find(|d| {
            std::fs::metadata(d.join("ggml-large-v3-turbo-q5_0.bin"))
                .is_ok_and(|m| m.is_file() && m.len() > 0)
        })
        .unwrap_or(&dirs_list[0])
        .clone()
}

pub fn parse_nvidia_smi_csv(raw: &str) -> Option<GpuTelemetry> {
    let line = raw.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 7 {
        return None;
    }
    let total_mib = parts[1].parse::<u64>().ok()?;
    let used_mib = parts[2].parse::<u64>().ok()?;
    let free_mib = parts[3].parse::<u64>().ok()?;
    let temp_c = parts[4].parse::<u32>().ok();
    let util_pct = parts[5].parse::<u32>().ok();
    let lock_path = gpu_lock_path();

    Some(GpuTelemetry {
        available: true,
        name: parts[0].to_string(),
        total_mib,
        used_mib,
        free_mib,
        temp_c,
        util_pct,
        driver_version: parts[6].to_string(),
        lock_held: is_gpu_lock_held(),
        lock_path: lock_path.to_string_lossy().into_owned(),
    })
}

pub async fn query_gpu_telemetry() -> GpuTelemetry {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .await;
    if let Ok(output) = out {
        if output.status.success() {
            if let Some(gpu) = parse_nvidia_smi_csv(&String::from_utf8_lossy(&output.stdout)) {
                return gpu;
            }
        }
    }
    let lock_path = gpu_lock_path();
    GpuTelemetry {
        available: false,
        name: "CPU Only".into(),
        total_mib: 0,
        used_mib: 0,
        free_mib: 0,
        temp_c: None,
        util_pct: None,
        driver_version: "—".into(),
        lock_held: is_gpu_lock_held(),
        lock_path: lock_path.to_string_lossy().into_owned(),
    }
}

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
            }
        }
    }
    Some(names)
}

fn build_http_client(timeout: Duration) -> Option<Client> {
    Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(timeout)
        .build()
        .ok()
}

pub async fn query_llm_telemetry(llm_url: &str, api_key: Option<&str>) -> LlmTelemetry {
    let base_url = normalize_base_url(llm_url);
    let root_url = llama_swap_root_url(&base_url);
    let Some(client) = build_http_client(Duration::from_secs(4)) else {
        return LlmTelemetry {
            connected: false,
            base_url,
            root_url,
            running_models: Vec::new(),
            available_models: Vec::new(),
            error: Some("failed to build HTTP client".into()),
        };
    };

    let mut running_req = client.get(format!("{root_url}/running"));
    if let Some(k) = api_key {
        running_req = running_req.bearer_auth(k);
    }
    let running_models = match running_req.send().await {
        Ok(resp) if resp.status().is_success() => resp
            .text()
            .await
            .ok()
            .and_then(|t| parse_running_models(&t))
            .unwrap_or_default(),
        _ => Vec::new(),
    };

    let mut models_req = client.get(format!("{base_url}/models"));
    if let Some(k) = api_key {
        models_req = models_req.bearer_auth(k);
    }
    match models_req.send().await {
        Ok(resp) if resp.status().is_success() => {
            let body = resp.text().await.unwrap_or_default();
            let mut available = Vec::new();
            if let Ok(v) = serde_json::from_str::<Value>(&body) {
                if let Some(arr) = v.get("data").and_then(Value::as_array) {
                    for item in arr {
                        if let Some(id) = item.get("id").and_then(Value::as_str) {
                            available.push(id.to_string());
                        }
                    }
                }
            }
            available.sort();
            LlmTelemetry {
                connected: true,
                base_url,
                root_url,
                running_models,
                available_models: available,
                error: None,
            }
        }
        Ok(resp) => LlmTelemetry {
            connected: false,
            base_url,
            root_url,
            running_models,
            available_models: Vec::new(),
            error: Some(format!("HTTP {}", resp.status())),
        },
        Err(e) => LlmTelemetry {
            connected: false,
            base_url,
            root_url,
            running_models: Vec::new(),
            available_models: Vec::new(),
            error: Some(e.to_string()),
        },
    }
}

pub async fn unload_llm_models(llm_url: &str, api_key: Option<&str>) -> Result<String, String> {
    if !is_local_url(llm_url) {
        return Err("Refusing to unload a remote LLM endpoint".into());
    }
    let root_url = llama_swap_root_url(llm_url);
    let client = build_http_client(CONTROL_TIMEOUT)
        .ok_or_else(|| "failed to build HTTP client".to_string())?;

    let mut post = client.post(format!("{root_url}/api/models/unload"));
    if let Some(k) = api_key {
        post = post.bearer_auth(k);
    }
    let ok = match post.send().await {
        Ok(r) if r.status().is_success() => true,
        _ => {
            let mut get = client.get(format!("{root_url}/unload"));
            if let Some(k) = api_key {
                get = get.bearer_auth(k);
            }
            get.send().await.is_ok_and(|r| r.status().is_success())
        }
    };
    if !ok {
        return Err(format!("llama-swap unload request failed at {root_url}"));
    }

    let deadline = Instant::now() + UNLOAD_POLL_TIMEOUT;
    while Instant::now() < deadline {
        let mut check = client.get(format!("{root_url}/running"));
        if let Some(k) = api_key {
            check = check.bearer_auth(k);
        }
        if let Ok(resp) = check.send().await {
            if let Ok(text) = resp.text().await {
                if let Some(running) = parse_running_models(&text) {
                    if running.is_empty() {
                        return Ok("Unloaded all llama-swap models".into());
                    }
                }
            }
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    Ok("Unload sent (timed out waiting for empty /running)".into())
}

pub async fn pause_llm(llm_url: &str, api_key: Option<&str>) -> Result<String, String> {
    if !is_local_url(llm_url) {
        return Err("Refusing to pause a remote LLM endpoint".into());
    }
    let root_url = llama_swap_root_url(llm_url);
    let client = build_http_client(CONTROL_TIMEOUT)
        .ok_or_else(|| "failed to build HTTP client".to_string())?;
    let mut req = client.post(format!("{root_url}/api/models/pause"));
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await.map_err(|e| format!("pause failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("pause returned HTTP {}", resp.status()));
    }
    Ok("llama-swap paused".into())
}

pub async fn resume_llm(llm_url: &str, api_key: Option<&str>) -> Result<String, String> {
    if !is_local_url(llm_url) {
        return Err("Refusing to resume a remote LLM endpoint".into());
    }
    let root_url = llama_swap_root_url(llm_url);
    let client = build_http_client(CONTROL_TIMEOUT)
        .ok_or_else(|| "failed to build HTTP client".to_string())?;
    let mut req = client.post(format!("{root_url}/api/models/resume"));
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("resume failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("resume returned HTTP {}", resp.status()));
    }
    Ok("llama-swap resumed".into())
}

pub async fn warm_load_llm_model(
    llm_url: &str,
    api_key: Option<&str>,
    model_id: &str,
) -> Result<String, String> {
    let base_url = normalize_base_url(llm_url);
    let client = build_http_client(Duration::from_secs(180))
        .ok_or_else(|| "failed to build HTTP client".to_string())?;
    let mut req = client
        .post(format!("{base_url}/chat/completions"))
        .json(&json!({
            "model": model_id,
            "messages": [{ "role": "user", "content": "hi" }],
            "max_tokens": 1
        }));
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("load failed for {model_id}: {e}"))?;
    if !resp.status().is_success() {
        let code = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("load failed (HTTP {code}): {body}"));
    }
    Ok(format!("Loaded {model_id}"))
}

pub fn extract_quant(id: &str) -> String {
    let upper = id.to_ascii_uppercase();
    for q in [
        "UD-IQ3_XXS",
        "UD-IQ4_XS",
        "IQ4_XS",
        "IQ3_XXS",
        "Q8_0",
        "Q6_K",
        "Q5_K_M",
        "Q5_1",
        "Q5_0",
        "Q4_K_M",
        "Q4_0",
        "F16",
    ] {
        if upper.contains(q) {
            return q.to_string();
        }
    }
    "—".into()
}

pub fn classify_llm_role(id: &str) -> &'static str {
    let low = id.split(':').next().unwrap_or(id).to_lowercase();
    if low.contains("embedding") || low.contains("reranker") || low.contains("glm-ocr") {
        "Utility / Vision"
    } else if low.contains("hy-mt")
        || low.contains("hunyuan-mt")
        || (low.contains("plamo")
            && (low.contains("translate") || low.contains("plamo3") || low.contains("plamo-3")))
    {
        "Translation (MT)"
    } else {
        "Translation & Shortening"
    }
}

pub fn parse_llama_swap_config_yaml(raw: &str) -> Vec<ConfigYamlModel> {
    let mut out = Vec::new();
    let mut in_models = false;
    let mut current: Option<ConfigYamlModel> = None;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start().len();
        if indent == 0 {
            if trimmed == "models:" {
                in_models = true;
                continue;
            }
            if in_models {
                if let Some(m) = current.take() {
                    out.push(m);
                }
                in_models = false;
            }
            continue;
        }
        if !in_models {
            continue;
        }
        if indent == 2 && trimmed.ends_with(':') {
            if let Some(m) = current.take() {
                out.push(m);
            }
            let id = trimmed
                .trim_end_matches(':')
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .to_string();
            current = Some(ConfigYamlModel {
                id,
                disk_bytes: None,
                ctx_size: None,
                kv_quant: None,
                ttl_secs: None,
            });
            continue;
        }
        if let Some(ref mut m) = current {
            if let Some(rest) = trimmed.strip_prefix("ttl:") {
                m.ttl_secs = rest.trim().parse::<u32>().ok();
            }
            if let Some(rest) = trimmed.strip_prefix("--model ") {
                let p = rest.trim().trim_matches('"').trim_matches('\'');
                if let Ok(meta) = std::fs::metadata(p) {
                    m.disk_bytes = Some(meta.len());
                }
            }
            if let Some(rest) = trimmed.strip_prefix("--ctx-size ") {
                m.ctx_size = rest.split_whitespace().next().and_then(|n| n.parse().ok());
            }
            if let Some(idx) = trimmed.find("--cache-type-k ") {
                m.kv_quant = trimmed[idx + "--cache-type-k ".len()..]
                    .split_whitespace()
                    .next()
                    .map(str::to_string);
            }
        }
    }
    if let Some(m) = current.take() {
        out.push(m);
    }
    out
}

fn whisper_presets() -> Vec<(&'static str, &'static str, u64, u64, &'static str)> {
    vec![
        (
            "ggml-large-v3-turbo-q5_0.bin",
            "Transcription (Pass 1 & 2)",
            574_041_195,
            1_150_000_000,
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
        ),
        (
            "ggml-large-v3-q5_0.bin",
            "Transcription (Full Large v3)",
            1_080_000_000,
            1_900_000_000,
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-q5_0.bin",
        ),
        (
            "ggml-medium-q5_0.bin",
            "Transcription (Balanced)",
            539_000_000,
            1_050_000_000,
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium-q5_0.bin",
        ),
        (
            "ggml-small-q5_1.bin",
            "Transcription (Fast)",
            190_000_000,
            520_000_000,
            "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin",
        ),
    ]
}

pub async fn build_model_registry(
    llm_url: &str,
    api_key: Option<&str>,
) -> (Vec<ModelRegistryItem>, u64) {
    let gpu = query_gpu_telemetry().await;
    let llm = query_llm_telemetry(llm_url, api_key).await;
    let gpu_total_bytes = gpu.total_mib * 1024 * 1024;
    let cache_dir = whisper_cache_dir();

    let mut items = Vec::new();
    let mut seen_whisper = HashSet::new();
    let mut total_bytes = 0u64;

    for (id, role, approx_disk, est_vram, url) in whisper_presets() {
        seen_whisper.insert(id.to_string());
        let p = cache_dir.join(id);
        if let Ok(meta) = std::fs::metadata(&p) {
            total_bytes += meta.len();
            items.push(ModelRegistryItem {
                id: id.to_string(),
                engine: "whisper".into(),
                role: role.into(),
                quant: extract_quant(id),
                disk_bytes: Some(meta.len()),
                est_vram_bytes: Some(est_vram),
                status: "ready".into(),
                path: Some(p.to_string_lossy().into_owned()),
                download_url: Some(url.to_string()),
                ctx_size: None,
                kv_quant: None,
                ttl_secs: None,
            });
        } else {
            items.push(ModelRegistryItem {
                id: id.to_string(),
                engine: "whisper".into(),
                role: role.into(),
                quant: extract_quant(id),
                disk_bytes: Some(approx_disk),
                est_vram_bytes: Some(est_vram),
                status: "not_downloaded".into(),
                path: None,
                download_url: Some(url.to_string()),
                ctx_size: None,
                kv_quant: None,
                ttl_secs: None,
            });
        }
    }

    if let Ok(read_dir) = std::fs::read_dir(&cache_dir) {
        for entry in read_dir.flatten() {
            let p = entry.path();
            if !p.extension().is_some_and(|e| e.eq_ignore_ascii_case("bin")) {
                continue;
            }
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if seen_whisper.contains(name) {
                continue;
            }
            if let Ok(meta) = std::fs::metadata(&p) {
                total_bytes += meta.len();
                items.push(ModelRegistryItem {
                    id: name.to_string(),
                    engine: "whisper".into(),
                    role: "Transcription (Custom)".into(),
                    quant: extract_quant(name),
                    disk_bytes: Some(meta.len()),
                    est_vram_bytes: Some((meta.len() as f64 * 1.7) as u64),
                    status: "ready".into(),
                    path: Some(p.to_string_lossy().into_owned()),
                    download_url: None,
                    ctx_size: None,
                    kv_quant: None,
                    ttl_secs: None,
                });
            }
        }
    }

    let llm_home = std::env::var("LLM_HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .or_else(|| std::env::var("HOME").ok().map(|h| format!("{h}/llm")));
    let mut yaml_map: BTreeMap<String, ConfigYamlModel> = BTreeMap::new();
    if let Some(dir) = llm_home {
        let cfg = Path::new(&dir).join("config.yaml");
        if let Ok(raw) = std::fs::read_to_string(cfg) {
            for m in parse_llama_swap_config_yaml(&raw) {
                yaml_map.insert(m.id.clone(), m);
            }
        }
    }

    let mut llm_ids: BTreeMap<String, ()> = BTreeMap::new();
    for id in yaml_map.keys() {
        llm_ids.insert(id.clone(), ());
    }
    for id in &llm.available_models {
        llm_ids.insert(id.clone(), ());
    }
    for id in &llm.running_models {
        llm_ids.insert(id.clone(), ());
    }

    for id in llm_ids.keys() {
        let yaml = yaml_map.get(id);
        let disk_bytes = yaml.and_then(|y| y.disk_bytes);
        let est_vram = disk_bytes.map(|d| (d as f64 * 1.18) as u64);
        let is_active = llm
            .running_models
            .iter()
            .any(|r| r == id || r.starts_with(&format!("{id}:")));
        let status = if is_active {
            "active"
        } else if gpu_total_bytes > 0 && est_vram.is_some_and(|v| v > gpu_total_bytes) {
            "partial_offload"
        } else {
            "ready"
        };
        if let Some(b) = disk_bytes {
            total_bytes += b;
        }
        items.push(ModelRegistryItem {
            id: id.clone(),
            engine: "llm".into(),
            role: classify_llm_role(id).into(),
            quant: extract_quant(id),
            disk_bytes,
            est_vram_bytes: est_vram,
            status: status.into(),
            path: None,
            download_url: None,
            ctx_size: yaml.and_then(|y| y.ctx_size),
            kv_quant: yaml.and_then(|y| y.kv_quant.clone()),
            ttl_secs: yaml.and_then(|y| y.ttl_secs),
        });
    }

    (items, total_bytes)
}

pub fn verify_whisper_model(model_id: &str) -> Result<VerifyModelResult, String> {
    let p = if Path::new(model_id).is_absolute() {
        PathBuf::from(model_id)
    } else {
        whisper_cache_dir().join(model_id)
    };
    if !p.is_file() {
        return Ok(VerifyModelResult {
            id: model_id.to_string(),
            valid: false,
            size_bytes: 0,
            message: format!("File not found: {}", p.display()),
        });
    }
    let meta = std::fs::metadata(&p).map_err(|e| format!("cannot stat {}: {e}", p.display()))?;
    if meta.len() < 1_000_000 {
        return Ok(VerifyModelResult {
            id: model_id.to_string(),
            valid: false,
            size_bytes: meta.len(),
            message: "File is too small to be a valid GGML Whisper model".into(),
        });
    }
    let mut header = [0u8; 4];
    let mut f = std::fs::File::open(&p).map_err(|e| format!("cannot open: {e}"))?;
    use std::io::Read;
    f.read_exact(&mut header)
        .map_err(|e| format!("cannot read magic bytes: {e}"))?;
    let valid_magic = &header == b"lmgg" || &header == b"ggml";
    Ok(VerifyModelResult {
        id: model_id.to_string(),
        valid: valid_magic,
        size_bytes: meta.len(),
        message: if valid_magic {
            format!(
                "Valid GGML binary ({:.1} MB)",
                meta.len() as f64 / 1_048_576.0
            )
        } else {
            format!("Unexpected header bytes: {header:?}")
        },
    })
}

pub async fn download_whisper_model<F>(
    model_id: &str,
    mut on_progress: F,
) -> Result<PathBuf, String>
where
    F: FnMut(u64, Option<u64>, f64),
{
    let (_, _, _, _, url) = whisper_presets()
        .into_iter()
        .find(|(id, ..)| *id == model_id)
        .ok_or_else(|| format!("unknown downloadable Whisper model: {model_id}"))?;

    let dir = whisper_cache_dir();
    tokio::fs::create_dir_all(&dir)
        .await
        .map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    let dest = dir.join(model_id);
    let part = dir.join(format!("{model_id}.part"));

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("download returned HTTP {}", resp.status()));
    }
    let total = resp.content_length();
    let mut file = tokio::fs::File::create(&part)
        .await
        .map_err(|e| format!("could not create part file: {e}"))?;

    let mut stream = resp.bytes_stream();
    let mut downloaded = 0u64;
    let mut last_report = Instant::now();
    while let Some(chunk) = stream.next().await {
        let data = chunk.map_err(|e| format!("stream error: {e}"))?;
        file.write_all(&data)
            .await
            .map_err(|e| format!("write error: {e}"))?;
        downloaded += data.len() as u64;
        if last_report.elapsed() >= Duration::from_millis(200) {
            let pct = total
                .map(|t| (downloaded as f64 / t.max(1) as f64) * 100.0)
                .unwrap_or(0.0);
            on_progress(downloaded, total, pct);
            last_report = Instant::now();
        }
    }
    file.flush()
        .await
        .map_err(|e| format!("flush error: {e}"))?;
    drop(file);
    tokio::fs::rename(&part, &dest)
        .await
        .map_err(|e| format!("rename error: {e}"))?;
    on_progress(downloaded, total, 100.0);
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nvidia_smi_csv_parses_rtx_3050_ti() {
        let sample = "NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096, 128, 3968, 49, 12, 620.85.02\n";
        let g = parse_nvidia_smi_csv(sample).unwrap();
        assert!(g.available);
        assert_eq!(g.total_mib, 4096);
        assert_eq!(g.used_mib, 128);
        assert_eq!(g.free_mib, 3968);
        assert_eq!(g.temp_c, Some(49));
        assert_eq!(g.util_pct, Some(12));
        assert_eq!(g.driver_version, "620.85.02");
    }

    #[test]
    fn parse_running_models_supports_strings_and_objects() {
        assert_eq!(parse_running_models(r#"{"running":[]}"#), Some(vec![]));
        assert_eq!(
            parse_running_models(r#"{"running":["hy-mt2-1.8b-q4_k_m"]}"#),
            Some(vec!["hy-mt2-1.8b-q4_k_m".to_string()])
        );
        assert_eq!(
            parse_running_models(r#"{"running":[{"model":"qwen3.5-4b-q4_k_m"}]}"#),
            Some(vec!["qwen3.5-4b-q4_k_m".to_string()])
        );
    }

    #[test]
    fn parse_llama_swap_config_extracts_model_metadata() {
        let yaml = r#"
startPort: 10001
models:
  "hy-mt2-1.8b-q4_k_m":
    name: "Hy-MT2-1.8B-Q4_K_M"
    cmd: |
      ${server}
      --model /nonexistent/hy-mt2.gguf
      --ctx-size 16384
      --cache-type-k q8_0 --cache-type-v q8_0
    ttl: 900
  "qwen3.5-4b-q4_k_m":
    cmd: |
      --ctx-size 32768
      --cache-type-k q4_0
    ttl: 120
"#;
        let models = parse_llama_swap_config_yaml(yaml);
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "hy-mt2-1.8b-q4_k_m");
        assert_eq!(models[0].ctx_size, Some(16384));
        assert_eq!(models[0].kv_quant.as_deref(), Some("q8_0"));
        assert_eq!(models[0].ttl_secs, Some(900));
        assert_eq!(models[1].id, "qwen3.5-4b-q4_k_m");
        assert_eq!(models[1].ctx_size, Some(32768));
        assert_eq!(models[1].kv_quant.as_deref(), Some("q4_0"));
        assert_eq!(models[1].ttl_secs, Some(120));
    }

    #[test]
    fn classify_llm_role_and_quant_match_subs_rs_rules() {
        assert_eq!(classify_llm_role("hy-mt2-1.8b-q4_k_m"), "Translation (MT)");
        assert_eq!(
            classify_llm_role("plamo-3-translate-2b"),
            "Translation (MT)"
        );
        assert_eq!(classify_llm_role("glm-ocr-q8_0"), "Utility / Vision");
        assert_eq!(
            classify_llm_role("qwen3.5-4b-q4_k_m"),
            "Translation & Shortening"
        );
        assert_eq!(extract_quant("Qwen3.6-35B-A3B-UD-IQ3_XXS"), "UD-IQ3_XXS");
        assert_eq!(extract_quant("ggml-large-v3-turbo-q5_0.bin"), "Q5_0");
    }

    #[test]
    fn url_helpers_handle_local_and_remote_hosts() {
        assert_eq!(
            llama_swap_root_url("http://127.0.0.1:9931/v1"),
            "http://127.0.0.1:9931"
        );
        assert!(is_local_url("http://127.0.0.1:9931/v1"));
        assert!(is_local_url("http://localhost:8080/v1"));
        assert!(!is_local_url("https://api.openai.com/v1"));
    }
}
