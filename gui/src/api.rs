use crate::media::{create_upload_dest, list_directory, probe_media};
use crate::pipeline::{PipelineManager, PipelineRequest, ServerEvent};
use crate::srt::{
    build_paired_cue, default_cps_for_lang, pair_cues, parse_srt, render_export,
    suggest_export_filename, ExportOptions, PairedCue, TrackSelection,
};
use crate::system::{
    build_model_registry, download_whisper_model, pause_llm, query_gpu_telemetry,
    query_llm_telemetry, resolve_api_key, resume_llm, unload_llm_models, verify_whisper_model,
    warm_load_llm_model, whisper_cache_dir, TelemetrySnapshot,
};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{header, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::convert::Infallible;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::StreamExt;

const GEEK_INDEX_HTML: &str = include_str!("../assets/index.html");
const GEEK_STYLES_CSS: &str = include_str!("../assets/styles.css");
const GEEK_APP_JS: &str = include_str!("../assets/app.js");

const SIMPLE_INDEX_HTML: &str = include_str!("../assets/simple/index.html");
const SIMPLE_STYLES_CSS: &str = include_str!("../assets/simple/styles.css");
const SIMPLE_APP_JS: &str = include_str!("../assets/simple/app.js");

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkspaceSubtitles {
    pub media_path: Option<String>,
    pub source_srt_path: Option<String>,
    pub output_srt_path: Option<String>,
    pub source_lang: String,
    pub target_lang: String,
    pub target_cps: f64,
    pub cues: Vec<PairedCue>,
}

#[derive(Clone)]
pub struct AppState {
    pub subs_bin: PathBuf,
    /// A diarization script to run with bash instead of `subs-rs --diarize-only`.
    pub diarize_script: Option<PathBuf>,
    pub default_llm_url: String,
    pub workspace_dir: PathBuf,
    pub uploads_dir: PathBuf,
    pub geek_mode: bool,
    pub pipeline: Arc<PipelineManager>,
    pub subtitles: Arc<RwLock<WorkspaceSubtitles>>,
    pub events_tx: broadcast::Sender<ServerEvent>,
}

fn json_err(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/", get(serve_index))
        .route("/styles.css", get(serve_css))
        .route("/app.js", get(serve_js))
        .route("/api/health", get(api_health))
        .route("/api/telemetry", get(api_telemetry))
        .route("/api/models", get(api_models))
        .route("/api/models/whisper/verify", post(api_verify_whisper))
        .route("/api/models/whisper/download", post(api_download_whisper))
        .route("/api/models/llm/unload", post(api_unload_llm))
        .route("/api/models/llm/load", post(api_load_llm))
        .route("/api/models/llm/pause", post(api_pause_llm))
        .route("/api/models/llm/resume", post(api_resume_llm))
        .route("/api/fs/list", get(api_fs_list))
        .route("/api/media/probe", post(api_media_probe))
        .route(
            "/api/media/upload",
            post(api_media_upload).layer(DefaultBodyLimit::disable()),
        )
        .route("/api/subtitles/load", post(api_subtitles_load))
        .route("/api/subtitles/update", post(api_subtitles_update))
        .route("/api/pipeline/start", post(api_pipeline_start))
        .route("/api/pipeline/cancel", post(api_pipeline_cancel))
        .route("/api/pipeline/status", get(api_pipeline_status))
        .route("/api/pipeline/events", get(api_pipeline_events))
        .route("/api/export/preview", post(api_export_preview))
        .route("/api/export/save", post(api_export_save))
        .route("/api/export/download", post(api_export_download))
        .with_state(state)
}

async fn serve_index(State(state): State<AppState>) -> Html<&'static str> {
    Html(if state.geek_mode {
        GEEK_INDEX_HTML
    } else {
        SIMPLE_INDEX_HTML
    })
}

async fn serve_css(State(state): State<AppState>) -> Response {
    let body = if state.geek_mode {
        GEEK_STYLES_CSS
    } else {
        SIMPLE_STYLES_CSS
    };
    ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], body).into_response()
}

async fn serve_js(State(state): State<AppState>) -> Response {
    let body = if state.geek_mode {
        GEEK_APP_JS
    } else {
        SIMPLE_APP_JS
    };
    (
        [(
            header::CONTENT_TYPE,
            "application/javascript; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

async fn api_health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let subs = state.subtitles.read().await;
    Json(json!({
        "ok": true,
        "version": env!("CARGO_PKG_VERSION"),
        "ui_mode": if state.geek_mode { "geek" } else { "simple" },
        "subs_bin": state.subs_bin.to_string_lossy(),
        "subs_bin_exists": state.subs_bin.is_file(),
        "diarize_script": state.diarize_script.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "diarize_script_exists": state.diarize_script.as_ref().is_none_or(|p| p.is_file()),
        "default_llm_url": state.default_llm_url,
        "workspace_dir": state.workspace_dir.to_string_lossy(),
        "home_dir": dirs::home_dir().map(|h| h.to_string_lossy().into_owned()).unwrap_or_default(),
        "subtitles": *subs,
    }))
}

#[derive(Deserialize)]
struct LlmQuery {
    llm_url: Option<String>,
    llm_key: Option<String>,
}

async fn api_telemetry(
    State(state): State<AppState>,
    Query(q): Query<LlmQuery>,
) -> Json<TelemetrySnapshot> {
    let url = q
        .llm_url
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&state.default_llm_url);
    let key = resolve_api_key(q.llm_key.as_deref());
    let gpu = query_gpu_telemetry().await;
    let llm = query_llm_telemetry(url, key.as_deref()).await;
    let cache_dir = whisper_cache_dir();
    let total_cache_bytes = std::fs::read_dir(&cache_dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum();
    Json(TelemetrySnapshot {
        gpu,
        llm,
        whisper_cache_dir: cache_dir.to_string_lossy().into_owned(),
        total_cache_bytes,
    })
}

async fn api_models(
    State(state): State<AppState>,
    Query(q): Query<LlmQuery>,
) -> Json<serde_json::Value> {
    let url = q
        .llm_url
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&state.default_llm_url);
    let key = resolve_api_key(q.llm_key.as_deref());
    let (models, total_disk_bytes) = build_model_registry(url, key.as_deref()).await;
    Json(json!({
        "cache_dir": whisper_cache_dir().to_string_lossy(),
        "total_disk_bytes": total_disk_bytes,
        "models": models,
    }))
}

#[derive(Deserialize)]
struct ModelIdReq {
    model_id: String,
    llm_url: Option<String>,
    llm_key: Option<String>,
}

async fn api_verify_whisper(Json(req): Json<ModelIdReq>) -> Response {
    match verify_whisper_model(&req.model_id) {
        Ok(res) => Json(res).into_response(),
        Err(e) => json_err(StatusCode::BAD_REQUEST, e),
    }
}

async fn api_download_whisper(
    State(state): State<AppState>,
    Json(req): Json<ModelIdReq>,
) -> Response {
    let model_id = req.model_id.clone();
    let tx = state.events_tx.clone();
    tokio::spawn(async move {
        let mid = model_id.clone();
        let tx_prog = tx.clone();
        let res = download_whisper_model(&model_id, move |bytes, total_bytes, pct| {
            let _ = tx_prog.send(ServerEvent::DownloadProgress {
                model_id: mid.clone(),
                bytes,
                total_bytes,
                pct,
                done: false,
                error: None,
            });
        })
        .await;
        match res {
            Ok(_) => {
                let _ = tx.send(ServerEvent::DownloadProgress {
                    model_id,
                    bytes: 0,
                    total_bytes: None,
                    pct: 100.0,
                    done: true,
                    error: None,
                });
            }
            Err(e) => {
                let _ = tx.send(ServerEvent::DownloadProgress {
                    model_id,
                    bytes: 0,
                    total_bytes: None,
                    pct: 0.0,
                    done: true,
                    error: Some(e),
                });
            }
        }
    });
    Json(json!({ "started": true })).into_response()
}

#[derive(Deserialize)]
struct LlmActionReq {
    llm_url: Option<String>,
    llm_key: Option<String>,
}

async fn api_unload_llm(State(state): State<AppState>, Json(req): Json<LlmActionReq>) -> Response {
    let url = req
        .llm_url
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&state.default_llm_url);
    let key = resolve_api_key(req.llm_key.as_deref());
    match unload_llm_models(url, key.as_deref()).await {
        Ok(msg) => Json(json!({ "ok": true, "message": msg })).into_response(),
        Err(e) => json_err(StatusCode::BAD_GATEWAY, e),
    }
}

async fn api_load_llm(State(state): State<AppState>, Json(req): Json<ModelIdReq>) -> Response {
    let url = req
        .llm_url
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&state.default_llm_url);
    let key = resolve_api_key(req.llm_key.as_deref());
    match warm_load_llm_model(url, key.as_deref(), &req.model_id).await {
        Ok(msg) => Json(json!({ "ok": true, "message": msg })).into_response(),
        Err(e) => json_err(StatusCode::BAD_GATEWAY, e),
    }
}

async fn api_pause_llm(State(state): State<AppState>, Json(req): Json<LlmActionReq>) -> Response {
    let url = req
        .llm_url
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&state.default_llm_url);
    let key = resolve_api_key(req.llm_key.as_deref());
    match pause_llm(url, key.as_deref()).await {
        Ok(msg) => Json(json!({ "ok": true, "message": msg })).into_response(),
        Err(e) => json_err(StatusCode::BAD_GATEWAY, e),
    }
}

async fn api_resume_llm(State(state): State<AppState>, Json(req): Json<LlmActionReq>) -> Response {
    let url = req
        .llm_url
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(&state.default_llm_url);
    let key = resolve_api_key(req.llm_key.as_deref());
    match resume_llm(url, key.as_deref()).await {
        Ok(msg) => Json(json!({ "ok": true, "message": msg })).into_response(),
        Err(e) => json_err(StatusCode::BAD_GATEWAY, e),
    }
}

#[derive(Deserialize)]
struct FsListQuery {
    path: Option<String>,
    filter: Option<String>,
}

async fn api_fs_list(State(state): State<AppState>, Query(q): Query<FsListQuery>) -> Response {
    match list_directory(q.path.as_deref(), q.filter.as_deref(), &state.workspace_dir) {
        Ok(listing) => Json(listing).into_response(),
        Err(e) => json_err(StatusCode::BAD_REQUEST, e),
    }
}

#[derive(Deserialize)]
struct ProbeReq {
    path: String,
    cps: Option<f64>,
}

async fn api_media_probe(State(state): State<AppState>, Json(req): Json<ProbeReq>) -> Response {
    let cps = req.cps.unwrap_or(6.0);
    match probe_media(Path::new(&req.path), cps).await {
        Ok(info) => {
            if info.is_srt && !info.initial_cues.is_empty() {
                let mut subs = state.subtitles.write().await;
                subs.media_path = Some(info.path.clone());
                subs.source_srt_path = Some(info.path.clone());
                subs.output_srt_path = None;
                subs.target_cps = cps;
                subs.cues = info.initial_cues.clone();
            } else {
                let mut subs = state.subtitles.write().await;
                subs.media_path = Some(info.path.clone());
            }
            Json(info).into_response()
        }
        Err(e) => json_err(StatusCode::BAD_REQUEST, e),
    }
}

#[derive(Deserialize)]
struct UploadQuery {
    filename: String,
    cps: Option<f64>,
}

async fn api_media_upload(
    State(state): State<AppState>,
    Query(q): Query<UploadQuery>,
    body: Body,
) -> Response {
    use tokio::io::AsyncWriteExt;

    let saved = match create_upload_dest(&state.uploads_dir, &q.filename).await {
        Ok(p) => p,
        Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
    };
    let mut file = match tokio::fs::File::create(&saved).await {
        Ok(f) => f,
        Err(e) => {
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("create file: {e}"),
            )
        }
    };
    let mut stream = body.into_data_stream();
    while let Some(chunk_res) = StreamExt::next(&mut stream).await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                let _ = tokio::fs::remove_file(&saved).await;
                return json_err(StatusCode::BAD_REQUEST, format!("upload stream error: {e}"));
            }
        };
        if let Err(e) = file.write_all(&chunk).await {
            let _ = tokio::fs::remove_file(&saved).await;
            return json_err(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("could not save uploaded file: {e}"),
            );
        }
    }
    if let Err(e) = file.flush().await {
        let _ = tokio::fs::remove_file(&saved).await;
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("could not flush uploaded file: {e}"),
        );
    }
    drop(file);

    let cps = q.cps.unwrap_or(6.0);
    match probe_media(&saved, cps).await {
        Ok(info) => {
            if info.is_srt && !info.initial_cues.is_empty() {
                let mut subs = state.subtitles.write().await;
                subs.media_path = Some(info.path.clone());
                subs.source_srt_path = Some(info.path.clone());
                subs.target_cps = cps;
                subs.cues = info.initial_cues.clone();
            }
            Json(info).into_response()
        }
        Err(e) => json_err(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

#[derive(Deserialize)]
struct LoadSubtitlesReq {
    source_path: Option<String>,
    translated_path: Option<String>,
    target_lang: Option<String>,
    source_lang: Option<String>,
    cps: Option<f64>,
}

async fn api_subtitles_load(
    State(state): State<AppState>,
    Json(req): Json<LoadSubtitlesReq>,
) -> Response {
    let src_cues = if let Some(ref sp) = req.source_path {
        match tokio::fs::read_to_string(sp).await {
            Ok(raw) => match parse_srt(&raw) {
                Ok(c) => c,
                Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
            },
            Err(e) => return json_err(StatusCode::BAD_REQUEST, format!("read source SRT: {e}")),
        }
    } else {
        Vec::new()
    };

    let tgt_cues = if let Some(ref tp) = req.translated_path {
        match tokio::fs::read_to_string(tp).await {
            Ok(raw) => match parse_srt(&raw) {
                Ok(c) => c,
                Err(e) => return json_err(StatusCode::BAD_REQUEST, e),
            },
            Err(e) => {
                return json_err(StatusCode::BAD_REQUEST, format!("read translated SRT: {e}"));
            }
        }
    } else {
        Vec::new()
    };

    let tgt_lang = req.target_lang.clone().unwrap_or_else(|| "ja".into());
    let cps = req.cps.unwrap_or_else(|| default_cps_for_lang(&tgt_lang));
    let paired = pair_cues(&src_cues, &tgt_cues, cps);

    let mut subs = state.subtitles.write().await;
    if let Some(sp) = req.source_path {
        subs.source_srt_path = Some(sp);
    }
    if let Some(tp) = req.translated_path {
        subs.output_srt_path = Some(tp);
    }
    if let Some(sl) = req.source_lang {
        subs.source_lang = sl;
    }
    subs.target_lang = tgt_lang;
    subs.target_cps = cps;
    subs.cues = paired.clone();

    Json(json!({
        "cues": paired,
        "count": paired.len(),
        "target_cps": cps,
    }))
    .into_response()
}

#[derive(Deserialize)]
struct UpdateCueReq {
    index: usize,
    source_text: Option<String>,
    translated_text: Option<String>,
    cps: Option<f64>,
}

async fn api_subtitles_update(
    State(state): State<AppState>,
    Json(req): Json<UpdateCueReq>,
) -> Response {
    let (updated, disk_writes) = {
        let mut subs = state.subtitles.write().await;
        let target_cps = req.cps.unwrap_or(subs.target_cps.max(1.0));
        let Some(pos) = subs.cues.iter().position(|c| c.index == req.index) else {
            return json_err(
                StatusCode::NOT_FOUND,
                format!("cue {} not found", req.index),
            );
        };
        let old = subs.cues[pos].clone();
        let source_edited = req.source_text.is_some();
        let translated_edited = req.translated_text.is_some();
        let updated = build_paired_cue(
            old.index,
            old.start,
            old.end,
            req.source_text.or(old.source_text),
            req.translated_text.or(old.translated_text),
            target_cps,
        );
        subs.cues[pos] = updated.clone();

        let mut writes: Vec<(String, Vec<u8>)> = Vec::new();
        if source_edited {
            if let Some(ref src_path) = subs.source_srt_path {
                let res = render_export(
                    &subs.cues,
                    &ExportOptions {
                        track: TrackSelection::Source,
                        ..ExportOptions::default()
                    },
                );
                writes.push((src_path.clone(), res.bytes));
            }
        }
        if translated_edited || source_edited {
            if let Some(ref out_path) = subs.output_srt_path {
                if subs.source_srt_path.as_deref() != Some(out_path.as_str()) || translated_edited {
                    let has_trans = subs.cues.iter().any(|c| c.translated_text.is_some());
                    let track = if has_trans {
                        TrackSelection::Translated
                    } else {
                        TrackSelection::Source
                    };
                    let res = render_export(
                        &subs.cues,
                        &ExportOptions {
                            track,
                            ..ExportOptions::default()
                        },
                    );
                    writes.push((out_path.clone(), res.bytes));
                }
            }
        }
        (updated, writes)
    };
    for (path, bytes) in disk_writes {
        if let Err(e) = tokio::fs::write(&path, &bytes).await {
            eprintln!("subs-rs-gui: failed to auto-save {path}: {e}");
        }
    }
    Json(updated).into_response()
}

async fn api_pipeline_start(
    State(state): State<AppState>,
    Json(req): Json<PipelineRequest>,
) -> Response {
    let subs_arc = Arc::clone(&state.subtitles);
    let media_path = req.media_path.clone();
    let src_lang = req.lang.clone();
    let tgt_lang = req.target_lang.clone();
    let target_cps = req
        .cps
        .unwrap_or_else(|| default_cps_for_lang(&req.target_lang));

    let on_complete = Arc::new(
        move |cues: Vec<PairedCue>, src_p: Option<String>, out_p: Option<String>| {
            if let Ok(mut subs) = subs_arc.try_write() {
                subs.media_path = Some(media_path.clone());
                subs.source_srt_path = src_p;
                subs.output_srt_path = out_p;
                subs.source_lang = src_lang.clone();
                subs.target_lang = tgt_lang.clone();
                subs.target_cps = target_cps;
                subs.cues = cues;
            }
        },
    );

    match state
        .pipeline
        .start(
            req,
            state.subs_bin.clone(),
            state.diarize_script.clone(),
            on_complete,
        )
        .await
    {
        Ok(st) => Json(st).into_response(),
        Err(e) => json_err(StatusCode::BAD_REQUEST, e),
    }
}

async fn api_pipeline_cancel(State(state): State<AppState>) -> Json<serde_json::Value> {
    let cancelled = state.pipeline.cancel().await;
    Json(json!({ "cancelled": cancelled }))
}

async fn api_pipeline_status(
    State(state): State<AppState>,
) -> Json<crate::pipeline::PipelineState> {
    Json(state.pipeline.snapshot().await)
}

async fn api_pipeline_events(
    State(state): State<AppState>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.events_tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|res| match res {
        Ok(ev) => serde_json::to_string(&ev)
            .ok()
            .map(|data| Ok(Event::default().data(data))),
        Err(_) => None,
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn api_export_preview(
    State(state): State<AppState>,
    Json(opts): Json<ExportOptions>,
) -> Json<serde_json::Value> {
    let subs = state.subtitles.read().await;
    let res = render_export(&subs.cues, &opts);
    let suggested = suggest_export_filename(
        subs.media_path.as_deref(),
        opts.track,
        &subs.source_lang,
        &subs.target_lang,
        opts.format,
    );
    Json(json!({
        "preview_text": res.preview_text,
        "byte_len": res.byte_len,
        "cue_count": res.cue_count,
        "suggested_filename": suggested,
    }))
}

#[derive(Deserialize)]
struct SaveExportReq {
    #[serde(flatten)]
    options: ExportOptions,
    output_dir: Option<String>,
}

async fn api_export_save(
    State(state): State<AppState>,
    Json(req): Json<SaveExportReq>,
) -> Response {
    let subs = state.subtitles.read().await;
    if subs.cues.is_empty() {
        return json_err(StatusCode::BAD_REQUEST, "No subtitles loaded to export");
    }
    let res = render_export(&subs.cues, &req.options);
    let filename = req
        .options
        .filename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            suggest_export_filename(
                subs.media_path.as_deref(),
                req.options.track,
                &subs.source_lang,
                &subs.target_lang,
                req.options.format,
            )
        });
    let safe_name = Path::new(&filename)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("subtitles.srt");
    let target_dir = req
        .output_dir
        .as_deref()
        .map(PathBuf::from)
        .or_else(|| {
            subs.media_path
                .as_deref()
                .and_then(|p| Path::new(p).parent().map(PathBuf::from))
        })
        .unwrap_or_else(|| state.workspace_dir.clone());
    let dest = target_dir.join(safe_name);
    if let Err(e) = tokio::fs::write(&dest, &res.bytes).await {
        return json_err(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("failed to write {}: {e}", dest.display()),
        );
    }
    Json(json!({
        "ok": true,
        "path": dest.to_string_lossy(),
        "byte_len": res.byte_len,
        "cue_count": res.cue_count,
    }))
    .into_response()
}

async fn api_export_download(
    State(state): State<AppState>,
    Json(opts): Json<ExportOptions>,
) -> Response {
    let subs = state.subtitles.read().await;
    let res = render_export(&subs.cues, &opts);
    let filename = opts
        .filename
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            suggest_export_filename(
                subs.media_path.as_deref(),
                opts.track,
                &subs.source_lang,
                &subs.target_lang,
                opts.format,
            )
        });
    let safe = filename.replace('"', "");
    (
        [
            (header::CONTENT_TYPE, opts.format.content_type().to_string()),
            (
                header::CONTENT_DISPOSITION,
                format!("attachment; filename=\"{safe}\""),
            ),
        ],
        res.bytes,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use http_body_util_fallback::collect_body;
    use tower::ServiceExt;

    mod http_body_util_fallback {
        use axum::body::Body;
        use futures_util::StreamExt;

        pub async fn collect_body(body: Body) -> Vec<u8> {
            let mut stream = body.into_data_stream();
            let mut out = Vec::new();
            while let Some(Ok(chunk)) = stream.next().await {
                out.extend_from_slice(&chunk);
            }
            out
        }
    }

    fn test_state_with_geek(geek_mode: bool) -> AppState {
        let (tx, _) = broadcast::channel(32);
        AppState {
            subs_bin: PathBuf::from("/usr/bin/true"),
            diarize_script: Some(PathBuf::from("/nonexistent/diarize_rttm.sh")),
            default_llm_url: "http://127.0.0.1:9931/v1".into(),
            workspace_dir: std::env::temp_dir(),
            uploads_dir: std::env::temp_dir()
                .join(format!("subs_gui_uploads_{}", std::process::id())),
            geek_mode,
            pipeline: Arc::new(PipelineManager::new(tx.clone())),
            subtitles: Arc::new(RwLock::new(WorkspaceSubtitles::default())),
            events_tx: tx,
        }
    }

    fn test_state() -> AppState {
        test_state_with_geek(false)
    }

    #[tokio::test]
    async fn health_and_static_assets_serve_ok() {
        let simple_app = build_router(test_state_with_geek(false));

        let resp = simple_app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let html = String::from_utf8(collect_body(resp.into_body()).await).unwrap();
        assert!(html.contains("SubMaker"));

        for path in ["/styles.css", "/app.js"] {
            let resp = simple_app
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }

        let resp = simple_app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&collect_body(resp.into_body()).await).unwrap();
        assert_eq!(body["ok"], true);
        assert_eq!(body["ui_mode"], "simple");

        let geek_app = build_router(test_state_with_geek(true));

        let resp = geek_app
            .clone()
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let html = String::from_utf8(collect_body(resp.into_body()).await).unwrap();
        assert!(html.contains("subs-rs Studio"));

        for path in ["/styles.css", "/app.js"] {
            let resp = geek_app
                .clone()
                .oneshot(Request::builder().uri(path).body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }

        let resp = geek_app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&collect_body(resp.into_body()).await).unwrap();
        assert_eq!(body["ok"], true);
        assert_eq!(body["ui_mode"], "geek");
    }

    #[tokio::test]
    async fn probe_update_and_export_preview_roundtrip() {
        let tmp = std::env::temp_dir().join(format!("subs_gui_api_{}.srt", std::process::id()));
        std::fs::write(
            &tmp,
            "1\n00:00:01,000 --> 00:00:03,000\nBonjour tout le monde.\n\n",
        )
        .unwrap();

        let app = build_router(test_state());
        let probe_body = serde_json::to_vec(&json!({ "path": tmp.to_string_lossy() })).unwrap();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/media/probe")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(probe_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let probe_json: serde_json::Value =
            serde_json::from_slice(&collect_body(resp.into_body()).await).unwrap();
        assert_eq!(probe_json["is_srt"], true);
        assert_eq!(probe_json["initial_cues"].as_array().unwrap().len(), 1);

        let update_body = serde_json::to_vec(&json!({
            "index": 1,
            "translated_text": "皆さん、こんにちは。"
        }))
        .unwrap();
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/subtitles/update")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(update_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        for fmt in ["srt", "ass", "vtt", "txt"] {
            let exp_body = serde_json::to_vec(&json!({
                "format": fmt,
                "track": "bilingual"
            }))
            .unwrap();
            let resp = app
                .clone()
                .oneshot(
                    Request::builder()
                        .method("POST")
                        .uri("/api/export/preview")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(exp_body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let exp_json: serde_json::Value =
                serde_json::from_slice(&collect_body(resp.into_body()).await).unwrap();
            assert_eq!(exp_json["cue_count"], 1);
            assert!(exp_json["preview_text"]
                .as_str()
                .unwrap()
                .contains("皆さん、こんにちは。"));
        }

        let _ = std::fs::remove_file(&tmp);
    }

    #[tokio::test]
    async fn subtitles_update_auto_saves_to_output_srt_path() {
        let dir = std::env::temp_dir().join(format!("subs_gui_autosave_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let out_srt = dir.join("movie.ja.srt");
        std::fs::write(&out_srt, "1\n00:00:01,000 --> 00:00:03,000\n古い字幕\n\n").unwrap();

        let state = test_state();
        {
            let mut subs = state.subtitles.write().await;
            subs.output_srt_path = Some(out_srt.to_string_lossy().into_owned());
            subs.cues = vec![build_paired_cue(
                1,
                1.0,
                3.0,
                Some("Old line".into()),
                Some("古い字幕".into()),
                6.0,
            )];
        }

        let app = build_router(state);
        let body = serde_json::to_vec(&json!({
            "index": 1,
            "translated_text": "新しい字幕"
        }))
        .unwrap();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/subtitles/update")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let disk = std::fs::read_to_string(&out_srt).unwrap();
        assert!(disk.contains("新しい字幕"), "got: {disk}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn media_upload_streams_beyond_default_2mb_limit() {
        let app = build_router(test_state());
        let payload = vec![b'a'; 2_500_000];
        let name = format!("subs_gui_upload_test_{}.bin", std::process::id());
        let uri = format!("/api/media/upload?filename={name}");
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header(header::CONTENT_TYPE, "application/octet-stream")
                    .body(Body::from(payload))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value =
            serde_json::from_slice(&collect_body(resp.into_body()).await).unwrap();
        assert_eq!(body["file_size"], 2_500_000);
        if let Some(p) = body["path"].as_str() {
            let _ = std::fs::remove_file(p);
        }
    }
}
