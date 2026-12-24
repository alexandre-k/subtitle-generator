mod api;
mod media;
mod pipeline;
mod srt;
mod system;

use api::{build_router, AppState, WorkspaceSubtitles};
use clap::Parser;
use pipeline::PipelineManager;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use tokio::sync::{broadcast, RwLock};

#[derive(Parser)]
#[command(
    name = "subs-rs-gui",
    about = "Local web studio GUI for subs-rs (GPU subtitle generator & LLM translator)"
)]
struct Cli {
    /// Interface to bind the local HTTP server to
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port for the local web UI
    #[arg(short, long, default_value_t = 8765)]
    port: u16,
    /// Path to the subs-rs CLI binary (default: next to this program, then ~/.local/bin/subs-rs,
    /// target/release/subs-rs, or subs-rs on PATH)
    #[arg(long)]
    subs_bin: Option<PathBuf>,
    /// Diarize with this script (e.g. scripts/diarize_rttm.sh, run with bash) instead of
    /// `subs-rs --diarize-only` (the default, which needs no Bash and works on Windows)
    #[arg(long)]
    diarize_script: Option<PathBuf>,
    /// Default OpenAI-compatible LLM base URL (default: $LLM_URL or http://127.0.0.1:${LLM_PORT:-9931}/v1)
    #[arg(long)]
    llm_url: Option<String>,
    /// Do not open the default browser automatically on startup
    #[arg(long)]
    no_open: bool,
    /// Launch the original full-featured subs-rs Studio UI instead of SubMaker
    #[arg(long)]
    geek: bool,
    /// Launch the simplified SubMaker UI (overrides --features geek build default)
    #[arg(long, conflicts_with = "geek")]
    simple: bool,
}

fn find_subs_bin(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    let exe = format!("subs-rs{}", std::env::consts::EXE_SUFFIX);
    // Release archives ship subs-rs next to subs-rs-gui.
    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
    {
        let beside = dir.join(&exe);
        if beside.is_file() {
            return beside;
        }
    }
    if let Some(home) = dirs::home_dir() {
        let local = home.join(".local").join("bin").join(&exe);
        if local.is_file() {
            return local;
        }
    }
    for rel in ["target/release", "../target/release"] {
        let p = PathBuf::from(rel).join(&exe);
        if p.is_file() {
            return std::fs::canonicalize(&p).unwrap_or(p);
        }
    }
    PathBuf::from(exe)
}

fn detect_workspace_dir() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.file_name().is_some_and(|n| n == "gui")
        && cwd.parent().is_some_and(|p| p.join("Cargo.toml").is_file())
    {
        return cwd.parent().unwrap().to_path_buf();
    }
    cwd
}

fn resolve_geek_mode(geek: bool, simple: bool, default_geek: bool) -> bool {
    if geek {
        true
    } else if simple {
        false
    } else {
        default_geek
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let subs_bin = find_subs_bin(cli.subs_bin);
    let diarize_script = cli.diarize_script;
    let default_llm_url = cli
        .llm_url
        .map(|u| system::normalize_base_url(&u))
        .unwrap_or_else(system::default_llm_url);
    let workspace_dir = detect_workspace_dir();
    let uploads_dir = media::default_uploads_dir();

    let geek_mode = resolve_geek_mode(cli.geek, cli.simple, cfg!(feature = "geek"));

    let (events_tx, _) = broadcast::channel(256);
    let state = AppState {
        subs_bin: subs_bin.clone(),
        diarize_script: diarize_script.clone(),
        default_llm_url: default_llm_url.clone(),
        workspace_dir,
        uploads_dir: uploads_dir.clone(),
        geek_mode,
        pipeline: Arc::new(PipelineManager::new(events_tx.clone())),
        subtitles: Arc::new(RwLock::new(WorkspaceSubtitles {
            source_lang: "auto".into(),
            target_lang: "ja".into(),
            target_cps: 6.0,
            ..WorkspaceSubtitles::default()
        })),
        events_tx,
    };

    let addr: SocketAddr = format!("{}:{}", cli.host, cli.port)
        .parse()
        .unwrap_or_else(|e| {
            eprintln!("subs-rs-gui: invalid bind address: {e}");
            std::process::exit(1);
        });

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .unwrap_or_else(|e| {
            eprintln!("subs-rs-gui: failed to bind {addr}: {e}");
            std::process::exit(1);
        });

    let url = format!("http://{addr}");
    if geek_mode {
        println!("subs-rs Studio running at {url}");
        println!("  UI mode        : subs-rs Studio (geek)");
    } else {
        println!("SubMaker running at {url}");
        println!("  UI mode        : SubMaker (simple)  [pass --geek for subs-rs Studio]");
    }
    println!("  subs-rs binary : {}", subs_bin.display());
    match &diarize_script {
        Some(p) => println!("  diarize script : {}", p.display()),
        None => println!("  diarization    : {} --diarize-only", subs_bin.display()),
    }
    println!("  default LLM    : {default_llm_url}");
    println!("  uploads dir    : {}", uploads_dir.display());

    if !cli.no_open {
        let mut opener = if cfg!(target_os = "macos") {
            Command::new("open")
        } else if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.args(["/C", "start", ""]);
            c
        } else {
            Command::new("xdg-open")
        };
        let _ = opener
            .arg(&url)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
    }

    let app = build_router(state);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            let _ = tokio::signal::ctrl_c().await;
            println!(
                "\nShutting down {}...",
                if geek_mode {
                    "subs-rs Studio"
                } else {
                    "SubMaker"
                }
            );
        })
        .await
        .unwrap_or_else(|e| {
            eprintln!("subs-rs-gui: server error: {e}");
            std::process::exit(1);
        });
}
