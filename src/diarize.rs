//! Speaker diarization to RTTM, run from Rust on Linux, macOS and Windows: no Bash, `flock` or
//! pre-installed Python.
//!
//! Each backend has its own venv (`~/.venvs/<name>`), created on first use with `uv` (found on
//! `PATH` or downloaded, see `tools.rs`), which also fetches a private Python. A file lock
//! (`<cache>/subs-rs/diarize-setup.lock`) keeps two runs from installing the same venv at once.
//! The backend's Python program (`scripts/diarize/*.py`, built into the binary) then writes the
//! RTTM. Child output is passed straight through, so the CLI and the GUI log show it line by line.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use crate::{deps, gpu, models, tools, TimeRange};

const NEMOTRON_MODEL: &str = "nvidia/Nemotron-3-Diarization";
const DIARIZEN_MODEL: &str = "BUT-FIT/diarizen-wavlm-large-s80-md-v2";
const DIARIZEN_REPO: &str = "https://github.com/BUTSpeechFIT/DiariZen.git";
/// Pinned DiariZen commit (main as of 2026-08-04) so installs stay reproducible.
const DIARIZEN_REF: &str = "844f5555b0a98acd0931511fc641a8c5b8ba92c7";
const PYTORCH_WHL: &str = "https://download.pytorch.org/whl";

/// One diarization backend.
pub struct Backend {
    pub name: &'static str,
    /// Environment variable overriding the venv folder, and its default under `~/.venvs`.
    venv_env: &'static str,
    venv_dir: &'static str,
    /// Environment variable naming a Python to use instead of the venv's.
    python_env: &'static str,
    py_version: &'static str,
    /// Python statement that succeeds once the backend is installed.
    check: &'static str,
    script_name: &'static str,
    script: &'static str,
    /// Uses the GPU (takes the shared GPU lock and unloads local llama-swap first).
    gpu: bool,
}

pub const BACKENDS: [Backend; 4] = [
    Backend {
        name: "nemotron",
        venv_env: "NEMOTRON_VENV",
        venv_dir: "nemotron",
        python_env: "NEMOTRON_PYTHON",
        py_version: "3.12",
        check: "import numpy, torch; from transformers import \
                Nemotron3DiarizationForAudioFrameClassification",
        script_name: "diarize_nemotron.py",
        script: include_str!("../scripts/diarize/diarize_nemotron.py"),
        gpu: true,
    },
    Backend {
        name: "diarizen",
        venv_env: "DIARIZEN_VENV",
        venv_dir: "diarizen",
        python_env: "DIARIZEN_PYTHON",
        // torch 2.1.1, which DiariZen pins, ships wheels for Python 3.8-3.11 only.
        py_version: "3.10",
        check: "import torch; from diarizen.pipelines.inference import DiariZenPipeline",
        script_name: "diarize_diarizen.py",
        script: include_str!("../scripts/diarize/diarize_diarizen.py"),
        gpu: true,
    },
    Backend {
        name: "sherpa-onnx",
        venv_env: "SHERPA_VENV",
        venv_dir: "sherpa-onnx",
        python_env: "SHERPA_PYTHON",
        py_version: "3.12",
        check: "import numpy, sherpa_onnx",
        script_name: "diarize_sherpa_onnx.py",
        script: include_str!("../scripts/diarize/diarize_sherpa_onnx.py"),
        gpu: false,
    },
    Backend {
        // Legacy: the gated pyannote model needs HF_TOKEN, so it is never installed for you.
        name: "pyannote",
        venv_env: "PYANNOTE_VENV",
        venv_dir: "pyannote",
        python_env: "PYANNOTE_PYTHON",
        py_version: "3.12",
        check: "import torch, torchaudio, pyannote.audio",
        script_name: "diarize_pyannote.py",
        script: include_str!("../scripts/diarize/diarize_pyannote.py"),
        gpu: true,
    },
];

pub fn backend(name: &str) -> Result<&'static Backend, String> {
    BACKENDS
        .iter()
        .find(|b| b.name.eq_ignore_ascii_case(name.trim()))
        .ok_or_else(|| {
            format!("unknown diarization backend '{name}' (expected: nemotron, diarizen, sherpa-onnx, or pyannote)")
        })
}

/// The backend's venv folder: `$<NAME>_VENV`, else `~/.venvs/<name>`.
pub fn venv_dir(b: &Backend) -> PathBuf {
    if let Some(p) = std::env::var_os(b.venv_env).filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    dirs::home_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(".venvs")
        .join(b.venv_dir)
}

/// The Python inside a venv: `bin/python` on Linux and macOS, `Scripts\python.exe` on Windows.
pub fn venv_python(venv: &Path) -> PathBuf {
    if cfg!(windows) {
        venv.join("Scripts").join("python.exe")
    } else {
        venv.join("bin").join("python")
    }
}

/// The Python that runs a backend: `$<NAME>_PYTHON`, else the venv's. For pyannote, which is never
/// installed for you, a `python3`/`python` on `PATH` when its venv does not exist.
pub fn backend_python(b: &Backend) -> PathBuf {
    if let Some(p) = std::env::var_os(b.python_env).filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    let py = venv_python(&venv_dir(b));
    if b.name == "pyannote" && !py.is_file() {
        if let Some(sys) = tools::find_on_path("python3").or_else(|| tools::find_on_path("python"))
        {
            return sys;
        }
    }
    py
}

fn is_ready(b: &Backend) -> bool {
    let py = backend_python(b);
    Command::new(&py)
        .args(["-c", b.check])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// How to install a backend.
#[derive(Clone, Debug, Default)]
pub struct SetupOpts {
    /// CPU-only PyTorch wheels.
    pub cpu: bool,
    /// Force a PyTorch wheel index (or `pypi`).
    pub torch_index: Option<String>,
    /// Never download or install; fail if something is missing.
    pub offline: bool,
    /// Model to pre-download for nemotron/diarizen (default: the backend's model).
    pub model: Option<String>,
    /// Pre-download the model weights during setup.
    pub prefetch: bool,
}

/// Make sure the backend's venv is installed, installing it once if needed (`setup_only` runs
/// stop here). Concurrent callers wait on a file lock and then find it ready.
pub fn ensure_backend(b: &Backend, opts: &SetupOpts) -> Result<(), String> {
    if b.name == "pyannote" || is_ready(b) {
        return Ok(());
    }
    if opts.offline {
        return Err(format!(
            "the {} diarization environment is not installed and --offline is set \
             (install it with: subs-rs --prepare --diarize --diarize-backend {})",
            b.name, b.name
        ));
    }
    let lock_target = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("subs-rs")
        .join("diarize-setup");
    let _lock = models::lock_for(&lock_target, "another diarization setup")?;
    if is_ready(b) {
        return Ok(());
    }
    println!(
        "==> Setting up the {} diarization environment (one-time download and install; this can \
         take several minutes) ...",
        b.name
    );
    install(b, opts)?;
    if !is_ready(b) {
        return Err(format!(
            "setup finished but the {} environment still does not import",
            b.name
        ));
    }
    println!("==> {} diarization environment ready", b.name);
    Ok(())
}

/// Run a setup command with its output shown live.
fn run_step(cmd: &mut Command, what: &str) -> Result<(), String> {
    let status = cmd
        .stdin(Stdio::null())
        .status()
        .map_err(|e| format!("could not run {what}: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{what} failed ({status})"))
    }
}

fn install(b: &Backend, opts: &SetupOpts) -> Result<(), String> {
    let uv = tools::resolve_uv(false)?;
    let venv = venv_dir(b);
    let py = venv_python(&venv);
    if !py.is_file() {
        if let Some(parent) = venv.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
        }
        println!(
            "==> Creating Python {} venv with uv: {}",
            b.py_version,
            venv.display()
        );
        run_step(
            Command::new(&uv)
                .args(["venv", "--seed", "--python", b.py_version])
                .arg(&venv),
            "uv venv",
        )?;
    }
    let pip = |args: &[&str]| -> Result<(), String> {
        run_step(
            Command::new(&uv)
                .args(["pip", "install", "--python"])
                .arg(&py)
                .args(args),
            "uv pip install",
        )
    };
    let install_torch = |index: &str, pkgs: &[&str]| -> Result<(), String> {
        if index == "pypi" {
            return pip(pkgs);
        }
        let mut args = pkgs.to_vec();
        args.extend(["--index-url", index]);
        pip(&args).or_else(|e| {
            println!("==> PyTorch index {index} failed ({e}); falling back to PyPI wheels");
            pip(pkgs)
        })
    };
    let python = |code: &str, env: &[(&str, &str)]| -> Result<(), String> {
        let mut cmd = Command::new(&py);
        cmd.args(["-c", code]).envs(env.iter().copied());
        run_step(&mut cmd, "the installation check")
    };

    match b.name {
        "sherpa-onnx" => {
            println!("==> Installing sherpa-onnx (CPU)");
            pip(&["sherpa-onnx", "numpy"])?;
        }
        "nemotron" => {
            let index = opts
                .torch_index
                .clone()
                .unwrap_or_else(|| pick_torch_index(opts.cpu));
            println!("==> Installing current PyTorch ({index})");
            install_torch(&index, &["torch"])?;
            println!("==> Installing Hugging Face Transformers (Nemotron 3 Diarization support)");
            pip(&["transformers>=5.27.1", "numpy"])?;
            println!("==> Checking the installation");
            python(
                "import torch\nfrom transformers import Nemotron3DiarizationForAudioFrameClassification\n\
                 cuda = torch.cuda.is_available()\n\
                 print(f'   torch {torch.__version__} | GPU: {cuda}')",
                &[],
            )?;
            if opts.prefetch {
                let model = opts.model.clone().unwrap_or_else(|| default_model(b));
                println!("==> Downloading {model} (public, no token; ~400 MB)");
                python(
                    "import os\nfrom transformers import AutoModelForAudioFrameClassification, AutoProcessor\n\
                     AutoProcessor.from_pretrained(os.environ['DIAR_MODEL'])\n\
                     AutoModelForAudioFrameClassification.from_pretrained(os.environ['DIAR_MODEL'])\n\
                     print('   ok')",
                    &[("DIAR_MODEL", &model)],
                )?;
            }
        }
        "diarizen" => {
            let git = tools::find_on_path("git").ok_or(
                "DiariZen is installed from its Git repository, so it needs git (Windows: winget \
                 install Git.Git; macOS: xcode-select --install; Linux: your package manager). \
                 The default nemotron backend does not need git.",
            )?;
            let src = std::env::var_os("DIARIZEN_SRC")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    dirs::data_local_dir()
                        .unwrap_or_else(std::env::temp_dir)
                        .join("subs-rs")
                        .join("DiariZen")
                });
            if !src.join(".git").exists() {
                println!("==> Cloning DiariZen into {}", src.display());
                if let Some(parent) = src.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                run_step(
                    Command::new(&git)
                        .args(["clone", "--quiet", DIARIZEN_REPO])
                        .arg(&src),
                    "git clone",
                )?;
            }
            let in_src = |args: &[&str], what: &str| {
                run_step(Command::new(&git).arg("-C").arg(&src).args(args), what)
            };
            if in_src(&["fetch", "--quiet", "origin", DIARIZEN_REF], "git fetch").is_err() {
                in_src(&["fetch", "--quiet", "origin"], "git fetch")?;
            }
            in_src(&["checkout", "--quiet", DIARIZEN_REF], "git checkout")?;
            // pyannote-audio is a Git submodule of DiariZen.
            in_src(
                &["submodule", "update", "--init", "--recursive", "--quiet"],
                "git submodule update",
            )?;
            let index = opts.torch_index.clone().unwrap_or_else(|| {
                format!("{PYTORCH_WHL}/{}", if opts.cpu { "cpu" } else { "cu121" })
            });
            println!("==> Installing PyTorch 2.1.1 ({index}), as DiariZen pins");
            install_torch(&index, &["torch==2.1.1", "torchaudio==2.1.1"])?;
            println!("==> Installing DiariZen and its bundled pyannote.audio fork");
            let constraints = src.join("constraints.txt");
            let c = constraints.to_string_lossy().into_owned();
            let pa = src.join("pyannote-audio").to_string_lossy().into_owned();
            let s = src.to_string_lossy().into_owned();
            pip(&[
                "-c",
                &c,
                "numpy==1.26.4",
                "accelerate==1.6.0",
                "einops",
                "scipy",
                "librosa",
                "soundfile",
                "toml",
                "tqdm",
                "torchinfo",
                "psutil",
                "pandas",
                "pyyaml",
                "h5py",
                "joblib",
            ])?;
            pip(&["-c", &c, "-e", &pa])?;
            pip(&["-c", &c, "--no-deps", "-e", &s])?;
            println!("==> Checking the installation");
            python(
                "import torch\nfrom diarizen.pipelines.inference import DiariZenPipeline\n\
                 print(f'   torch {torch.__version__} | CUDA: {torch.cuda.is_available()}')",
                &[],
            )?;
            if opts.prefetch {
                let model = opts.model.clone().unwrap_or_else(|| default_model(b));
                println!(
                    "==> Downloading {model} and the speaker-embedding model (public, no token)"
                );
                python(
                    "import os\nfrom huggingface_hub import hf_hub_download, snapshot_download\n\
                     print('  ', snapshot_download(os.environ['DIAR_MODEL']))\n\
                     print('  ', hf_hub_download('pyannote/wespeaker-voxceleb-resnet34-LM', 'pytorch_model.bin'))",
                    &[("DIAR_MODEL", &model)],
                )?;
            }
        }
        other => {
            return Err(format!(
                "the {other} backend is not installed automatically"
            ))
        }
    }
    Ok(())
}

fn default_model(b: &Backend) -> String {
    let (env, default) = match b.name {
        "diarizen" => ("DIARIZEN_MODEL", DIARIZEN_MODEL),
        _ => ("NEMOTRON_MODEL", NEMOTRON_MODEL),
    };
    std::env::var(env)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| default.into())
}

/// The PyTorch wheel index for this machine: CPU wheels with `cpu` or without an NVIDIA driver,
/// otherwise the build matching the CUDA version `nvidia-smi` reports (15 s timeout).
pub fn pick_torch_index(cpu: bool) -> String {
    if cpu {
        return format!("{PYTORCH_WHL}/cpu");
    }
    if cfg!(target_os = "macos") {
        return "pypi".into(); // PyPI's macOS wheels include Apple Silicon MPS support
    }
    let smi =
        tools::find_on_path("nvidia-smi").map(|p| run_with_timeout(&p, Duration::from_secs(15)));
    let (index, warning) =
        torch_index_for(std::env::consts::OS, smi.as_ref().map(|o| o.as_deref()));
    if let Some(w) = warning {
        eprintln!("!!  {w}");
    }
    index
}

/// `nvidia_smi`: `None` when it is not installed, `Some(None)` when it failed or hung,
/// `Some(Some(text))` with its output. Returns the index and a warning to show.
pub fn torch_index_for(os: &str, nvidia_smi: Option<Option<&str>>) -> (String, Option<String>) {
    let cpu = format!("{PYTORCH_WHL}/cpu");
    let cu128 = format!("{PYTORCH_WHL}/cu128");
    let Some(out) = nvidia_smi else {
        return (
            cpu,
            Some("nvidia-smi not found (no NVIDIA driver?); installing CPU PyTorch. Use --torch-index to override.".into()),
        );
    };
    let version = out.and_then(|text| {
        let rest = &text[text.find("CUDA Version:")? + "CUDA Version:".len()..];
        let v: String = rest
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit() || *c == '.')
            .collect();
        let mut parts = v.split('.');
        let major: u32 = parts.next()?.parse().ok()?;
        let minor: u32 = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
        Some((major, minor))
    });
    match version {
        None => (
            cu128,
            Some("Could not read a CUDA version from nvidia-smi; installing CUDA 12.8 PyTorch. Use --torch-index or --cpu to override.".into()),
        ),
        // PyPI's default Linux wheels are the newest CUDA build; on Windows they are CPU-only, and
        // the CUDA 12.8 wheels also run on CUDA 13 drivers.
        Some((major, _)) if major >= 13 && os == "linux" => ("pypi".into(), None),
        Some((major, _)) if major >= 12 => (cu128, None),
        Some((11, minor)) => (
            format!("{PYTORCH_WHL}/cu118"),
            Some(format!("NVIDIA driver supports CUDA 11.{minor} only; update the driver for current PyTorch. Trying CUDA 11.8 wheels.")),
        ),
        Some((major, minor)) => (
            cpu,
            Some(format!("nvidia-smi reports CUDA {major}.{minor}, which current PyTorch does not support; installing CPU PyTorch.")),
        ),
    }
}

/// Run a program and return its stdout, or `None` if it failed or ran past `limit`.
fn run_with_timeout(program: &Path, limit: Duration) -> Option<String> {
    let mut child = Command::new(program)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let t0 = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut out = String::new();
                std::io::Read::read_to_string(child.stdout.as_mut()?, &mut out).ok()?;
                return status.success().then(|| out.replace('\0', ""));
            }
            Ok(None) if t0.elapsed() < limit => std::thread::sleep(Duration::from_millis(50)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// One diarization job.
#[derive(Clone, Debug)]
pub struct RunOpts {
    pub media: PathBuf,
    pub out: PathBuf,
    pub audio_stream: Option<usize>,
    pub range: TimeRange,
    pub backend: String,
    pub min_speakers: Option<u32>,
    pub max_speakers: Option<u32>,
    /// auto, cuda, mps, or cpu.
    pub device: String,
    pub model: Option<String>,
    pub batch_size: u32,
    pub cluster_threshold: f32,
    pub llm_url: String,
    pub no_unload_llm: bool,
    pub setup: SetupOpts,
}

/// Write the backend's Python program to `<cache>/subs-rs/python/`, keeping an identical copy.
fn script_path(b: &Backend) -> Result<PathBuf, String> {
    let dir = dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("subs-rs")
        .join("python");
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    let path = dir.join(b.script_name);
    if std::fs::read_to_string(&path).ok().as_deref() != Some(b.script) {
        let part = dir.join(format!("{}.{}.part", b.script_name, std::process::id()));
        std::fs::write(&part, b.script)
            .and_then(|()| std::fs::rename(&part, &path))
            .map_err(|e| format!("could not write {}: {e}", path.display()))?;
    }
    Ok(path)
}

/// Removes a temporary folder when dropped.
struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Diarize `opts.media` into the RTTM file `opts.out`, installing the backend first if needed.
pub fn run(opts: &RunOpts) -> Result<(), String> {
    let b = backend(&opts.backend)?;
    let device = opts.device.trim().to_ascii_lowercase();
    if !matches!(device.as_str(), "auto" | "cuda" | "mps" | "cpu") {
        return Err(format!(
            "unsupported diarization device '{}' (expected: auto, cuda, mps, or cpu)",
            opts.device
        ));
    }
    if opts.model.is_some() && !matches!(b.name, "nemotron" | "diarizen") {
        return Err("--diarize-model applies to the nemotron and diarizen backends only".into());
    }
    if b.name == "pyannote" && std::env::var("HF_TOKEN").map_or(true, |t| t.trim().is_empty()) {
        return Err(
            "HF_TOKEN must be set for pyannote/speaker-diarization-3.1 (the default \
                    nemotron backend needs no token)"
                .into(),
        );
    }
    ensure_backend(b, &opts.setup)?;
    let ffmpeg = deps::resolve_ffmpeg(opts.setup.offline)?;

    let keep_wav = std::env::var_os("SUBS_RS_KEEP_WAV").is_some_and(|v| !v.is_empty() && v != "0");
    let (wav, _tmp) = if keep_wav {
        (opts.media.with_extension("16k.wav"), None)
    } else {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos());
        let dir =
            std::env::temp_dir().join(format!("subs-rs-diarize-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("could not create {}: {e}", dir.display()))?;
        (dir.join("audio.wav"), Some(TempDir(dir)))
    };

    println!("==> Extracting 16 kHz mono WAV with ffmpeg ...");
    let mut cmd = Command::new(&ffmpeg);
    cmd.args(["-nostdin", "-loglevel", "error", "-y"]);
    if opts.range.start > 0.0 {
        cmd.args(["-ss", &format!("{:.3}", opts.range.start)]);
    }
    cmd.arg("-i").arg(&opts.media);
    if let Some(idx) = opts.audio_stream {
        cmd.args(["-map", &format!("0:a:{idx}")]);
    }
    if let Some(d) = opts.range.duration {
        cmd.args(["-t", &format!("{d:.3}")]);
    }
    cmd.args(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(&wav);
    run_step(&mut cmd, "ffmpeg")?;

    // Never share the GPU with Whisper or llama-swap: take the shared GPU lock first.
    let _gpu = (b.gpu && device != "cpu").then(|| {
        let guard = gpu::acquire_lock_only();
        if !opts.no_unload_llm {
            gpu::unload_llama_swap(&opts.llm_url, None);
        }
        guard
    });

    let model = opts.model.clone().unwrap_or_else(|| default_model(b));
    match b.name {
        "nemotron" => println!(
            "==> Running Nemotron 3 Diarization ({model}) -> {} ...",
            opts.out.display()
        ),
        "diarizen" => println!(
            "==> Running DiariZen diarization ({model}) -> {} ...",
            opts.out.display()
        ),
        "sherpa-onnx" => println!(
            "==> Running sherpa-onnx diarization (CPU) -> {} ...",
            opts.out.display()
        ),
        _ => println!(
            "==> Running pyannote.audio diarization -> {} ...",
            opts.out.display()
        ),
    }
    let uri = opts
        .media
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".into());
    let mut cmd = Command::new(backend_python(b));
    cmd.arg("-u")
        .arg(script_path(b)?)
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("DIAR_WAV", &wav)
        .env("DIAR_OUT", &opts.out)
        .env("DIAR_URI", uri)
        .env(
            "DIAR_MIN_SPK",
            opts.min_speakers.map(|n| n.to_string()).unwrap_or_default(),
        )
        .env(
            "DIAR_MAX_SPK",
            opts.max_speakers.map(|n| n.to_string()).unwrap_or_default(),
        )
        .env("DIAR_DEVICE", &device)
        .env("DIAR_MODEL", &model)
        .env("DIAR_BATCH", opts.batch_size.max(1).to_string())
        .env("DIAR_THRESHOLD", opts.cluster_threshold.to_string())
        .env(
            "DIAR_MODEL_DIR",
            std::env::var_os("SHERPA_MODEL_DIR")
                .filter(|p| !p.is_empty())
                .map(PathBuf::from)
                .unwrap_or_else(|| {
                    dirs::cache_dir()
                        .unwrap_or_else(std::env::temp_dir)
                        .join("subs-rs")
                        .join("sherpa-onnx")
                }),
        );
    if opts.setup.offline {
        cmd.env("SUBS_RS_OFFLINE", "1").env("HF_HUB_OFFLINE", "1");
    }
    if b.name == "diarizen" && device == "cpu" {
        // DiariZenPipeline always picks cuda:0 when it is visible.
        cmd.env("CUDA_VISIBLE_DEVICES", "");
    }
    run_step(&mut cmd, &format!("{} diarization", b.name))?;

    if opts.range.start > 0.0 {
        let text = std::fs::read_to_string(&opts.out)
            .map_err(|e| format!("could not read {}: {e}", opts.out.display()))?;
        std::fs::write(&opts.out, shift_rttm(&text, opts.range.start))
            .map_err(|e| format!("could not write {}: {e}", opts.out.display()))?;
    }
    println!("==> Wrote RTTM: {}", opts.out.display());
    Ok(())
}

/// Shift every `SPEAKER` line's onset by `offset` seconds, so an RTTM made from a `--start` clip
/// lines up with the whole media.
pub fn shift_rttm(text: &str, offset: f64) -> String {
    let mut out = String::with_capacity(text.len() + 64);
    for line in text.lines() {
        let mut f: Vec<String> = line.split_whitespace().map(str::to_string).collect();
        if f.len() >= 8 && f[0] == "SPEAKER" {
            if let Ok(t) = f[3].parse::<f64>() {
                f[3] = format!("{:.3}", t + offset);
            }
            out.push_str(&f.join(" "));
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_index_follows_nvidia_smi() {
        let smi = |v: &str| {
            format!("| NVIDIA-SMI 580.95   Driver Version: 580.95   CUDA Version: {v}     |")
        };
        let idx = |os: &str, out: Option<Option<&str>>| torch_index_for(os, out).0;
        assert!(idx("linux", None).ends_with("/cpu"));
        assert!(idx("linux", Some(None)).ends_with("/cu128"));
        assert!(idx("linux", Some(Some("garbage N/A"))).ends_with("/cu128"));
        assert_eq!(idx("linux", Some(Some(&smi("13.0")))), "pypi");
        assert!(idx("windows", Some(Some(&smi("13.0")))).ends_with("/cu128"));
        assert!(idx("linux", Some(Some(&smi("12.6")))).ends_with("/cu128"));
        assert!(idx("linux", Some(Some(&smi("11.8")))).ends_with("/cu118"));
        assert!(idx("linux", Some(Some(&smi("10.2")))).ends_with("/cpu"));
    }

    #[test]
    fn backends_and_venv_paths() {
        assert_eq!(backend("Nemotron").unwrap().name, "nemotron");
        assert!(backend("tdrz").is_err());
        let b = backend("sherpa-onnx").unwrap();
        assert!(venv_dir(b).ends_with(Path::new(".venvs").join("sherpa-onnx")));
        let py = venv_python(Path::new("v"));
        if cfg!(windows) {
            assert_eq!(py, Path::new("v").join("Scripts").join("python.exe"));
        } else {
            assert_eq!(py, Path::new("v").join("bin").join("python"));
        }
        // Every backend ships its Python program.
        assert!(BACKENDS.iter().all(|b| b.script.contains("DIAR_OUT")));
    }

    #[test]
    fn rttm_shift_moves_onsets_only() {
        let text = "SPEAKER film 1 1.500 2.000 <NA> <NA> speaker_00 <NA> <NA>\nnot rttm\n";
        let shifted = shift_rttm(text, 600.0);
        assert_eq!(
            shifted,
            "SPEAKER film 1 601.500 2.000 <NA> <NA> speaker_00 <NA> <NA>\nnot rttm\n"
        );
    }

    #[test]
    fn offline_setup_fails_fast_with_the_prepare_hint() {
        let b = backend("sherpa-onnx").unwrap();
        std::env::set_var("SHERPA_PYTHON", "/nonexistent/python");
        let err = ensure_backend(
            b,
            &SetupOpts {
                offline: true,
                ..Default::default()
            },
        )
        .unwrap_err();
        std::env::remove_var("SHERPA_PYTHON");
        assert!(
            err.contains("--offline") && err.contains("--prepare --diarize"),
            "{err}"
        );
    }
}
