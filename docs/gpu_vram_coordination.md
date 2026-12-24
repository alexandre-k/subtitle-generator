# GPU VRAM Coordination (`subs-rs`, `diarize_rttm.sh`, `llama-swap`, and `llm tui`)

On laptops and workstations with a single 4 GB–8 GB GPU (such as an RTX 3050 Ti 4 GB), running `whisper.cpp` (CUDA), the diarizer (Nemotron, DiariZen or `pyannote.audio`, PyTorch CUDA), and local LLMs via `llama-swap` (`llama-server`) concurrently causes immediate out-of-memory failures (`cudaMalloc failed: out of memory`).

`subs-rs` and `scripts/diarize_rttm.sh` automate GPU VRAM handoff using two lightweight, zero-daemon primitives:

1. **Cross-process advisory lock (`flock`)** on a shared lock file (`$HOME/.cache/subs-rs/gpu-vram.lock`, overridable via `SUBS_RS_GPU_LOCK`).
2. **Synchronous `llama-swap` HTTP unload** (`POST /api/models/unload`, fallback `GET /unload`, polling `GET /running` until empty) before Whisper or the diarizer allocates GPU memory.

---

## Why Synchronous HTTP Unload + `flock` (Instead of an Event Bus)

- **Synchronous VRAM confirmation:** `whisper.cpp` cannot allocate CUDA buffers until the `llama-server` child process has exited and the driver has reclaimed VRAM. Fire-and-forget events introduce race conditions unless you rebuild request/ack/timeout logic on top of the broker.
- **Crash-safe locking:** OS advisory file locks (`std::fs::File::lock` / `flock(2)`) are automatically released by the kernel on normal exit, `SIGINT`, panic, or `SIGKILL` — there is no stale lock file or stuck broker state to clean up.
- **Host + Distrobox transparency:** Placing the default lock under `$HOME/.cache/subs-rs/gpu-vram.lock` guarantees that host processes (`scripts/diarize_rttm.sh`, `llm tui`) and containerized `subs-rs` inside Distrobox `cuda-dev` lock the exact same inode.

---

## End-to-End VRAM Lifecycle

```text
[1] diarize_rttm.sh (host, PyTorch CUDA)
      ├─ Acquire flock($HOME/.cache/subs-rs/gpu-vram.lock)
      ├─ If local llama-swap has running models: POST /api/models/unload -> poll GET /running until []
      ├─ Run Nemotron / DiariZen / pyannote.audio on CUDA -> write movie.rttm
      └─ Exit -> PyTorch frees VRAM, kernel releases flock

[2] subs-rs (cuda-dev container, Whisper CUDA)
      ├─ Acquire GpuVramGuard (flock($HOME/.cache/subs-rs/gpu-vram.lock))
      ├─ If local llama-swap has running models:
      │    ├─ (optional --pause-llm) POST /api/models/pause
      │    └─ POST /api/models/unload (fallback GET /unload) -> poll GET /running until [] + 200ms settle
      ├─ Load WhisperContext + WhisperState on GPU -> Pass 1 + Pass 2 gap rescue
      ├─ Drop WhisperState -> Drop WhisperContext (Whisper VRAM freed)
      └─ Drop GpuVramGuard -> (if --pause-llm) POST /api/models/resume -> release flock

[3] subs-rs --to <lang> (local llama-swap translation & shortening)
      ├─ Acquire flock($HOME/.cache/subs-rs/gpu-vram.lock) (blocks new GPU jobs mid-translation)
      ├─ Translate & shorten via llama-swap /v1/chat/completions
      ├─ (optional --unload-llm-after) POST /api/models/unload -> poll GET /running until []
      └─ Release flock
```

---

## `llama-swap` HTTP Control Endpoints Used

Given `--llm-url` (default `$LLM_URL` or `http://127.0.0.1:${LLM_PORT:-9931}/v1`), `subs-rs` strips `/v1` to obtain the server root (e.g. `http://127.0.0.1:9931`):

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/running` | `GET` | Returns `{"running":[...]}`; used to inspect loaded models and poll until VRAM is freed |
| `/api/models/unload` | `POST` | Unloads all active models on modern `llama-swap` |
| `/unload` | `GET` | Legacy fallback if `/api/models/unload` is unavailable |
| `/api/models/pause` | `POST` | Opt-in via `--pause-llm`: pauses new inference requests while Whisper owns the GPU |
| `/api/models/resume` | `POST` | Automatically called by `GpuVramGuard::drop` when `--pause-llm` was used |

**Safety guards:**
- **Local-only:** Auto-unload only targets local hosts (`127.0.0.1`, `localhost`, `[::1]`, `0.0.0.0`). Remote `--llm-url` endpoints (e.g. LAN servers or OpenAI cloud) are never touched.
- **Fast no-op when offline:** Connect timeout is `1s`; if `llama-swap` is not running, `subs-rs` proceeds immediately.
- **No stuck paused state by default:** `--pause-llm` is opt-in because `SIGKILL` / abrupt `Ctrl-C` cannot execute `Drop`. If you ever kill a `--pause-llm` run abruptly, unpause with:
  ```bash
  curl -X POST http://127.0.0.1:9931/api/models/resume
  ```

---

## CLI Flags & Environment Variables

### `subs-rs`
- *(Default on GPU)* Automatically acquires the GPU lock and unloads local `llama-swap` models before Whisper loads.
- `--no-unload-llm`: Disable automatic `llama-swap` unloading before Whisper.
- `--pause-llm`: Also pause local `llama-swap` while Whisper runs on GPU (resumes automatically when Whisper drops its context). Useful if another client (such as `llm tui`) might send chat requests while a long video is transcribing.
- `--unload-llm-after`: Immediately unload local `llama-swap` models after `--to` translation finishes.

### Diarization (`subs-rs --diarize` / `--diarize-only`, and the `scripts/diarize_rttm.sh` wrapper)
- *(Default on `--diarize-device auto|cuda|mps`, GPU backends)* Acquires the shared GPU lock (from Rust, on every OS) and unloads local `llama-swap` before PyTorch loads, then releases it before Whisper takes it.
- `--llm-url <URL>`: Override the local `llama-swap` URL (default `$LLM_URL` or `http://127.0.0.1:${LLM_PORT:-9931}`).
- `--no-unload-llm`: Skip unloading `llama-swap`.

### Shared Environment Variable
- `SUBS_RS_GPU_LOCK`: Override the lock file path (default `$HOME/.cache/subs-rs/gpu-vram.lock`).

---

## Recommended `llama-swap` & `llm tui` Configuration

### 1. Set `ttl` in `llama-swap`'s `config.yaml`
Even without `--unload-llm-after`, adding a `ttl` (idle unload timeout in seconds) ensures VRAM is reclaimed automatically after a `subs-rs` or `llm tui` session goes idle:

```yaml
models:
  hy-mt2-1.8b-q4_k_m:
    ttl: 120
    cmd: ...
  qwen3.5-4b-q4_k_m:
    ttl: 120
    cmd: ...
```

### 2. Optional `llm tui` Integration
`llm tui` works out of the box with zero changes because `subs-rs` and `diarize_rttm.sh` automatically unload any idle model `llm tui` left loaded in `llama-swap`.

If you want `llm tui` to also **wait cleanly** (instead of colliding with an in-progress Whisper or `pyannote` job) when sending a chat request, have `llm tui` take a **shared** lock (`LOCK_SH`, or exclusive `LOCK_EX` for single-request serialization) on the same lock file around each inference request:

- **Rust (`std::fs::File`, Rust 1.89+):**
  ```rust
  let lock_path = std::env::var("SUBS_RS_GPU_LOCK")
      .unwrap_or_else(|_| format!("{}/.cache/subs-rs/gpu-vram.lock", std::env::var("HOME").unwrap_or_default()));
  if let Some(p) = std::path::Path::new(&lock_path).parent() {
      let _ = std::fs::create_dir_all(p);
  }
  let lock = std::fs::OpenOptions::new().create(true).read(true).write(true).open(&lock_path)?;
  lock.lock_shared()?; // blocks while subs-rs/diarize_rttm.sh holds exclusive GPU lock
  // ... send request to llama-swap ...
  drop(lock);
  ```
- **Shell / CLI wrapper:**
  ```bash
  flock -s "${SUBS_RS_GPU_LOCK:-$HOME/.cache/subs-rs/gpu-vram.lock}" <command>
  ```
