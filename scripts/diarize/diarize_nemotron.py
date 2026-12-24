"""Nemotron 3 Diarization -> RTTM. Run by subs-rs with DIAR_* environment variables."""
import os
import wave

import numpy as np
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

wav_path = os.environ["DIAR_WAV"]
out_path = os.environ["DIAR_OUT"]
uri = "_".join(os.environ.get("DIAR_URI", "audio").split()) or "audio"
model_id = os.environ["DIAR_MODEL"]
device_pref = os.environ.get("DIAR_DEVICE", "auto").strip().lower()
if os.environ.get("DIAR_MIN_SPK", "").strip() or os.environ.get("DIAR_MAX_SPK", "").strip():
    print("==> Note: Nemotron finds the speakers itself (up to 8); speaker-count hints are not used",
          flush=True)

has_cuda = torch.cuda.is_available()
has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
if device_pref == "cuda" and not has_cuda:
    raise SystemExit("diarize: --device cuda requested, but CUDA is not available")
if device_pref == "mps" and not has_mps:
    raise SystemExit("diarize: --device mps requested, but MPS is not available")
if device_pref in ("auto", "cuda") and has_cuda:
    device = torch.device("cuda")
    # bf16 on Ampere and newer (RTX 30xx+); fp32 on older GPUs, where the 99M-parameter model still fits.
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    print(f"==> Nemotron device: cuda ({torch.cuda.get_device_name(0)}, {dtype})", flush=True)
elif device_pref in ("auto", "mps") and has_mps:
    device, dtype = torch.device("mps"), torch.float32
    print("==> Nemotron device: mps (Apple Silicon Metal)", flush=True)
else:
    device, dtype = torch.device("cpu"), torch.float32
    print("==> Nemotron device: cpu", flush=True)

# Public, non-gated repository: no Hugging Face token is needed.
processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForAudioFrameClassification.from_pretrained(model_id, dtype=dtype)
model.to(device).eval()

with wave.open(wav_path, "rb") as wf:
    sr = wf.getframerate()
    raw = wf.readframes(wf.getnframes())
audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
del raw


def log_mel_features(samples, block=6000, margin=8):
    """Log-mel features of the whole film, computed in 60 s blocks so RAM stays low. Blocks overlap
    by `margin` frames and start on frame boundaries, which gives exactly the frames of one pass."""
    fe = processor.feature_extractor
    hop = fe.hop_length
    total = 1 + len(samples) // hop
    parts = []
    for f0 in range(0, total, block):
        f1 = min(f0 + block, total)
        a0, a1 = max(0, f0 - margin), min(total, f1 + margin)
        seg = samples[a0 * hop :] if a1 == total else samples[a0 * hop : (a1 - 1) * hop + 1]
        out = fe(seg, sampling_rate=sr, return_tensors="pt")["input_features"][0]
        parts.append(out[f0 - a0 : f0 - a0 + (f1 - f0)])
    feats = torch.cat(parts).unsqueeze(0)
    mask = torch.zeros(1, total, dtype=torch.long)
    mask[:, : len(samples) // hop] = 1
    return feats, mask


features, attention_mask = log_mel_features(audio)
del audio


def run(dev, dt):
    feats = features.to(dev, dtype=dt)
    mask = attention_mask.to(dev)
    with torch.inference_mode():
        # Offline mode: the model walks the whole film in 3.4 s chunks with a bounded speaker cache,
        # so speaker identities stay consistent and VRAM does not grow with the film's length.
        return model(input_features=feats, attention_mask=mask).logits.float().cpu()


try:
    logits = run(device, dtype)
except torch.cuda.OutOfMemoryError:
    torch.cuda.empty_cache()
    print("==> CUDA out of memory; retrying on CPU", flush=True)
    model.to("cpu", dtype=torch.float32)
    device = torch.device("cpu")
    logits = run(device, torch.float32)

if device.type == "cuda":
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"==> Nemotron peak VRAM: {peak:.0f} MiB", flush=True)

segments = processor.extract_speaker_dict(logits, attention_mask)[0]

# Smooth 10 ms frame decisions: bridge pauses < 0.3 s within a speaker, drop blips < 0.15 s.
by_speaker = {}
for seg in segments:
    by_speaker.setdefault(seg["Speaker"], []).append([seg["Start"], seg["End"]])
rows = []
for spk, segs in by_speaker.items():
    segs.sort()
    merged = []
    for start, end in segs:
        if merged and start - merged[-1][1] < 0.3:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    rows.extend((start, end, spk) for start, end in merged if end - start >= 0.15)
rows.sort()

with open(out_path, "w", encoding="utf-8") as f:
    for start, end, spk in rows:
        f.write(
            f"SPEAKER {uri} 1 {start:.3f} {end - start:.3f} <NA> <NA> speaker_{spk:02d} <NA> <NA>\n"
        )
print(f"==> Nemotron found {len({r[2] for r in rows})} speaker(s)", flush=True)
