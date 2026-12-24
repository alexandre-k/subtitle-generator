"""sherpa-onnx (CPU) -> RTTM. Run by subs-rs with DIAR_* environment variables."""
import os
import tarfile
import urllib.request
import wave

import numpy as np
import sherpa_onnx

# Token-free models published on the sherpa-onnx GitHub releases page, fetched on first use into
# DIAR_MODEL_DIR (default: <cache>/subs-rs/sherpa-onnx). Downloads go to .part, then rename.
REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
model_dir = os.environ["DIAR_MODEL_DIR"]
os.makedirs(model_dir, exist_ok=True)
seg_model = os.path.join(model_dir, "sherpa-onnx-pyannote-segmentation-3-0", "model.onnx")
emb_model = os.path.join(model_dir, "wespeaker_en_voxceleb_resnet34_LM.onnx")
offline = os.environ.get("SUBS_RS_OFFLINE", "") not in ("", "0")


def fetch(url, dest):
    if offline:
        raise SystemExit(f"diarize: {dest} is missing and --offline is set (it comes from {url})")
    part = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(part, dest)


if not os.path.isfile(seg_model):
    print(f"==> Downloading sherpa-onnx segmentation model into {model_dir} ...", flush=True)
    archive = os.path.join(model_dir, "segmentation.tar.bz2")
    fetch(f"{REL}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2",
          archive)
    with tarfile.open(archive, "r:bz2") as t:
        t.extractall(model_dir, filter="data")
    os.remove(archive)
if not os.path.isfile(emb_model):
    print(f"==> Downloading sherpa-onnx speaker-embedding model into {model_dir} ...", flush=True)
    fetch(f"{REL}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx", emb_model)

uri = "_".join(os.environ.get("DIAR_URI", "audio").split()) or "audio"
min_spk = os.environ.get("DIAR_MIN_SPK", "").strip()
max_spk = os.environ.get("DIAR_MAX_SPK", "").strip()
# Fast clustering takes either an exact speaker count or a distance threshold.
num_clusters = int(max_spk) if max_spk and min_spk == max_spk else -1
threads = max(1, int(os.environ.get("DIAR_THREADS", "") or os.cpu_count() or 4))

config = sherpa_onnx.OfflineSpeakerDiarizationConfig(
    segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
            model=seg_model
        ),
        num_threads=threads,
    ),
    embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=emb_model, num_threads=threads
    ),
    clustering=sherpa_onnx.FastClusteringConfig(
        num_clusters=num_clusters, threshold=float(os.environ.get("DIAR_THRESHOLD", "0.5"))
    ),
    min_duration_on=0.3,
    min_duration_off=0.5,
)
if not config.validate():
    raise SystemExit("diarize: invalid sherpa-onnx config (check the model files)")
sd = sherpa_onnx.OfflineSpeakerDiarization(config)

with wave.open(os.environ["DIAR_WAV"], "rb") as wf:
    if wf.getframerate() != sd.sample_rate:
        raise SystemExit(f"diarize: expected {sd.sample_rate} Hz audio")
    raw = wf.readframes(wf.getnframes())
samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

result = sd.process(samples).sort_by_start_time()
speakers = set()
with open(os.environ["DIAR_OUT"], "w", encoding="utf-8") as f:
    for r in result:
        dur = r.end - r.start
        if dur <= 0:
            continue
        speakers.add(r.speaker)
        f.write(
            f"SPEAKER {uri} 1 {r.start:.3f} {dur:.3f} <NA> <NA> speaker_{r.speaker:02d} <NA> <NA>\n"
        )
print(f"==> sherpa-onnx found {len(speakers)} speaker(s)", flush=True)
