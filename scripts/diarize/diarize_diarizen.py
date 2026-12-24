"""DiariZen -> RTTM. Run by subs-rs with DIAR_* environment variables."""
import os
import sys

import torch
from diarizen.pipelines.inference import DiariZenPipeline

wav_path = os.environ["DIAR_WAV"]
out_path = os.environ["DIAR_OUT"]
uri = "_".join(os.environ.get("DIAR_URI", "audio").split()) or "audio"
min_spk = os.environ.get("DIAR_MIN_SPK", "").strip()
max_spk = os.environ.get("DIAR_MAX_SPK", "").strip()
device_pref = os.environ.get("DIAR_DEVICE", "auto").strip().lower()
batch = max(1, int(os.environ.get("DIAR_BATCH", "8")))

has_cuda = torch.cuda.is_available()
if device_pref == "cuda" and not has_cuda:
    raise SystemExit("diarize: --device cuda requested, but CUDA is not available")
if has_cuda:
    print(f"==> DiariZen device: cuda ({torch.cuda.get_device_name(0)})", flush=True)
else:
    print("==> DiariZen device: cpu", flush=True)

# Public repos: no Hugging Face token or gated-model approval is needed.
pipeline = DiariZenPipeline.from_pretrained(os.environ["DIAR_MODEL"])
if min_spk:
    pipeline.min_speakers = int(min_spk)
if max_spk:
    pipeline.max_speakers = int(max_spk)


def run(bs):
    pipeline.segmentation_batch_size = bs
    pipeline.embedding_batch_size = bs
    return pipeline(wav_path, sess_name=uri)


# Small batches keep peak VRAM well under 4 GiB (WavLM-Large pruned to 63M parameters).
# On a CUDA out-of-memory error, halve the batch, then fall back to the CPU.
result = None
while result is None:
    try:
        result = run(batch)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if batch > 1:
            batch //= 2
            print(f"==> CUDA out of memory; retrying with batch size {batch}", flush=True)
        else:
            print("==> CUDA out of memory at batch size 1; retrying on CPU", flush=True)
            pipeline.to(torch.device("cpu"))
            has_cuda = False
            batch = 8

if has_cuda:
    peak = torch.cuda.max_memory_allocated() / 2**20
    print(f"==> DiariZen peak VRAM: {peak:.0f} MiB (batch size {batch})", flush=True)

result.uri = uri
with open(out_path, "w", encoding="utf-8") as f:
    result.write_rttm(f)
speakers = len(result.labels())
print(f"==> DiariZen found {speakers} speaker(s)", flush=True)
sys.exit(0)
