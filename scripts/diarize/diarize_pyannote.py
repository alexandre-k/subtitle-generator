"""Legacy pyannote.audio 3.1 -> RTTM (needs HF_TOKEN). Run by subs-rs with DIAR_* variables."""
import os
import wave
import torch
import torchaudio

# Compatibility shim for pyannote.audio 3.x on torchaudio >= 2.9 (which removed list_audio_backends
# and AudioMetaData). Safe no-op on older torchaudio and unused by pyannote.audio 4.x.
if not hasattr(torchaudio, "list_audio_backends"):
    torchaudio.list_audio_backends = lambda: ["soundfile"]
if not hasattr(torchaudio, "AudioMetaData"):
    class _AudioMetaData:
        def __init__(self, sample_rate=0, num_frames=0, num_channels=0, bits_per_sample=0, encoding=""):
            self.sample_rate = sample_rate
            self.num_frames = num_frames
            self.num_channels = num_channels
            self.bits_per_sample = bits_per_sample
            self.encoding = encoding
    torchaudio.AudioMetaData = _AudioMetaData

from pyannote.audio import Pipeline

wav_path = os.environ["DIAR_WAV"]
out_path = os.environ["DIAR_OUT"]
uri = "_".join(os.environ.get("DIAR_URI", "audio").split()) or "audio"
min_spk = os.environ.get("DIAR_MIN_SPK", "").strip()
max_spk = os.environ.get("DIAR_MAX_SPK", "").strip()
device_pref = os.environ.get("DIAR_DEVICE", "auto").strip().lower()
token = os.environ["HF_TOKEN"]

try:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=token)
except TypeError:
    pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=token)

has_cuda = torch.cuda.is_available()
has_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()

if device_pref == "auto":
    if has_cuda:
        dev = torch.device("cuda")
        print(f"==> pyannote device: cuda ({torch.cuda.get_device_name(0)})", flush=True)
    elif has_mps:
        dev = torch.device("mps")
        print("==> pyannote device: mps (Apple Silicon Metal)", flush=True)
    else:
        dev = torch.device("cpu")
        print("==> pyannote device: cpu", flush=True)
elif device_pref == "cuda":
    if not has_cuda:
        raise SystemExit("diarize: --device cuda requested, but CUDA is not available")
    dev = torch.device("cuda")
    print(f"==> pyannote device: cuda ({torch.cuda.get_device_name(0)})", flush=True)
elif device_pref == "mps":
    if not has_mps:
        raise SystemExit("diarize: --device mps requested, but MPS is not available")
    dev = torch.device("mps")
    print("==> pyannote device: mps (Apple Silicon Metal)", flush=True)
elif device_pref == "cpu":
    dev = torch.device("cpu")
    print("==> pyannote device: cpu", flush=True)
else:
    raise SystemExit(
        f"diarize: unsupported --device '{device_pref}' (expected: auto, cuda, mps, or cpu)"
    )

pipeline.to(dev)

# Load the ffmpeg-extracted 16 kHz mono pcm_s16le WAV directly to avoid torchaudio/torchcodec issues.
with wave.open(wav_path, "rb") as wf:
    sr = wf.getframerate()
    raw = wf.readframes(wf.getnframes())
waveform = torch.frombuffer(bytearray(raw), dtype=torch.int16).to(torch.float32).unsqueeze(0) / 32768.0

kwargs = {}
if min_spk:
    kwargs["min_speakers"] = int(min_spk)
if max_spk:
    kwargs["max_speakers"] = int(max_spk)

diarization = pipeline({"waveform": waveform, "sample_rate": sr, "uri": uri}, **kwargs)
annotation = getattr(diarization, "speaker_diarization", diarization)
with open(out_path, "w", encoding="utf-8") as f:
    annotation.write_rttm(f)
