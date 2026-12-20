# Reducing CPU & NVIDIA GPU Temperatures During CUDA Workloads

A practical guide to keeping a laptop with a shared CPU + GPU heatsink (such as an **NVIDIA GeForce RTX 3050 Ti Mobile**, 4 GB VRAM) cool during sustained CUDA workloads like `subs-rs` (Whisper + `llama-swap`).

---

## Quick Overview of Options

*Temperature drops and speed impacts are typical estimates and vary by laptop chassis, fan curve, ambient room temperature, and workload.*

| Fix | Typical Temp Drop | Speed Impact | Reversible on Reboot? |
| :--- | :--- | :--- | :--- |
| Elevate rear edge of laptop | ~3–8 °C | None | Physical |
| Disable CPU Turbo Boost | ~10–20 °C CPU / ~5–10 °C GPU | Small on GPU-bound CUDA; noticeable on CPU-heavy steps | Yes |
| Lower `subs-rs --threads` + stay in 4 GB VRAM | ~3–10 °C CPU | Minimal on CUDA | Per command |
| Cap GPU clock (`nvidia-smi -lgc`) or power (`-pl`) | ~5–15 °C GPU | Moderate (~5–20% slower depending on cap) | Yes |
| Stop `nvidia-powerd` (disables Dynamic Boost) | ~3–8 °C GPU | Slight to moderate | Yes (`systemctl start`) |
| Clean dust / repaste (or PTM7950 pad) | ~5–15 °C | None (often faster from less throttling) | Physical |

---

## 1. Check Baseline Temperatures & Throttling

Before changing anything, measure peak temperatures and check whether the GPU is hitting a thermal limit during a CUDA run:

```bash
# GPU temp, power draw/limit, clocks, and P-state (updates every second)
watch -n 1 nvidia-smi --query-gpu=temperature.gpu,power.draw,power.limit,clocks.gr,clocks.mem,pstate --format=csv

# Check if hardware thermal slowdown is active
nvidia-smi -q -d PERFORMANCE

# CPU temperatures (use the /sys fallback if lm_sensors is not installed)
sensors
cat /sys/class/thermal/thermal_zone*/temp
```

*(Values in `/sys/class/thermal/thermal_zone*/temp` are in millidegrees Celsius—divide by `1000`, so `85000` is `85 °C`.)*

**Verify:** Record peak CPU and GPU temperatures after ~2 minutes of load. Many mobile CPUs throttle around `95–105 °C`, and a mobile RTX 3050 Ti typically targets or throttles near `86–87 °C`.

---

## 2. Cap NVIDIA GPU Wattage or Clock Speed

Many mobile NVIDIA VBIOSes lock direct wattage caps (`-pl`), so check support first. On Ampere (RTX 30 series) mobile GPUs, clock locking (`-lgc`) usually still works and lowers both voltage and heat.

> **Container note:** If `sudo` fails inside a container (`distrobox` / `toolbx`), run `nvidia-smi` and `systemctl` commands from the **host terminal**.

### Option A: Power Limit Cap (if supported)

```bash
nvidia-smi -q -d POWER
```

Look at `Min Power Limit`, `Default Power Limit`, and `Max Power Limit`. If adjustable (e.g., `35 W` to `60 W`), lower it modestly:

```bash
sudo nvidia-smi -pl 40
```

**Verify:** `nvidia-smi` reports the new limit under `Pwr:Usage/Cap` and peak watts stay at or below it under CUDA load.

### Option B: Lock Maximum GPU Graphics Clock (recommended if `-pl` is locked)

```bash
# 1. Inspect valid graphics clock steps
nvidia-smi --query-supported-clocks=gr --format=csv | head -n 30

# 2. Cap max graphics clock (example: 1200 MHz — pick a value from the list above)
sudo nvidia-smi -lgc 210,1200

# 3. Reset back to automatic boosting when finished
sudo nvidia-smi -rgc
```

**Verify:** During CUDA inference, `power.draw` and `temperature.gpu` should settle noticeably lower than baseline, and `clocks.gr` should stay at or below your cap.

### Option C: Pause NVIDIA Dynamic Boost (`nvidia-powerd`)

On laptops with Dynamic Boost, `nvidia-powerd` shifts ~10–15 W of extra power budget to the GPU when the CPU is lightly loaded. Stopping it temporarily reduces peak GPU wattage:

```bash
sudo systemctl stop nvidia-powerd

# Restore later:
sudo systemctl start nvidia-powerd
```

**Verify:** `systemctl is-active nvidia-powerd` prints `inactive`, and peak GPU `power.draw` drops during sustained CUDA runs.

---

## 3. Cut Simultaneous CPU + Shared-Heatsink Heat

On laptops with shared heatpipes, CPU spikes directly heat the GPU too.

### Switch System Power Profile

```bash
powerprofilesctl get
powerprofilesctl set power-saver   # or: balanced
```

**Verify:** `powerprofilesctl get` prints `power-saver` (or `balanced`).

### Disable CPU Turbo Boost Temporarily (resets on reboot)

* **Intel CPUs:**
  ```bash
  echo 1 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
  # Re-enable later: echo 0 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
  ```
* **AMD CPUs:**
  ```bash
  echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost
  # Re-enable later: echo 1 | sudo tee /sys/devices/system/cpu/cpufreq/boost
  ```
  *(On newer kernels, check `/sys/devices/system/cpu/cpufreq/policy*/boost` if the top-level file is absent.)*

**Verify:** Watch `grep MHz /proc/cpuinfo` under load—clocks should stay at or below base frequency, and CPU temperatures typically drop sharply within ~30–60 seconds.

---

## 4. Tune CUDA Workloads (`subs-rs` & `llama-swap`)

1. **Lower CPU threads during CUDA runs:**
   `subs-rs` defaults to up to 4 CPU threads on GPU mode (`avail.clamp(1, 4)`). Dropping to 1–2 threads frees thermal headroom with minimal slowdown:
   ```bash
   subs-rs movie.mp4 --lang fr --threads 2
   ```

2. **Keep LLMs fully inside 4 GB VRAM:**
   Models larger than 4 GB VRAM spill layers onto CPU + RAM while keeping the GPU active, heating both chips at once. Prefer full-GPU models (`qwen3.5-4b`, `qwen3.5-2b`, `hy-mt2-1.8b`, `plamo3-2b`) when heat is a concern.

3. **Split Whisper and LLM phases:**
   Leave `--beam-size 1` (greedy) when heat matters, transcribe to a source `.srt` first, let the fans settle for 1–2 minutes, then translate:
   ```bash
   # Pass 1: Whisper on CUDA
   subs-rs movie.mp4 --lang fr --threads 2 -o movie_fr.srt

   # Pass 2 (after cooling down): LLM translation only
   subs-rs movie_fr.srt --lang fr --to ja --llm-model hy-mt2-1.8b-q4_k_m -o movie_ja.srt
   ```

4. **Check for idle GPU wakefulness between jobs:**
   Run `nvidia-smi` to confirm no resident process (such as `llama-swap` keeping a model loaded) is keeping the GPU awake. Once unloaded, idle temperatures should settle near `35–50 °C`.

---

## 5. Physical Cooling & Maintenance

1. **Elevate the rear edge of the laptop** ~2–3 cm on a hard, flat desk without blocking intake vents (typically `-3 to -8 °C`).
2. **Clear dust from vents** with short bursts of compressed air while the laptop is completely powered off and unplugged. Hold fan blades gently in place so compressed air does not free-spin them (which can damage bearings or induce back-voltage).
3. **Cooling pad or repasting:** If a 2–3+ year old laptop still spikes straight to `90–95 °C+` when elevated and dust-free, consider a sealed foam-gasket cooling pad or replacing dried factory paste (or switching to a phase-change thermal pad such as PTM7950). If opening the chassis, disconnect the internal battery first and ground yourself.

---

## 6. Quick Reset Checklist

After finishing a heavy CUDA session, restore defaults (or simply reboot):

```bash
sudo nvidia-smi -rgc                          # reset GPU clock lock
sudo systemctl start nvidia-powerd            # re-enable Dynamic Boost
powerprofilesctl set balanced                 # restore power profile
# Re-enable CPU Turbo Boost (Intel example):
echo 0 | sudo tee /sys/devices/system/cpu/intel_pstate/no_turbo
```