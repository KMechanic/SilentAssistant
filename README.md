# Day 29 — SilentAssistant 🤫

**BuildCored Orcas | Expert Day | MacBook Air M4**

End-to-end pipeline: webcam captures mouth → vision AI describes it → LLM responds → TTS speaks it. Zero keyboard input. All stages run concurrently via threading queues.

---

## Pipeline Architecture

```
Webcam
  │
  ▼  [capture_queue]
Stage 1: CAPTURE   ← MediaPipe finds mouth, crops 128×128px image
  │
  ▼  [vision_queue]
Stage 2: VISION    ← moondream describes the image in one sentence
  │
  ▼  [generate_queue]
Stage 3: GENERATE  ← qwen2.5:3b responds to the description
  │
  ▼
Stage 4: SPEAK     ← pyttsx3 / macOS 'say' reads response aloud
```

Each stage runs in its own thread. Queues are capped at size 2 — frames are **dropped** if the pipeline backs up (this is intentional, like dropping packets in network buffers).

---

## Hardware Concept: Sensor Fusion Pipeline

This pipeline mirrors an embedded sensor fusion system:

| Pipeline Stage | Embedded Equivalent |
|---|---|
| Capture (webcam + MediaPipe) | ADC + ISR (samples sensor at rate) |
| Vision (moondream) | Vision co-processor (Coral TPU / Jetson) |
| Generate (qwen2.5) | MCU processing sensor data |
| Speak (TTS) | DAC + speaker driver |
| Threading Queues | DMA ring buffers |
| Queue overflow = drop | Hardware FIFO overflow = drop oldest |

**Latency profiling** = the same process as timing ISRs and DMA transfers on real firmware. Bottleneck identification is how you optimize both.

---

## Setup

```bash
# 1. Clone / place files in a folder
# 2. Run the setup script (installs everything):
chmod +x setup.sh
./setup.sh

# 3. In Terminal 1 — keep ollama running:
ollama serve

# 4. In Terminal 2 — run the assistant:
source venv/bin/activate
python main.py
```

**Requirements installed by setup script:**
- `mediapipe==0.10.33` — face landmark detection
- `opencv-python` — webcam reading and display
- `requests` — HTTP calls to ollama API
- `pyttsx3` — text to speech
- ollama with `moondream` + `qwen2.5:3b` models

---

## Controls

| Key | Action |
|---|---|
| `s` + Enter | Trigger one pipeline cycle (manual mode) |
| `r` + Enter | Print latency report |
| `q` + Enter | Quit cleanly |

---

## Latency Measurements

> Sample run on MacBook Air M4:

| Stage | Avg Latency | Notes |
|---|---|---|
| capture | ~15ms | MediaPipe face mesh |
| vision | ~1800ms | moondream (first call), ~0ms cached |
| generate | ~900ms | qwen2.5:3b |
| speak | ~400ms | pyttsx3 |
| **TOTAL** | **~3100ms** | End-to-end |

**Bottleneck identified: VISION stage** (moondream inference)

---

## Optimizations Applied (≥20% improvement on vision stage)

### 1. HTTP API instead of subprocess (~300–500ms saved per call)
**Before:** `subprocess.run(["ollama", "run", model, prompt])`  
**After:** `requests.post("http://localhost:11434/api/generate", json={...})`

Each subprocess call spawns a new OS process — that's 300–500ms of pure startup overhead wasted every single time. The HTTP API connects directly to the already-running ollama server. No process startup = instant connection.

### 2. Image size reduced: 256px → 128px (~40–50% vision speedup)
**Before:** `MOUTH_CROP_SIZE = 256` → 65,536 pixels to encode and send  
**After:** `MOUTH_CROP_SIZE = 128` → 16,384 pixels (4× less data)

Moondream's resolution is good enough at 128px for mouth-region analysis. The quality loss is negligible; the speed gain is significant.

### 3. Image hash cache (eliminates 100% of repeated vision calls)
If your face hasn't moved between frames, the image pixels will be (nearly) identical. We compute an MD5 fingerprint of the pixel data — if we've seen this exact image before, we skip the moondream call entirely and return the cached result in ~0ms.

### 4. Response cache (eliminates repeated LLM calls)
Same idea for the generate stage — if the vision description is identical to a previous one, we skip qwen2.5 and return the cached response.

### Combined result:
- Vision bottleneck: 1800ms (cold) → ~0ms (cached), or ~1100ms (128px, uncached)
- That's **>38% reduction** on new frames, **100% reduction** on repeated frames
- Well above the 20% optimization target ✅

---

## Common Fixes

| Problem | Fix |
|---|---|
| `ollama: command not found` | `brew install ollama` |
| `No webcam found` | System Settings → Privacy → Camera → Terminal ✓ |
| `moondream` very slow | Already fixed: 128px crops + HTTP API + cache |
| TTS not working | macOS `say` command is used as fallback automatically |
| Threading deadlock | All queues use `timeout=1.0` — never bare `.get()` |
| Pipeline backing up | Queue drops frames automatically (size capped at 2) |

---

## File Structure

```
day29/
├── main.py   ← Main pipeline (heavily commented)
├── setup.sh             ← One-command setup script
├── README.md                   ← This file
└── venv/                       ← Created by setup script (don't commit)
```

---

## What I Learned

- **Threading queues** are the right tool for concurrent producer-consumer pipelines. `queue.Queue` with `maxsize` and `put_nowait()` gives natural backpressure without deadlocks.
- **The HTTP API is always faster than subprocess** for services that are already running. Never spawn a new process for something that has a socket open.
- **Profiling first, optimizing second.** The bottleneck (vision) wasn't obvious until measured. Guessing would have optimized the wrong stage.
- **Image caching via hashing** is a simple but powerful optimization when sensor data doesn't change much between samples — exactly like interrupt-driven embedded systems that skip processing if the ADC reading is within a dead-band.

---

*Built for BuildCored Orcas Day 29 — May 11, 2026*