"""
╔══════════════════════════════════════════════════════════════╗
║    BUILDCORED ORCAS — Day 29: SilentAssistant               ║
║    MacBook Air M4 Edition                                    ║
╚══════════════════════════════════════════════════════════════╝

WHAT THIS PROGRAM DOES (plain English):
  1. Opens your webcam and finds your mouth using AI (MediaPipe)
  2. Takes a photo of your mouth area every few seconds
  3. Sends that photo to a vision AI (moondream) → gets a text description
  4. Sends that description to a language AI (qwen2.5) → gets a response
  5. Reads the response out loud (TTS - Text To Speech)
  6. Times every step so you can find which one is slowest

HOW DATA FLOWS:
  Webcam ──▶ [capture_queue] ──▶ Vision AI ──▶ [vision_queue]
  ──▶ Language AI ──▶ [generate_queue] ──▶ Text-to-Speech

Think of it like an assembly line at a factory:
  - Each worker (thread) does one job and passes work to the next
  - They all run AT THE SAME TIME (concurrently)
  - Queues are like conveyor belts between workers
"""

# ──────────────────────────────────────────────────────────────
# IMPORTS: Loading the tools our program needs
# ──────────────────────────────────────────────────────────────

import cv2          # OpenCV: reads webcam frames, draws on screen
import sys          # System tools: lets us quit the program cleanly
import os           # OS tools: file paths, deleting temp files
import time         # Time tools: measuring how long things take
import threading    # Threading: run multiple things at once (parallel)
import queue        # Queue: thread-safe conveyor belt between stages
import tempfile     # Tempfile: create temporary files (for images)
import hashlib      # Hashlib: create a "fingerprint" of an image
import json         # JSON: talk to ollama via its HTTP API
import requests     # Requests: send HTTP calls to ollama API (faster than subprocess)
import subprocess   # Subprocess: fallback to run ollama as a command
import platform     # Platform: detect if we're on Mac/Linux/Windows

# ── Try to import optional libraries ──────────────────────────

# MediaPipe: Google's AI library for detecting face/body landmarks
try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
    print("✓ mediapipe loaded")
except ImportError:
    HAS_MEDIAPIPE = False
    print("⚠  mediapipe not found — will use center-crop fallback")
    print("   Fix: pip install mediapipe==0.10.33")

# pyttsx3: Text-to-speech library (reads text out loud)
try:
    import pyttsx3
    HAS_TTS = True
    print("✓ pyttsx3 loaded")
except ImportError:
    HAS_TTS = False
    print("⚠  pyttsx3 not found — TTS will use macOS 'say' command")

# ──────────────────────────────────────────────────────────────
# CONFIGURATION: All the settings in one place
# ──────────────────────────────────────────────────────────────

VISION_MODEL    = "moondream"       # The AI that describes what the camera sees
LLM_MODEL       = "qwen2.5:3b"     # The AI that responds to the description
OLLAMA_BASE_URL = "http://localhost:11434"  # Where ollama server listens

CAPTURE_INTERVAL = 5.0  # Seconds to wait between auto-captures
AUTO_CAPTURE     = False # If True, captures continuously; if False, press 's'

MAX_QUEUE_SIZE   = 2     # Maximum frames waiting in each queue
                         # If the queue is full, new frames are DROPPED
                         # This prevents memory from piling up

# ⚡ OPTIMIZATION #1: Reduced from 256→128 pixels
# Smaller image = less data to send to the vision model = FASTER
# Trade-off: slightly less detail, but moondream handles 128px fine
MOUTH_CROP_SIZE  = 128

# ⚡ OPTIMIZATION #2: Vision result cache
# If the mouth looks the same as last time (same image "fingerprint"),
# skip sending to AI and reuse the last description
VISION_CACHE_SIZE = 5   # Remember the last 5 unique image fingerprints

# ──────────────────────────────────────────────────────────────
# CHECK OLLAMA: Make sure the AI models are downloaded and ready
# ──────────────────────────────────────────────────────────────

def check_ollama():
    """
    Verifies ollama is running and both models are available.
    
    Ollama is a local AI server — it runs models like moondream and qwen2.5
    right on your Mac, without sending data to the internet.
    
    This function sends a request to ollama's API and checks if our
    required models appear in the list. If not, it tells you what to do.
    """
    print("\n🔍 Checking ollama...")
    try:
        # Ask ollama for its list of installed models
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        models_data = resp.json()
        # Extract just the model names (e.g. "moondream:latest", "qwen2.5:3b")
        installed = [m["name"] for m in models_data.get("models", [])]
        installed_str = " ".join(installed).lower()

        missing = []
        if "moondream" not in installed_str:
            missing.append("moondream")
        if "qwen2.5" not in installed_str:
            missing.append("qwen2.5:3b")

        if missing:
            print(f"❌ Missing models: {', '.join(missing)}")
            for m in missing:
                print(f"   Run: ollama pull {m}")
            sys.exit(1)

        print(f"✓ ollama ready — {len(installed)} models installed")

    except requests.exceptions.ConnectionError:
        # ollama server isn't running
        print("❌ Cannot connect to ollama. Start it with: ollama serve")
        print("   (Open a new terminal, run 'ollama serve', leave it open)")
        sys.exit(1)
    except Exception as e:
        print(f"❌ ollama check failed: {e}")
        sys.exit(1)

check_ollama()

# ──────────────────────────────────────────────────────────────
# LATENCY TRACKER: Measuring how long each stage takes
# ──────────────────────────────────────────────────────────────

class LatencyTracker:
    """
    Records how long each pipeline stage takes (in milliseconds).
    
    Latency = the delay between input and output.
    In embedded systems, this is called "profiling" — you time each
    part of your code to find the bottleneck (the slowest part).
    
    We keep the last 20 measurements and compute the average,
    so the report gets more accurate the longer you run.
    """

    def __init__(self):
        # Dictionary: stage name → list of recent timing measurements
        self.stages = {
            "capture":  [],   # How long to grab + crop a webcam frame
            "vision":   [],   # How long moondream takes to describe the image
            "generate": [],   # How long qwen2.5 takes to write a response
            "speak":    [],   # How long TTS takes to say the response
            "total":    [],   # End-to-end: from capture to speech done
        }
        # Lock: prevents two threads from writing to the list at the same time
        # (which would corrupt the data — like two people writing on the same paper)
        self.lock = threading.Lock()

    def record(self, stage: str, duration_ms: float):
        """Save a timing measurement for a stage."""
        with self.lock:
            self.stages[stage].append(duration_ms)
            # Only keep the 20 most recent — older data is less relevant
            self.stages[stage] = self.stages[stage][-20:]

    def avg(self, stage: str) -> float:
        """Return the average latency for a stage (ms)."""
        with self.lock:
            vals = self.stages[stage]
            return sum(vals) / len(vals) if vals else 0.0

    def report(self):
        """Print a nicely formatted latency report to the terminal."""
        print("\n" + "═" * 55)
        print("  📊  Per-Stage Latency Report")
        print("═" * 55)
        stage_total = 0.0
        stage_avgs = {}
        for stage in ["capture", "vision", "generate", "speak"]:
            avg = self.avg(stage)
            stage_avgs[stage] = avg
            stage_total += avg
            # Draw a bar chart: each █ represents 200ms
            bar = "█" * max(1, int(avg / 200)) if avg > 0 else "(no data)"
            print(f"  {stage:<10} {avg:7.0f} ms   {bar}")
        print(f"  {'TOTAL':<10} {stage_total:7.0f} ms")

        # Find the bottleneck (the stage with the highest average latency)
        if any(stage_avgs.values()):
            bottleneck = max(stage_avgs, key=stage_avgs.get)
            pct = (stage_avgs[bottleneck] / stage_total * 100) if stage_total > 0 else 0
            print(f"\n  🔴 Bottleneck: {bottleneck.upper()}")
            print(f"     Takes {stage_avgs[bottleneck]:.0f}ms = {pct:.0f}% of total time")
            print(f"\n  💡 Optimization target: reduce {bottleneck} by 20%")
            if bottleneck == "vision":
                print("     → MOUTH_CROP_SIZE is already 128 (already optimized!)")
                print("     → Also using image hash cache (skips duplicate frames)")
            elif bottleneck == "generate":
                print("     → Try: shorter prompt, or smaller model")
            elif bottleneck == "speak":
                print("     → Try: faster TTS rate, or macOS 'say' command")
            elif bottleneck == "capture":
                print("     → Try: lower webcam resolution")
        print("═" * 55 + "\n")


# Create one shared tracker — all threads write to it
latency = LatencyTracker()

# ──────────────────────────────────────────────────────────────
# PIPELINE QUEUES: The conveyor belts between stages
# ──────────────────────────────────────────────────────────────

# Queue 1: Capture → Vision
# Contains: (full_frame, mouth_crop_image, timestamp)
capture_queue  = queue.Queue(maxsize=MAX_QUEUE_SIZE)

# Queue 2: Vision → Generate
# Contains: (text_description, capture_timestamp, vision_done_timestamp)
vision_queue   = queue.Queue(maxsize=MAX_QUEUE_SIZE)

# Queue 3: Generate → Speak
# Contains: (llm_response_text, capture_timestamp, generate_done_timestamp)
generate_queue = queue.Queue(maxsize=MAX_QUEUE_SIZE)

# Event flag: when cleared, all threads see it and stop gracefully
pipeline_running = threading.Event()
pipeline_running.set()  # Start as "running"

# ──────────────────────────────────────────────────────────────
# HELPER: Image hash for caching
# ──────────────────────────────────────────────────────────────

def image_fingerprint(img_array) -> str:
    """
    Creates a short "fingerprint" (hash) of an image.
    
    Two identical images → same fingerprint.
    Two different images → different fingerprint.
    
    We use this to avoid sending the same image to the AI twice.
    If your face hasn't moved, why bother re-running the model?
    
    This is similar to memoization in programming — caching expensive
    function results so you don't repeat work.
    """
    # Convert image pixels to bytes, then compute MD5 hash
    return hashlib.md5(img_array.tobytes()).hexdigest()[:16]  # First 16 chars enough

# Vision cache: fingerprint → last description from moondream
# Acts like a small dictionary of "if image looks like X, say Y"
vision_cache = {}

# ──────────────────────────────────────────────────────────────
# HELPER: Call ollama via HTTP (faster than subprocess!)
# ──────────────────────────────────────────────────────────────

def ollama_generate(model: str, prompt: str, image_path: str = None,
                    timeout: int = 30) -> str:
    """
    ⚡ OPTIMIZATION #3: Use ollama's HTTP API instead of subprocess.
    
    OLD WAY (slow): subprocess.run(["ollama", "run", model, prompt])
    - Each call STARTS A NEW PROCESS (like launching a new app)
    - Startup overhead: ~300-500ms wasted every time
    
    NEW WAY (fast): requests.post(ollama_url, json={...})
    - Connects directly to the running ollama server
    - No process startup — saves 300-500ms per call!
    - Same as calling an API directly vs launching a program
    
    Args:
        model:      Which ollama model to use ("moondream" or "qwen2.5:3b")
        prompt:     The text to send to the model
        image_path: Path to image file (only for vision models like moondream)
        timeout:    Max seconds to wait before giving up
    
    Returns:
        The model's text response (or an error message)
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,    # Wait for full response (not word-by-word)
    }

    # If we have an image, encode it as base64 and attach it
    if image_path and os.path.exists(image_path):
        import base64
        with open(image_path, "rb") as f:
            img_bytes = f.read()
        # Base64 = a way to represent binary data (image) as plain text
        payload["images"] = [base64.b64encode(img_bytes).decode("utf-8")]

    try:
        resp = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=timeout
        )
        resp.raise_for_status()  # Raise error if HTTP status is 4xx or 5xx
        return resp.json().get("response", "").strip()
    except requests.exceptions.Timeout:
        return "Vision model timed out. Try reducing MOUTH_CROP_SIZE."
    except Exception as e:
        return f"API error: {e}"

# ──────────────────────────────────────────────────────────────
# STAGE 1: CAPTURE
# ──────────────────────────────────────────────────────────────

def capture_stage(cap):
    """
    STAGE 1 — Capture: Webcam → Queue
    
    What it does:
      1. Reads a frame from the webcam
      2. Uses MediaPipe to find your face and locate your mouth
      3. Crops and resizes just the mouth region
      4. Puts the cropped image into the capture_queue for Stage 2
    
    Hardware analogy:
      This is like an ADC (Analog-to-Digital Converter) + ISR
      (Interrupt Service Routine) in embedded systems — it samples
      the sensor (camera) at regular intervals and buffers the data.
    
    Threading note:
      This function runs in its own thread, completely independent
      of vision/generate/speak. It keeps capturing even while the
      other stages are still processing.
    """
    print("🎥 [Capture] Stage started")

    # Set up MediaPipe Face Mesh if available
    # Face Mesh tracks 468 points on your face
    if HAS_MEDIAPIPE:
        face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,              # Only track one person
            min_detection_confidence=0.5, # 50% confidence to detect a face
            min_tracking_confidence=0.5   # 50% confidence to keep tracking it
        )

    # Mouth landmark indices in MediaPipe's 468-point face model
    # These are the specific numbered points around the lips
    MOUTH_LANDMARKS = [
        61, 146, 91, 181, 84, 17, 314, 405,
        321, 375, 291, 308, 324, 318, 402, 317,
        14, 87, 178, 88, 95
    ]

    while pipeline_running.is_set():
        t_start = time.time()

        # ── Read one frame from the webcam ──────────────────
        ret, frame = cap.read()
        if not ret:
            # Camera failed to return a frame (can happen briefly)
            time.sleep(0.1)
            continue

        # Flip horizontally so it works like a mirror (natural for selfie cam)
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]  # frame dimensions: height and width in pixels

        # ── Crop the mouth region ───────────────────────────
        mouth_crop = None

        if HAS_MEDIAPIPE:
            # Convert from BGR (OpenCV format) to RGB (MediaPipe format)
            # OpenCV reads images as Blue-Green-Red; MediaPipe expects Red-Green-Blue
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Run face mesh detection on the frame
            results = face_mesh.process(rgb_frame)

            if results.multi_face_landmarks:
                # A face was detected! Get the landmark positions
                landmarks = results.multi_face_landmarks[0].landmark

                # Landmarks are given as fractions (0.0 to 1.0) of image size
                # Multiply by actual pixel dimensions to get pixel coordinates
                xs = [int(landmarks[i].x * w) for i in MOUTH_LANDMARKS]
                ys = [int(landmarks[i].y * h) for i in MOUTH_LANDMARKS]

                # Find the bounding box around the mouth landmarks
                margin = 30  # Add 30px padding so we don't crop too tight
                x1 = max(0, min(xs) - margin)
                y1 = max(0, min(ys) - margin)
                x2 = min(w, max(xs) + margin)
                y2 = min(h, max(ys) + margin)

                # Crop just that region from the full frame
                mouth_crop = frame[y1:y2, x1:x2]

                if mouth_crop.size == 0:
                    # Crop was empty (can happen if face is at the edge)
                    mouth_crop = None

        # Fallback: no face detected or no MediaPipe → use lower-center of frame
        if mouth_crop is None:
            cy = h // 2 + h // 8   # Slightly below center (where mouth usually is)
            cx = w // 2
            sz = min(h, w) // 5
            y1 = max(0, cy - sz)
            y2 = min(h, cy + sz)
            x1 = max(0, cx - sz)
            x2 = min(w, cx + sz)
            mouth_crop = frame[y1:y2, x1:x2]

        # Resize to the target size (smaller = faster for the vision model)
        # ⚡ MOUTH_CROP_SIZE = 128 (optimized from 256)
        mouth_crop = cv2.resize(mouth_crop, (MOUTH_CROP_SIZE, MOUTH_CROP_SIZE))

        # ── Record timing and push to queue ────────────────
        elapsed_ms = (time.time() - t_start) * 1000
        latency.record("capture", elapsed_ms)

        # Try to put the frame in the queue
        # put_nowait() = "add it if there's room, otherwise raise an error"
        # We catch the error (queue.Full) and just drop the frame
        # DROPPING FRAMES IS INTENTIONAL: better to drop than to block everything
        try:
            capture_queue.put_nowait((frame, mouth_crop, time.time()))
        except queue.Full:
            pass  # Queue is backed up — pipeline is slow, skip this frame

        # Wait before next capture
        if AUTO_CAPTURE:
            # In auto mode, wait the configured interval
            time.sleep(max(0, CAPTURE_INTERVAL - elapsed_ms / 1000))
        else:
            # In manual mode, just keep webcam alive (short sleep = low CPU use)
            time.sleep(0.05)

    print("🎥 [Capture] Stage stopped")

# ──────────────────────────────────────────────────────────────
# STAGE 2: VISION
# ──────────────────────────────────────────────────────────────

def vision_stage():
    """
    STAGE 2 — Vision: Frame → Text Description
    
    What it does:
      1. Takes a mouth-crop image from the capture_queue
      2. Checks if we've seen this exact image before (cache check)
      3. If cached: reuse the old description (instant! ~0ms)
      4. If new: sends image to moondream AI → gets a text description
      5. Puts the description into vision_queue for Stage 3
    
    Hardware analogy:
      Like a dedicated vision co-processor (Coral TPU, Jetson) —
      it specializes in one task: turning pixels into text.
    
    Key optimizations applied:
      ⚡ HTTP API instead of subprocess (saves ~400ms/call)
      ⚡ Image hash cache (saves 100% of time on duplicate frames)
      ⚡ 128px images instead of 256px (saves ~50% inference time)
    """
    print("👁️  [Vision] Stage started")

    # Local cache: stores {image_fingerprint: description_text}
    local_cache = {}

    while pipeline_running.is_set():
        # ── Wait for a frame from Stage 1 ──────────────────
        try:
            # timeout=1.0: wait up to 1 second; if nothing arrives, loop back
            # This lets us check pipeline_running.is_set() regularly
            frame, mouth_crop, t_capture = capture_queue.get(timeout=1.0)
        except queue.Empty:
            continue  # No frame yet, check again

        t_start = time.time()

        # ── Check cache: has moondream seen this image before? ──
        # Compute a fingerprint (hash) of the image pixels
        fp = image_fingerprint(mouth_crop)

        if fp in local_cache:
            # ⚡ Cache HIT: we've seen this exact frame before!
            # Reuse the old description — no need to call the AI
            description = local_cache[fp]
            elapsed_ms = (time.time() - t_start) * 1000
            latency.record("vision", elapsed_ms)
            print(f"\n  👁️  [Vision {elapsed_ms:.0f}ms ⚡cached] {description[:70]}...")
        else:
            # Cache MISS: new frame → send to moondream
            # Save image to a temporary file on disk
            temp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            temp_path = temp.name
            temp.close()
            cv2.imwrite(temp_path, mouth_crop)

            # ⚡ OPTIMIZATION: Concise prompt = fewer tokens = faster response
            prompt = (
                "One sentence: is this mouth open, closed, or speaking? "
                "What do you see?"
            )

            # Call moondream with the image (uses HTTP API, not subprocess)
            description = ollama_generate(
                model=VISION_MODEL,
                prompt=prompt,
                image_path=temp_path,
                timeout=30
            )

            # Clean up the temp file
            try:
                os.unlink(temp_path)
            except Exception:
                pass

            # Store in cache so next identical frame is instant
            # Keep cache size bounded (don't grow forever)
            if len(local_cache) >= VISION_CACHE_SIZE:
                # Remove the oldest entry (first key in the dict)
                oldest_key = next(iter(local_cache))
                del local_cache[oldest_key]
            local_cache[fp] = description

            elapsed_ms = (time.time() - t_start) * 1000
            latency.record("vision", elapsed_ms)
            print(f"\n  👁️  [Vision {elapsed_ms:.0f}ms] {description[:70]}...")

        # ── Push description to Stage 3 ─────────────────────
        try:
            vision_queue.put_nowait((description, t_capture, time.time()))
        except queue.Full:
            pass  # Drop if generate stage is backed up

    print("👁️  [Vision] Stage stopped")

# ──────────────────────────────────────────────────────────────
# STAGE 3: GENERATE
# ──────────────────────────────────────────────────────────────

def generate_stage():
    """
    STAGE 3 — Generate: Text Description → AI Response
    
    What it does:
      1. Takes the mouth description from vision_queue
      2. Sends it to qwen2.5:3b language model
      3. Gets a short, thoughtful response
      4. Pushes the response to generate_queue for Stage 4
    
    Hardware analogy:
      Like an MCU (microcontroller) processing sensor readings —
      it takes raw data (mouth description) and decides what to DO
      with it (generate a meaningful response).
    
    Key optimizations:
      ⚡ HTTP API (not subprocess)
      ⚡ Short, tightly-scoped prompt
      ⚡ Caching identical descriptions (same description → same response)
    """
    print("🧠 [Generate] Stage started")

    # Cache repeated descriptions so we don't re-run the LLM
    response_cache = {}

    while pipeline_running.is_set():
        # ── Wait for a description from Stage 2 ────────────
        try:
            description, t_capture, t_vision = vision_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        t_start = time.time()

        # ── Check cache ──────────────────────────────────────
        # Normalize: strip whitespace, lowercase for cache key
        cache_key = description.strip().lower()

        if cache_key in response_cache:
            # ⚡ Cache HIT: same description seen before
            response = response_cache[cache_key]
            elapsed_ms = (time.time() - t_start) * 1000
            latency.record("generate", elapsed_ms)
            print(f"\n  🧠 [Generate {elapsed_ms:.0f}ms ⚡cached] {response}")
        else:
            # ⚡ OPTIMIZATION: Tight prompt → fewer tokens → faster response
            # Avoid vague context. Short system role + short instruction = fast.
            prompt = (
                f"Camera sees: \"{description}\"\n"
                f"Respond in ONE short sentence to what the person might want."
            )

            response = ollama_generate(
                model=LLM_MODEL,
                prompt=prompt,
                timeout=30
            )

            # Cache the result
            if len(response_cache) >= 10:
                oldest = next(iter(response_cache))
                del response_cache[oldest]
            response_cache[cache_key] = response

            elapsed_ms = (time.time() - t_start) * 1000
            latency.record("generate", elapsed_ms)
            print(f"\n  🧠 [Generate {elapsed_ms:.0f}ms] {response}")

        # ── Push response to Stage 4 ─────────────────────────
        try:
            generate_queue.put_nowait((response, t_capture, time.time()))
        except queue.Full:
            pass

    print("🧠 [Generate] Stage stopped")

# ──────────────────────────────────────────────────────────────
# STAGE 4: SPEAK
# ──────────────────────────────────────────────────────────────

def speak_stage():
    """
    STAGE 4 — Speak: Text → Audio Output
    
    What it does:
      1. Takes a text response from generate_queue
      2. Reads it out loud using text-to-speech
      3. Records total pipeline latency (from capture to speech)
    
    Hardware analogy:
      Like a DAC (Digital-to-Analog Converter) + speaker driver —
      converts digital data back into a physical signal (sound).
    
    On macOS (your MacBook Air M4):
      - Uses pyttsx3 if available
      - Falls back to macOS built-in 'say' command (very reliable on Mac!)
    """
    print("🔊 [Speak] Stage started")

    # Initialize pyttsx3 if available
    tts_engine = None
    if HAS_TTS:
        try:
            tts_engine = pyttsx3.init()
            tts_engine.setProperty("rate", 175)  # Words per minute (175 = natural pace)
            tts_engine.setProperty("volume", 0.9) # Volume 0.0 to 1.0
            print("✓ [Speak] pyttsx3 engine ready")
        except Exception as e:
            print(f"⚠  [Speak] pyttsx3 init failed: {e}")
            tts_engine = None

    last_spoken = ""  # Track what we last said, to avoid repeating identical text

    while pipeline_running.is_set():
        # ── Wait for a response from Stage 3 ───────────────
        try:
            response, t_capture, t_generate = generate_queue.get(timeout=1.0)
        except queue.Empty:
            continue

        t_start = time.time()

        # Skip if this response is identical to what we just said
        # (avoids the AI repeating itself when your face doesn't change)
        if response == last_spoken:
            print(f"\n  🔊 [Speak] Skipped (same as last response)")
            latency.record("speak", 0)
            continue

        last_spoken = response

        # ── Speak the response ───────────────────────────────
        if tts_engine:
            try:
                tts_engine.say(response)
                tts_engine.runAndWait()  # Blocks until speech is done
            except Exception as e:
                print(f"⚠  [Speak] pyttsx3 error: {e} — trying 'say' fallback")
                # macOS fallback
                try:
                    subprocess.run(["say", response], timeout=15)
                except Exception:
                    pass
        elif platform.system() == "Darwin":
            # macOS: use built-in 'say' command (always works on Mac)
            try:
                subprocess.run(["say", "-r", "175", response], timeout=15)
            except Exception as e:
                print(f"⚠  [Speak] 'say' failed: {e}")
        else:
            # Last resort: just print it
            print(f"\n  🔊 [WOULD SAY]: {response}")

        elapsed_ms = (time.time() - t_start) * 1000
        latency.record("speak", elapsed_ms)

        # ── Total pipeline latency (capture → speech finished) ──
        total_ms = (time.time() - t_capture) * 1000
        latency.record("total", total_ms)

        print(f"\n  🔊 [Speak {elapsed_ms:.0f}ms] Total end-to-end: {total_ms:.0f}ms")

    print("🔊 [Speak] Stage stopped")

# ──────────────────────────────────────────────────────────────
# WEBCAM DISPLAY: Show the camera feed in a window
# ──────────────────────────────────────────────────────────────

def display_stage(cap):
    """
    Shows the webcam feed in a live OpenCV window.
    
    Draws status text on the video so you can see:
    - Whether you're in auto or manual mode
    - Current average latency for each stage
    - Instructions for controls
    
    Note: OpenCV windows must run on the MAIN thread on macOS.
    That's why this function is called from main() directly.
    """
    while pipeline_running.is_set():
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Draw a semi-transparent overlay bar at the top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Title
        cv2.putText(frame, "SilentAssistant — Day 29",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2)

        # Mode indicator
        mode_text = "AUTO" if AUTO_CAPTURE else "MANUAL (s=capture, r=report, q=quit)"
        cv2.putText(frame, mode_text,
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # Latency summary
        vis  = latency.avg("vision")
        gen  = latency.avg("generate")
        cap_  = latency.avg("capture")
        spk  = latency.avg("speak")
        cv2.putText(frame,
                    f"Cap:{cap_:.0f}ms  Vis:{vis:.0f}ms  Gen:{gen:.0f}ms  Spk:{spk:.0f}ms",
                    (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 255), 1)

        cv2.imshow("SilentAssistant — Day 29", frame)

        # Check for 'q' key press in the OpenCV window
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            pipeline_running.clear()
            break

# ──────────────────────────────────────────────────────────────
# MAIN: Entry point — starts everything up
# ──────────────────────────────────────────────────────────────

def main():
    """
    The main function: sets up and launches the whole pipeline.
    
    Order of operations:
      1. Open the webcam
      2. Start each stage as its own background thread
      3. Handle user commands from keyboard (s / r / q)
      4. Show the live webcam preview (OpenCV window)
      5. When user quits: stop all threads, print final report
    """
    print("\n" + "═" * 55)
    print("  🤫  SilentAssistant — Day 29 (Expert)")
    print("═" * 55)
    print(f"\n  Vision model : {VISION_MODEL}")
    print(f"  LLM model    : {LLM_MODEL}")
    print(f"  Crop size    : {MOUTH_CROP_SIZE}px  ⚡ (optimized)")
    print(f"  Auto-capture : {AUTO_CAPTURE}")
    print(f"  TTS          : {'pyttsx3' if HAS_TTS else 'macOS say command'}")
    print(f"\n  Optimizations active:")
    print(f"    ⚡ HTTP API  (no subprocess overhead)")
    print(f"    ⚡ 128px crops (was 256px)")
    print(f"    ⚡ Image hash cache (skips duplicate vision calls)")
    print(f"    ⚡ Response cache (skips duplicate LLM calls)")
    print(f"\n  Controls:")
    print(f"    s + Enter → trigger one pipeline cycle")
    print(f"    r + Enter → show latency report")
    print(f"    q + Enter → quit")
    print()

    # ── Open webcam ─────────────────────────────────────────
    cap = cv2.VideoCapture(0)  # 0 = first webcam (built-in)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)  # Try second camera if first fails
    if not cap.isOpened():
        print("❌ No webcam found! Check System Preferences → Privacy → Camera")
        sys.exit(1)

    # Optional: set webcam resolution for speed
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✓ Webcam opened (640×480)")

    # ── Start the 4 pipeline stages as background threads ──
    # daemon=True: threads die automatically when main program exits
    threads = [
        threading.Thread(target=capture_stage,  args=(cap,), daemon=True, name="Capture"),
        threading.Thread(target=vision_stage,   daemon=True, name="Vision"),
        threading.Thread(target=generate_stage, daemon=True, name="Generate"),
        threading.Thread(target=speak_stage,    daemon=True, name="Speak"),
    ]

    for t in threads:
        t.start()
        time.sleep(0.1)  # Slight stagger to avoid race at startup

    print(f"\n✅ Pipeline running with {len(threads)} concurrent stages!\n")

    # ── Command input loop (runs in separate thread on macOS) ──
    def input_loop():
        """Reads keyboard commands while pipeline runs."""
        while pipeline_running.is_set():
            try:
                cmd = input().strip().lower()
            except EOFError:
                break

            if cmd == 'q':
                print("\n👋 Quitting...")
                pipeline_running.clear()

            elif cmd == 's':
                # Manual trigger: read one frame right now and queue it
                print("\n[Manual] Capturing frame...")
                ret, frame = cap.read()
                if ret:
                    frame = cv2.flip(frame, 1)
                    h, w = frame.shape[:2]
                    # Simple center crop for manual trigger
                    cy, cx = h // 2 + h // 8, w // 2
                    sz = min(h, w) // 5
                    crop = frame[max(0,cy-sz):min(h,cy+sz), max(0,cx-sz):min(w,cx+sz)]
                    crop = cv2.resize(crop, (MOUTH_CROP_SIZE, MOUTH_CROP_SIZE))
                    try:
                        capture_queue.put_nowait((frame, crop, time.time()))
                        print("✓ Frame queued → processing will begin")
                    except queue.Full:
                        print("⚠  Queue full — previous frame still processing")
                else:
                    print("⚠  Failed to read frame from webcam")

            elif cmd == 'r':
                latency.report()

            elif cmd == 'a':
                print("[Toggle] AUTO_CAPTURE is read-only at runtime. Edit AUTO_CAPTURE at top of file.")

    input_thread = threading.Thread(target=input_loop, daemon=True, name="InputLoop")
    input_thread.start()

    # ── Show webcam window (must be on main thread on macOS) ──
    try:
        display_stage(cap)
    except KeyboardInterrupt:
        print("\n⚠  Interrupted by Ctrl+C")
    finally:
        pipeline_running.clear()
        time.sleep(0.5)   # Give threads a moment to stop cleanly
        cap.release()
        cv2.destroyAllWindows()
        latency.report()
        print("\n🐋 SilentAssistant complete. One more day!")


# ──────────────────────────────────────────────────────────────
# SCRIPT ENTRY POINT
# ──────────────────────────────────────────────────────────────
# This block only runs when you execute the file directly:
#   python day29_silent_assistant.py
# It does NOT run if you import this file from another script.

if __name__ == "__main__":
    main()