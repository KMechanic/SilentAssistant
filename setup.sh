#!/bin/bash
# ╔══════════════════════════════════════════════════════╗
# ║  SilentAssistant — Mac M4 Setup Script              ║
# ║  Run this once to set up your environment           ║
# ╚══════════════════════════════════════════════════════╝
#
# HOW TO USE:
#   chmod +x setup.sh
#   ./setup.sh
#
# WHAT THIS DOES (step by step):
#   1. Checks you have Python 3
#   2. Creates a virtual environment (venv) — an isolated Python sandbox
#   3. Activates the venv
#   4. Installs all required packages inside the venv
#   5. Checks ollama and pulls required models
#   6. Prints instructions for running the project

set -e  # Exit immediately if any command fails

echo ""
echo "═══════════════════════════════════════════════════"
echo "  🚀  SilentAssistant Setup — Mac M4"
echo "═══════════════════════════════════════════════════"
echo ""

# ── STEP 1: Check Python version ──────────────────────────────
echo "📌 Step 1: Checking Python..."
PYTHON=$(which python3 2>/dev/null || which python 2>/dev/null)
if [ -z "$PYTHON" ]; then
    echo "❌ Python not found!"
    echo "   Install it from: https://www.python.org/downloads/"
    exit 1
fi

PY_VERSION=$($PYTHON --version 2>&1)
echo "   Found: $PY_VERSION at $PYTHON"

# Check Python is at least 3.9
PY_MINOR=$($PYTHON -c "import sys; print(sys.version_info.minor)")
PY_MAJOR=$($PYTHON -c "import sys; print(sys.version_info.major)")
if [ "$PY_MAJOR" -lt 3 ] || ([ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 9 ]); then
    echo "❌ Python 3.9+ required. You have Python $PY_MAJOR.$PY_MINOR"
    echo "   Install Python 3.11 from https://www.python.org/downloads/"
    exit 1
fi
echo "   ✓ Python version OK"
echo ""

# ── STEP 2: Create Virtual Environment ───────────────────────
# A virtual environment = an isolated Python installation just for this project.
# It prevents conflicts with other Python projects on your Mac.
# Think of it like a clean room where only this project's packages live.
echo "📌 Step 2: Creating virtual environment..."
if [ -d "venv" ]; then
    echo "   ⚠  'venv' directory already exists. Using existing venv."
else
    $PYTHON -m venv venv
    echo "   ✓ Virtual environment created in ./venv/"
fi
echo ""

# ── STEP 3: Activate the Virtual Environment ─────────────────
# "Activating" means: when you type 'python' or 'pip', use the venv's
# versions instead of the system-wide versions.
echo "📌 Step 3: Activating virtual environment..."
source venv/bin/activate
echo "   ✓ venv activated (prompt may change to show '(venv)')"
echo "   Python now: $(which python)"
echo ""

# ── STEP 4: Upgrade pip ───────────────────────────────────────
# pip is the package installer. Keeping it updated avoids weird errors.
echo "📌 Step 4: Upgrading pip..."
pip install --upgrade pip --quiet
echo "   ✓ pip upgraded to $(pip --version | cut -d' ' -f2)"
echo ""

# ── STEP 5: Install packages ──────────────────────────────────
# Each package and why we need it:
#
# mediapipe==0.10.33 → Google AI: detects your face and finds mouth landmarks
# opencv-python      → Reads webcam frames, draws on screen, handles images
# requests           → Sends HTTP requests to ollama API (faster than subprocess)
# pyttsx3            → Text-to-speech: reads AI responses out loud
# numpy              → Array/matrix math (used internally by cv2 and mediapipe)
#
echo "📌 Step 5: Installing Python packages..."
echo "   (This may take 2-5 minutes on first run...)"
echo ""

echo "   Installing mediapipe 0.10.33..."
pip install "mediapipe==0.10.33" --quiet
echo "   ✓ mediapipe installed"

echo "   Installing opencv-python..."
pip install opencv-python --quiet
echo "   ✓ opencv-python installed"

echo "   Installing requests..."
pip install requests --quiet
echo "   ✓ requests installed"

echo "   Installing pyttsx3..."
pip install pyttsx3 --quiet
echo "   ✓ pyttsx3 installed"

echo "   Installing numpy (usually already a dependency)..."
pip install numpy --quiet
echo "   ✓ numpy installed"

echo ""
echo "   All packages installed! Verifying..."
python -c "import mediapipe; print(f'   ✓ mediapipe {mediapipe.__version__}')"
python -c "import cv2; print(f'   ✓ opencv-python {cv2.__version__}')"
python -c "import requests; print(f'   ✓ requests {requests.__version__}')"
python -c "import pyttsx3; print(f'   ✓ pyttsx3 OK')"
echo ""

# ── STEP 6: Check Homebrew (needed for ollama) ───────────────
echo "📌 Step 6: Checking Homebrew..."
if ! command -v brew &>/dev/null; then
    echo "   ⚠  Homebrew not found."
    echo "   Install it (required for ollama):"
    echo "   /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
else
    echo "   ✓ Homebrew found at $(which brew)"
fi
echo ""

# ── STEP 7: Check ollama ──────────────────────────────────────
echo "📌 Step 7: Checking ollama..."
if ! command -v ollama &>/dev/null; then
    echo "   ⚠  ollama not found. Installing..."
    if command -v brew &>/dev/null; then
        brew install ollama
        echo "   ✓ ollama installed via Homebrew"
    else
        echo "   ❌ Cannot auto-install ollama (Homebrew missing)"
        echo "   → Install manually from: https://ollama.com/download"
        echo "   → Or run: curl -fsSL https://ollama.com/install.sh | sh"
    fi
else
    echo "   ✓ ollama found at $(which ollama)"
fi
echo ""

# ── STEP 8: Pull ollama models ───────────────────────────────
echo "📌 Step 8: Pulling AI models (may take 5-15 min on first run)..."
echo ""
echo "   You need 2 models:"
echo "   • moondream  (~1.8GB) — vision model: describes what camera sees"
echo "   • qwen2.5:3b (~2.0GB) — language model: generates responses"
echo ""

# Check if ollama is running (start it if not)
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
    echo "   Starting ollama server in background..."
    ollama serve &>/tmp/ollama_serve.log &
    sleep 3
    echo "   ✓ ollama server started"
fi

echo "   Pulling moondream..."
ollama pull moondream
echo "   ✓ moondream ready"

echo ""
echo "   Pulling qwen2.5:3b..."
ollama pull qwen2.5:3b
echo "   ✓ qwen2.5:3b ready"
echo ""

# ── STEP 9: Camera permissions check ─────────────────────────
echo "📌 Step 9: Camera permissions..."
echo "   On macOS, you need to grant Terminal camera access."
echo "   First run will prompt automatically."
echo "   If denied: System Settings → Privacy & Security → Camera → Terminal ✓"
echo ""

# ── DONE ─────────────────────────────────────────────────────
echo "═══════════════════════════════════════════════════"
echo "  ✅  Setup complete!"
echo "═══════════════════════════════════════════════════"
echo ""
echo "  HOW TO RUN:"
echo ""
echo "  Terminal 1 (keep open):"
echo "    ollama serve"
echo ""
echo "  Terminal 2:"
echo "    source venv/bin/activate"
echo "    python main.py"
echo ""
echo "  CONTROLS (in Terminal 2):"
echo "    s + Enter   → trigger one pipeline cycle"
echo "    r + Enter   → show latency report"  
echo "    q + Enter   → quit"
echo ""
echo "  DEACTIVATE venv when done:"
echo "    deactivate"
echo ""