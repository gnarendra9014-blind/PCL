#!/bin/bash
# ══════════════════════════════════════════════════════════════════
# Road Safety AI — Setup Script
# ══════════════════════════════════════════════════════════════════

set -e

echo ""
echo "═══════════════════════════════════════════"
echo " 🛣️  Road Safety AI — Environment Setup"
echo "═══════════════════════════════════════════"
echo ""

# ── Virtual environment ────────────────────────────────────────────
echo "📦 Creating virtual environment..."
python -m venv venv

# Activate (cross-platform)
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
    source venv/Scripts/activate
else
    source venv/bin/activate
fi

# ── Dependencies ───────────────────────────────────────────────────
echo "📥 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# ── Required directories ───────────────────────────────────────────
echo "📁 Creating required directories..."
mkdir -p uploads results models data/images/train data/images/val data/labels/train data/labels/val logs

# ── Download base YOLOv8 model ─────────────────────────────────────
echo "🤖 Downloading base YOLOv8 model (yolov8n.pt)..."
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" 2>/dev/null || \
    echo "⚠️  YOLOv8 model download skipped (no internet or ultralytics not installed)"

echo ""
echo "═══════════════════════════════════════════"
echo " ✅  Setup complete!"
echo "═══════════════════════════════════════════"
echo ""
echo "  Start API server:   python -m api.main"
echo "  Start dashboard:    streamlit run frontend/app.py"
echo "  Run tests:          pytest tests/ -v"
echo "  Run all (docker):   docker-compose up --build"
echo ""
