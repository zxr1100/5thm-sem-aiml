#!/bin/bash
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "============================================================"
echo "  GPAR: AI-POWERED PREDICTIVE ROUTING FOR COMPUTER NETWORKS "
echo "  5th Sem AIML (IS353IA) - Lab Part B Project"
echo "============================================================"

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "[1/4] Creating virtual environment..."
    python3 -m venv venv
    ./venv/bin/pip install --upgrade pip
    ./venv/bin/pip install -r requirements.txt
else
    echo "[1/4] Virtual environment detected."
fi

# Check if database or models are present
if [ ! -f "data/gpar_database.sqlite" ] || [ ! -f "ml/saved_models/random_forest.joblib" ]; then
    echo "[2/4] Initializing ML models and seeding database..."
    ./venv/bin/python scripts/seed_demo_data.py
else
    echo "[2/4] Machine Learning models and SQLite database verified."
fi

# Run fast self-test
echo "[3/4] Running automated test suite (pytest)..."
./venv/bin/pytest -q --disable-warnings

# Start Flask server
echo "[4/4] Starting Web Application Server..."
echo "  -> Access Cockpit at: http://127.0.0.1:5001"
echo "  -> Press CTRL+C to stop"
echo "============================================================"
exec ./venv/bin/python app.py

