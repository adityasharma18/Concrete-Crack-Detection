#!/usr/bin/env bash
# Start the crack-detection app inside WSL (TensorFlow is blocked on Windows by Smart App Control).
# From Windows:  wsl -d Ubuntu -- bash /mnt/c/Users/PSSL0083/Downloads/Concrete-Crack-Detection/serve.sh
# Then open http://localhost:8000
cd "$(dirname "$(readlink -f "$0")")"
export TF_CPP_MIN_LOG_LEVEL=2
exec ~/crack-venv/bin/python -u -m uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"
