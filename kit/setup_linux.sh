#!/bin/bash
# Mackay vision kit: one-time setup on Linux (the steps of 1_SETUP.bat; tested 14 Dec 2026 on Ubuntu 24.04, RTX A5000).
# venv in kit/venv, the AI PC's package versions (GPU versions when nvidia-smi works), then the kit check.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3.12}
command -v "$PY" >/dev/null || { echo "Python 3.12 not found (sudo apt install python3.12 python3.12-venv)"; exit 1; }
[ -x venv/bin/python ] || "$PY" -m venv venv
venv/bin/python -m pip install --upgrade pip
if venv/bin/python gpu_ok.py; then
  echo "Installing the GPU versions, as on the AI PC (about 2.5 GB)"
  # torchvision from the same CUDA index, so its compiled ops match torch's CUDA build
  venv/bin/pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
  venv/bin/pip install -r requirements_gpu.txt || venv/bin/pip install -r requirements_gpu_any.txt
else
  echo "Installing the CPU versions"
  venv/bin/pip install -r requirements.txt || venv/bin/pip install -r requirements_any.txt
fi
venv/bin/python check_kit.py
