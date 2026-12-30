#!/usr/bin/env bash
set -euo pipefail

echo "[1/5] Checking Red Hat version and NVIDIA GPU..."
cat /etc/redhat-release || true
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Install NVIDIA driver & CUDA repo for RHEL 8/9:"
  echo "  sudo dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel9/x86_64/cuda-rhel9.repo"
  echo "  sudo dnf install -y nvidia-driver cuda-toolkit-12-4"
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "[2/5] Installing Python 3.11 & build tools via dnf..."
sudo dnf install -y python3.11 python3.11-devel gcc gcc-c++ git make || true

echo "[3/5] Creating virtual environment (.venv)..."
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

echo "[4/5] Installing PyTorch (CUDA 12.1) and research dependencies..."
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
pip install -r requirements.txt

echo "[5/5] Verifying CUDA availability inside PyTorch..."
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
mkdir -p data outputs logs checkpoints
echo "Setup complete. Activate anytime with: source .venv/bin/activate"
