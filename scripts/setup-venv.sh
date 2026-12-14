#!/bin/bash
# Builds the phased-omr venv on the UFAL cluster. Run on a head node (sol*, lrc*) from the repository root.
# The venv lives on troja scratch: the home and Mala Strana quotas are too small for it. Nothing is cached by pip,
# to save quota.
set -euo pipefail

PY="${PY:-/opt/python/3.10.7/bin/python3.10}"
VENV="${VENV:-/lnet/troja/work/people/shatri/phased-omr/venv}"
export PIP_NO_CACHE_DIR=1
export TMPDIR="${TMPDIR:-/lnet/troja/work/people/shatri/phased-omr/.tmp}"
mkdir -p "$TMPDIR"

"$PY" --version
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --upgrade pip

# torch >= 2.6 is required by hannoree; the cu124 build is the closest to the cluster's CUDA 12.3 driver
pip install "torch==2.6.*" "torchvision==0.21.*" --index-url https://download.pytorch.org/whl/cu124

# The package itself, editable, then Zeus without its TensorFlow dependencies (see requirements-zeus.txt)
pip install -e .
pip install --no-deps --ignore-requires-python -r requirements-zeus.txt

# C-RADIOv4's remote code imports these
pip install "timm>=1.0" "open_clip_torch>=2.24" "einops>=0.8"

python -c "import torch, transformers, zeus; from importlib.metadata import version; print('torch', torch.__version__, '| transformers', transformers.__version__, '| hannoree', version('hannoree'))"
echo "setup-venv.sh done"
