#!/usr/bin/env bash
# Optional isolated Python 3.11 environment for an A100 host with a CUDA 12.1-capable driver.
set -euo pipefail
dest=${STEP14A_VENV:-"$HOME/.venvs/lieposegs-step14a"}
if [[ -e "$dest" || -L "$dest" ]]; then
    echo "Keeping existing environment at $dest. Set STEP14A_VENV for a fresh location." >&2
    exit 1
fi
python3.11 -m venv "$dest"
"$dest/bin/python" -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
"$dest/bin/python" -m pip install numpy==1.26.1 Pillow huggingface_hub einops safetensors matplotlib
"$dest/bin/python" -m pip check
"$dest/bin/python" - <<'PY'
import torch, torchvision, numpy, huggingface_hub, einops, safetensors, matplotlib
if not torch.cuda.is_available():
    raise RuntimeError("No visible CUDA GPU")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
PY
printf 'export PYTHON=%q\n' "$dest/bin/python"
