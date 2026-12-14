#!/usr/bin/env bash
# One-time environment setup for train_xtts.py on a Linux GPU box.
# Builds its own Python 3.11 environment, so it does not matter what the image ships with.
#   bash setup_linux.sh            -> environment in ./.venv
#   VENV_DIR=/some/path bash setup_linux.sh
set -euo pipefail
cd "$(dirname "$0")"
VENV_DIR="${VENV_DIR:-$PWD/.venv}"

if ! command -v uv >/dev/null 2>&1; then
  echo ">> Installing uv (Python/package manager from astral.sh)"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

echo ">> Creating Python 3.11 environment in $VENV_DIR"
uv venv --python 3.11 "$VENV_DIR"

# On Linux the PyPI builds of torch/torchaudio 2.2.2 are the CUDA 12.1 builds.
echo ">> Installing pinned packages"
uv pip install --python "$VENV_DIR/bin/python" \
  torch==2.2.2 torchaudio==2.2.2 -r requirements.txt -c constraints.txt

echo ">> Checking the install"
"$VENV_DIR/bin/python" - <<'PY'
import torch, TTS, trainer
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTTrainer  # noqa: F401
print("torch", torch.__version__, "| CUDA build", torch.version.cuda, "| TTS", TTS.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU:", p.name, f"{p.total_memory / 2**30:.0f} GB")
else:
    print("WARNING: no CUDA GPU visible to torch")
PY
echo ">> Done. Activate with: source $VENV_DIR/bin/activate"
