#!/bin/bash
# Run ONCE on the login node:  bash setup.sh
# Creates the Python environment and downloads the three models (login node has internet).
set -e
source "$(dirname "$0")/config.sh"
mkdir -p "$WORKDIR" "$HF_HOME"

module load "$PY_MODULE"
python -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip
pip install torch transformers accelerate pandas requests sentence-transformers matplotlib huggingface_hub

# Hugging Face login: paste your Read token (huggingface.co/settings/tokens).
# The licences of all three models must already be accepted on the website with this account.
python -c "from huggingface_hub import login; login()"

for m in $MODELS; do
  echo "Downloading $m"
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$m', allow_patterns=['*.json','*.safetensors','*.model','*.txt','tokenizer*'])"
done
du -sh "$HF_HOME"
echo "Setup done."
