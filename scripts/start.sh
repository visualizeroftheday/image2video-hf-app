#!/usr/bin/env bash
set -e
export HF_HOME=${HF_HOME:-/workspace/hf_cache}
mkdir -p "$HF_HOME"
export HUGGINGFACE_HUB_CACHE="$HF_HOME"
export HF_HUB_ENABLE_HF_TRANSFER=1

if [ -d ".venv" ]; then
  source .venv/bin/activate || true
fi

exec streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-8501}
