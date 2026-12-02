#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PORT="${PORT:-8050}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ ! -d checkpoints/LightNav-0 ]]; then
  echo 'Missing checkpoints/LightNav-0; run scripts/download_model.sh first.' >&2
  exit 1
fi
exec lightnav-serve --task vln --model_path checkpoints/LightNav-0 --backend hf
