#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p checkpoints
if [[ -e checkpoints/LightNav-0 ]]; then
  echo 'checkpoints/LightNav-0 already exists; refusing to overwrite' >&2
  exit 1
fi
if ! command -v hf >/dev/null 2>&1; then
  echo 'Install the official Hugging Face CLI (huggingface_hub) first.' >&2
  exit 1
fi
hf download LightOriginsHQ/LightNav-0 --local-dir checkpoints/LightNav-0
