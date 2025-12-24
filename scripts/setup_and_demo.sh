#!/usr/bin/env bash
set -euo pipefail

# Run from repo root for predictable paths
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> Creating virtual environment"
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

echo "==> Installing dependencies"
python -m pip install --upgrade pip
pip install -e .

echo "==> CLI usage"
python -m dialogue_transcriber.cli --help | head -n 40

echo "==> Running demo transcription (requires HF token for diarization unless --no-diarization)"
mkdir -p outputs
python -m dialogue_transcriber.cli \
  --audio test.mp3 \
  --output outputs/demo-transcript \
  --format markdown \
  --language ru \
  --model whisper-large-v3-turbo-8bit

echo "Demo complete. Outputs in outputs/demo-transcript.*"
