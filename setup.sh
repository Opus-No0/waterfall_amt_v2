#!/usr/bin/env bash
set -e

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -U pip
pip install -r requirements.txt

pip install torch torchaudio torchvision

echo "Optional: install FluidSynth system library for best audio on macOS:"
echo "  brew install fluidsynth"

echo "Done. Try:"
echo "  python run.py --audio test.wav"
