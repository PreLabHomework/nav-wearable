#!/usr/bin/env bash
# Run once on the Pi (Raspberry Pi OS 64-bit, Bookworm, Python 3.11). Needs internet.
set -e
sudo apt update
sudo apt install -y python3-picamera2 python3-gpiozero python3-opencv python3-venv espeak-ng alsa-utils
# venv that can still see the apt-installed picamera2 / gpiozero / opencv
python3 -m venv --system-site-packages ~/navenv
source ~/navenv/bin/activate
# same ultralytics version the export used; ai-edge-litert runs the .tflite models
pip install "ultralytics==8.4.212" ai-edge-litert
python3 -c "import ultralytics, ai_edge_litert; print('ultralytics', ultralytics.__version__, 'ok')"
echo "done. next: source ~/navenv/bin/activate && python3 smoke_test.py camera"
