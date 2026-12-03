# AI-Assisted Navigation Wearable (ECE 554)

A wearable obstacle alert for visually impaired users, built on a Raspberry Pi 4 B. An ultrasonic sensor
measures how close the nearest obstacle is and sets the urgency; a camera running YOLOv8n (INT8, nine
navigation classes) names what it is. Urgency reaches the user through a vibration wristband, and the object
name through recorded audio clips.

## How it works

- **Sensor sets urgency, camera names the object.** The control loop runs at 20 Hz. A detector thread feeds it
  camera detections, and each tick is written to a CSV log.
- **Alert zones** (distance from the ultrasonic sensor):

  | Zone | Distance | Wristband |
  |---|---|---|
  | STOP | 75 cm or closer | solid |
  | FAST | up to 150 cm | pulse 0.10 s on, 0.25 s off |
  | SLOW | up to 300 cm | pulse 0.15 s on, 0.85 s off |
  | SILENT | beyond 300 cm | off |

  A 10 cm hysteresis band and a 0.5 s hold on a lost echo stop the alert from flickering.
- **Pairing.** A detection is paired with the distance reading only when it sits in the centre band of the
  camera (66 degree horizontal field of view) that the sensor cone (10 degree half-angle, placeholder value)
  covers. Detections need confidence of at least 0.35 and are ignored when older than 1.0 s; distance readings
  older than 0.3 s are ignored.
- **Classes:** person, chair, bicycle, car, dog, bench, backpack, traffic light, stop sign. Traffic light and
  stop sign are information only: they are announced but never drive urgency.

## Results

Measured on the Pi 4 (one run each). Accuracy is on a 105-image COCO val2017 subset (the 54 COCO classes that appear in it);
latency is the median on a replay video (35 frames). Details, per-class numbers and figures: [results/RESULTS.md](results/RESULTS.md).

| Model | Size | mAP50 | mAP50-95 | Inference | Capture to detections | About FPS |
|---|---|---|---|---|---|---|
| FP32 640 | 12.8 MB | 0.497 | 0.360 | 513 ms | 531 ms | 1.9 |
| INT8 640 | 3.6 MB | 0.478 | 0.347 | 198 ms | 213 ms | 4.7 |
| FP32 320 | 12.8 MB | 0.382 | 0.276 | 109 ms | 119 ms | 8.4 |
| INT8 320 | 3.6 MB | 0.371 | 0.268 | 51 ms | 61 ms | 16.5 |

INT8 quantization costs about 1 to 2 mAP50 points at the same input size. Halving the input to 320 px costs
about 12 points but gives a further 4x speed-up, so INT8 at 320 px is about 10x faster and 3.5x smaller than the
FP32 640 baseline at the price of roughly 13 mAP50 points.

## Quick start

On the Pi (setup and wiring in [docs/RUNBOOK.md](docs/RUNBOOK.md)):

```
cd ~/nav-wearable
source ~/navenv/bin/activate
python main.py --model models/wearable_int8_640.tflite --model-tag int8_640 --seconds 120
```

With no hardware, on any computer: `python main.py --sim --seconds 6`.
Tests (19 unit tests): `python -m unittest discover -s tests`.

## Repository layout

| Path | Contents |
|---|---|
| `main.py` | entry point: control loop, wiring of all parts |
| `config.py`, `contracts.py` | tunable constants, shared data types |
| `alert_zones.py`, `pairing.py` | zone logic with hysteresis, sensor-camera pairing rule |
| `detector.py`, `sensor.py`, `haptic.py`, `audio.py`, `logger.py` | camera + YOLO worker, ultrasonic sensor, vibration output, recorded-clip audio, CSV log |
| `sim.py` | simulated hardware for running without the Pi |
| `smoke_test.py`, `bench_sensor.py` | per-part hardware checks, sensor accuracy and cone bench |
| `quantize_int8.py`, `benchmark_latency.py` | INT8 export helper, latency benchmark |
| `ml_pipeline/` | model export, accuracy evaluation, replay benchmark scripts, alert clips |
| `models/` | four exported `.tflite` models (FP32 and INT8, 640 and 320) |
| `tests/` | unit tests |
| `docs/RUNBOOK.md` | Pi access, demo, wiring, checks, troubleshooting |
| `results/` | accuracy and latency summary, per-class numbers (CSV), confusion matrices, curves and validation examples |

## Limitations

- The detector is the COCO-pretrained YOLOv8n checkpoint, filtered to nine classes. It was **not fine-tuned**
  on navigation data. Backpack and chair are weak (see results).
- Accuracy uses a 105-image subset and one run per model, so differences of about 0.01 are within noise.
- The zone edges, sensor cone angle and pulse timings are starting values. The sensor bench scripts are
  included, but calibrated values are not yet in `config.py`.
- Latency covers camera decode and detection only, not the physical delay of the alert. Outdoor and sunlight
  trials are not included.

## Sources

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), checkpoint `yolov8n.pt`,
  version 8.4.212; LiteRT export via `ai-edge-litert`.
- [COCO 2017](https://cocodataset.org): val images for the accuracy subset, 225 train images as the INT8
  calibration set.
- Alert audio clips were recorded by the team. Third-party components keep their own licenses.
