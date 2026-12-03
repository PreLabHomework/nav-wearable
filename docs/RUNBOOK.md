# Runbook: running the wearable on the Pi

Everything runs end to end on the Pi: camera, YOLO (INT8 or FP32), ultrasonic sensor, vibration output,
pairing, alert zones and the run log.

## Get a shell on the Pi

1. Go to connect.raspberrypi.com and sign in with the team login.
2. Open device **Thinker**, click **Connect via**, then **Remote shell**. There is no sudo password, so do
   not use `sudo`. For the desktop (needed for Bluetooth pairing) choose **Screen sharing** instead.
3. Every new shell, run these two lines first (the prompt then starts with `(navenv)`):

```
cd ~/nav-wearable
source ~/navenv/bin/activate
```

4. Paste long commands one at a time. The browser terminal splits long pasted lines.

Software on the Pi: Raspberry Pi OS (Debian 13), Python 3.13, a venv `~/navenv` created with
`python3 -m venv --system-site-packages ~/navenv` (so the system `picamera2`, `gpiozero` and OpenCV stay
visible), then `TMPDIR=$HOME/tmp pip install "ultralytics==8.4.212" ai-edge-litert`. `/tmp` is a RAM disk,
hence the `TMPDIR`. Audio uses `aplay` with the recorded clips; `espeak-ng` is the fallback voice.

## Demo

```
python main.py --model models/wearable_int8_640.tflite --model-tag int8_640 --seconds 120
```

Hold the vibration module and walk the camera and sensor toward a person or a chair. The wristband goes from
nothing to a slow pulse, a fast pulse and then solid as you get closer. Ctrl+C stops it. For the FP32
comparison use `models/wearable_fp32_640.tflite --model-tag fp32_640`; for more speed use
`wearable_int8_320.tflite --imgsz 320`.

Summarise any run from its log:

```
L=$(ls -d logs/*/ | tail -1)
cut -d, -f12 $L/events.csv | sort | uniq -c              # ticks per zone
cut -d, -f6,7 $L/events.csv | sort | uniq -c | sort -rn   # paired vs unpaired
```

## Hardware checks

```
python smoke_test.py camera
python smoke_test.py sensor
python smoke_test.py motor
python smoke_test.py yolo
python smoke_test.py audio
```

The camera must show `imx708` in `rpicam-hello --list-cameras`. The motor runs slow, fast, solid, off. The
sensor prints distances that follow your hand. `aplay: audio open error` means no audio device is selected;
`aplay -l` lists them (wired headphones on the 3.5 mm jack, or Bluetooth through Screen sharing).

## Sensor bench

Flat target (such as a book) and a tape measure:

```
python bench_sensor.py accuracy 30 60 100 150 200 300
python bench_sensor.py cone --distance 150
```

Outputs `bench_sensor_accuracy.csv` and `bench_sensor_cone.csv`. For the cone, take the largest `angle_deg`
whose `detect_rate` is 0.8 or higher and set it as `SENSOR_CONE_HALF_DEG` in `config.py`. Zone edges
(`ZONE_EDGES_CM`, currently STOP 75, FAST 150, SLOW 300) are tuned in the same file.

## Power and heat

Run the demo command for 10+ minutes on the power bank, then:

```
vcgencmd get_throttled     # 0x0 is clean
vcgencmd measure_temp
```

Measured so far: 0x0 and 46.7 C during the latency benchmark.

## Re-running the model evaluation

On a machine with the COCO val subset (set its path in the dataset YAML):

```
python ml_pipeline/evaluate_model.py --model models/wearable_fp32_640.tflite --data <coco.yaml> --imgsz 640 --name fp32_640
python ml_pipeline/evaluate_model.py --model models/wearable_int8_640.tflite --data <coco.yaml> --imgsz 640 --name int8_640
python ml_pipeline/evaluate_model.py --model models/wearable_fp32_320.tflite --data <coco.yaml> --imgsz 320 --name fp32_320
python ml_pipeline/evaluate_model.py --model models/wearable_int8_320.tflite --data <coco.yaml> --imgsz 320 --name int8_320
```

The four models were produced by `ml_pipeline/export_wearable.py`, which needs x86-64 Linux and Python 3.12
(see `ml_pipeline/README.txt`).

## Wiring (BCM pins)

| Part | Pi pin |
|---|---|
| Vibration VCC | pin 2 (5 V) |
| Vibration IN | pin 12 (GPIO18) |
| Vibration GND | pin 14 |
| Sensor VCC | pin 1 (3.3 V) |
| Sensor GND | pin 6 |
| Sensor TRIG | pin 16 (GPIO23) |
| Sensor ECHO | pin 18 (GPIO24) |

Sensor VCC goes on 3.3 V on purpose, so ECHO stays at 3.3 V. Never put sensor VCC on a 5 V pin. Camera: white
ribbon in the CAMERA port, blue tab toward the USB/Ethernet side. Mount the sensor and camera side by side on
one bracket pointing the same way; the pairing rule assumes this.

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera not detected | Power off, reseat the ribbon, check the black latch is pushed down |
| All frames empty | The camera needs a 2 s warm-up (set in `detector.py`) and light |
| Sensor always "no echo" | Check TRIG and ECHO are not swapped, and that VCC is on pin 1 |
| Motor silent | VCC must be on a 5 V pin (needs at least 3.7 V) |
| `no space left on device` while installing | `TMPDIR=$HOME/tmp pip install ...` |
| `aplay audio open error` | No audio device; plug in headphones or pair Bluetooth |
| `PWMSoftwareFallback` warning | Harmless |
| Shell connection dropped | Reconnect and run the `cd` and `source` lines again |

Optional, untested: start on boot with `crontab -e` and
`@reboot sleep 30 && cd $HOME/nav-wearable && $HOME/navenv/bin/python main.py --model models/wearable_int8_640.tflite --model-tag int8_640 > $HOME/demo.log 2>&1`.
