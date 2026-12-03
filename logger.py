"""Event log. One CSV row per control-loop tick, plus a meta.json describing the run.

Columns (events.csv):
  t_wall       ISO wall-clock time
  t_mono_s     seconds since the run started (monotonic)
  frame_id     counter of the latest processed camera frame
  model_tag    e.g. yolov8n_fp32 or yolov8n_int8, set with --model-tag
  distance_cm  ultrasonic reading, empty if no valid echo
  paired       1 if a camera detection sat inside the sensor cone, else 0
  det_cls      class paired with the distance, empty if unpaired
  det_conf     confidence of that detection
  aside        objects outside the cone, e.g. "chair:left|dog:right"
  info         info-only classes seen, e.g. "traffic light"
  zone         0 silent, 1 slow, 2 fast, 3 stop
  zone_name    SILENT / SLOW / FAST / STOP
  audio_text   text spoken this tick, empty if none
  detect_ms    detector time for the latest frame (ms)
  loop_ms      duration of this control-loop tick (ms)
  temp_c       CPU temperature (updated every 2 s)
  throttled    vcgencmd get_throttled value (0x0 means clean)
"""
import csv
import json
import os
import subprocess
import time
from typing import Optional

import config as C

FIELDS = ["t_wall", "t_mono_s", "frame_id", "model_tag", "distance_cm", "paired", "det_cls", "det_conf",
          "aside", "info", "zone", "zone_name", "audio_text", "detect_ms", "loop_ms", "temp_c", "throttled"]


def _vcgencmd(arg: str) -> Optional[str]:
    try:
        out = subprocess.run(["vcgencmd", arg], capture_output=True, text=True, timeout=1)
        return out.stdout.strip() if out.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


class SystemMonitor:
    """Reads Pi temperature and throttle flags at most every few seconds (vcgencmd is slow)."""
    def __init__(self, every_s: float = 2.0):
        self.every_s = every_s
        self._t = -1e9
        self._cache = ("", "")

    def read(self, now: float):
        if now - self._t >= self.every_s:
            self._t = now
            temp = _vcgencmd("measure_temp")           # temp=48.3'C
            thr = _vcgencmd("get_throttled")           # throttled=0x0
            temp_c = temp.split("=")[1].split("'")[0] if temp and "=" in temp else ""
            thr_v = thr.split("=")[1] if thr and "=" in thr else ""
            self._cache = (temp_c, thr_v)
        return self._cache


class EventLogger:
    def __init__(self, log_dir: str, model_tag: str, extra_meta: Optional[dict] = None):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.dir = os.path.join(log_dir, stamp)
        os.makedirs(self.dir, exist_ok=True)
        self.model_tag = model_tag
        self._t0 = time.monotonic()
        meta = {
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_tag": model_tag,
            "zone_edges_cm": {z.name: v for z, v in C.ZONE_EDGES_CM.items()},
            "hysteresis_cm": C.HYSTERESIS_CM,
            "conf_min": C.CONF_MIN,
            "camera_hfov_deg": C.CAMERA_HFOV_DEG,
            "sensor_cone_half_deg": C.SENSOR_CONE_HALF_DEG,
            "loop_hz": C.LOOP_HZ,
        }
        meta.update(extra_meta or {})
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        self._f = open(os.path.join(self.dir, "events.csv"), "w", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=FIELDS)
        self._w.writeheader()
        self._mon = SystemMonitor()

    def log(self, now: float, frame_id: int, paired, zone, audio_text, detect_ms, loop_ms) -> None:
        temp_c, throttled = self._mon.read(now)
        aside = "|".join(f"{c}:{s}" for c, s in paired.aside)
        row = {
            "t_wall": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "t_mono_s": f"{now - self._t0:.3f}",
            "frame_id": frame_id,
            "model_tag": self.model_tag,
            "distance_cm": "" if paired.distance_cm is None else f"{paired.distance_cm:.1f}",
            "paired": int(paired.paired),
            "det_cls": paired.cls or "",
            "det_conf": f"{paired.conf:.2f}" if paired.paired else "",
            "aside": aside,
            "info": "|".join(paired.info),
            "zone": int(zone),
            "zone_name": zone.name,
            "audio_text": audio_text or "",
            "detect_ms": "" if detect_ms is None else f"{detect_ms:.1f}",
            "loop_ms": f"{loop_ms:.1f}",
            "temp_c": temp_c,
            "throttled": throttled,
        }
        self._w.writerow(row)
        self._f.flush()

    def close(self) -> None:
        self._f.close()
