"""Camera + YOLOv8n inference on a worker thread.

The control loop (20 Hz) never waits on inference: it asks DetectorWorker.latest() for the newest result.
Backend: Ultralytics YOLO(model_path) handles both .pt (FP32) and exported .tflite (FP32 or INT8),
so the same code path runs both models and the comparison is apples to apples.
Detections are filtered to config.NAV_CLASSES and returned with normalized (0..1) boxes.
"""
import threading
import time
from typing import List, Tuple

import config as C
from contracts import Detection


class PiCamera:
    """Camera Module 3 through picamera2. 'RGB888' in picamera2 is already BGR in memory, which is what
    Ultralytics expects for numpy input."""
    def __init__(self, size=(640, 480)):
        from picamera2 import Picamera2   # imported here so the logic tests run on any machine
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_preview_configuration(main={"size": size, "format": "RGB888"}))
        self.cam.start()
        time.sleep(2.0)

    def grab(self):
        return self.cam.capture_array(), time.monotonic()

    def close(self):
        self.cam.stop()
        self.cam.close()


class YoloBackend:
    def __init__(self, model_path: str, imgsz: int = 640, conf: float = 0.25, iou: float = 0.45):
        from ultralytics import YOLO   # imported here so the logic tests run on any machine
        self.model = YOLO(model_path, task="detect")
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.names = self.model.names
        # filter inside NMS: only our nine classes are scored and suppressed
        self.class_ids = [i for i, n in self.names.items() if n in C.NAV_CLASSES]

    def infer(self, frame_bgr) -> Tuple[List[tuple], float]:
        t0 = time.perf_counter()
        r = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                               classes=self.class_ids, device="cpu", verbose=False)[0]
        ms = (time.perf_counter() - t0) * 1000.0
        h, w = r.orig_shape
        out = []
        for b in r.boxes:
            name = self.names[int(b.cls)]
            if name not in C.NAV_CLASSES:
                continue
            x1, y1, x2, y2 = (float(v) for v in b.xyxy[0])
            out.append((name, float(b.conf), (x1 / w, y1 / h, x2 / w, y2 / h)))
        return out, ms


class DetectorWorker(threading.Thread):
    def __init__(self, camera, backend):
        super().__init__(daemon=True)
        self.camera, self.backend = camera, backend
        self._lock = threading.Lock()
        self._dets: List[Detection] = []
        self._frame_id = 0
        self._ms = None
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            frame, t = self.camera.grab()
            raw, ms = self.backend.infer(frame)
            dets = [Detection(c, p, box, t) for c, p, box in raw]
            with self._lock:
                self._dets, self._ms = dets, ms
                self._frame_id += 1

    def latest(self):
        with self._lock:
            return list(self._dets), self._frame_id, self._ms

    def close(self):
        self._halt.set()
        self.join(timeout=2.0)
