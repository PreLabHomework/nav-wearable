"""Hardware smoke test: run this first on the Pi, one part at a time.

    python3 smoke_test.py sensor     # prints 15 distance readings, wave a hand at 20 to 200 cm
    python3 smoke_test.py motor      # buzzes each alert pattern: slow, fast, solid
    python3 smoke_test.py camera     # saves test_frame.jpg
    python3 smoke_test.py yolo       # camera frame through YOLOv8n, prints detections (needs ultralytics)
    python3 smoke_test.py audio      # speaks a test line
"""
import sys
import time


def sensor():
    from sensor import UltrasonicSensor
    s = UltrasonicSensor()
    for _ in range(15):
        r = s.read()
        print("no echo" if r.cm is None else f"{r.cm:.1f} cm")
        time.sleep(0.3)
    s.close()


def motor():
    from contracts import Zone
    from haptic import Haptic
    h = Haptic()
    for z in (Zone.SLOW, Zone.FAST, Zone.STOP, Zone.SILENT):
        print("zone", z.name)
        h.set_zone(z)
        time.sleep(2.5)
    h.close()


def camera():
    import cv2
    from detector import PiCamera
    c = PiCamera()
    frame, _ = c.grab()
    cv2.imwrite("test_frame.jpg", frame)
    print("saved test_frame.jpg", frame.shape)
    c.close()


def yolo():
    from detector import PiCamera, YoloBackend
    c = PiCamera()
    b = YoloBackend("models/wearable_int8_640.tflite", imgsz=640)
    frame, _ = c.grab()
    for i in range(3):
        dets, ms = b.infer(frame)
        print(f"run {i}: {ms:.0f} ms", [(d[0], round(d[1], 2)) for d in dets])
    c.close()


def audio():
    from audio import AplaySpeaker
    sp = AplaySpeaker("ml_pipeline/alerts")
    for text in ("person ahead", "chair ahead", "Stop, car"):
        print("saying:", text)
        sp.say(text)
        time.sleep(2)


if __name__ == "__main__":
    cmds = {"sensor": sensor, "motor": motor, "camera": camera, "yolo": yolo, "audio": audio}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]]()
