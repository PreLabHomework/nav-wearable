"""Navigation wearable firmware entry point.

Pi:      python3 main.py --model models/wearable_fp32_640.tflite --model-tag fp32_640
         python3 main.py --model models/wearable_int8_640.tflite --model-tag int8_640
Laptop:  python3 main.py --sim --seconds 6

Control loop at LOOP_HZ: read distance, take newest detections, pair, update zone, drive the wristband,
speak if needed, log one CSV row. Inference runs on its own thread so STOP never waits on YOLO.
"""
import argparse
import time

import config as C
from alert_zones import ZoneTracker
from audio import Announcer
from logger import EventLogger
from pairing import pair


def build_hardware(args):
    if args.sim:
        import sim
        sc = sim.Scenario(args.seconds)
        return (sim.SimSensor(sc), sim.SimDetector(sc), sim.PrintHaptic(), sim.PrintSpeaker())
    from audio import AplaySpeaker, EspeakSpeaker
    from detector import DetectorWorker, PiCamera, YoloBackend
    from haptic import Haptic
    from sensor import UltrasonicSensor
    worker = DetectorWorker(PiCamera(), YoloBackend(args.model, imgsz=args.imgsz))
    worker.start()
    speaker = EspeakSpeaker() if args.speaker == "espeak" else AplaySpeaker(args.audio_dir)
    return UltrasonicSensor(), worker, Haptic(), speaker


def run(args):
    sensor, detector, haptic, speaker = build_hardware(args)
    tracker, announcer = ZoneTracker(), Announcer(speaker)
    log = EventLogger(args.log_dir, args.model_tag, {"mode": "sim" if args.sim else "hardware",
                                                     "model": args.model, "imgsz": args.imgsz})
    print(f"logging to {log.dir}")
    period = 1.0 / C.LOOP_HZ
    t_end = time.monotonic() + args.seconds if (args.sim or args.seconds > 0) else None
    try:
        while t_end is None or time.monotonic() < t_end:
            tick = time.monotonic()
            reading = sensor.read()
            dets, frame_id, detect_ms = detector.latest()
            paired = pair(dets, reading, tick)
            zone = tracker.update(paired.distance_cm, paired.cls, tick)
            haptic.set_zone(zone)
            text = announcer.decide(paired, zone, tick)
            loop_ms = (time.monotonic() - tick) * 1000.0
            log.log(tick, frame_id, paired, zone, text, detect_ms, loop_ms)
            time.sleep(max(0.0, period - (time.monotonic() - tick)))
    except KeyboardInterrupt:
        pass
    finally:
        haptic.close()
        detector.close()
        sensor.close()
        log.close()
        print("done, log in", log.dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="simulated sensor, camera, haptic and speaker")
    ap.add_argument("--model", default="models/wearable_fp32_640.tflite")
    ap.add_argument("--model-tag", default="fp32_640")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--speaker", choices=["wav", "espeak"], default="wav",
                    help="wav = recorded clips via aplay (no install needed); espeak = spoken sentences")
    ap.add_argument("--audio-dir", default="ml_pipeline/alerts")
    ap.add_argument("--seconds", type=float, default=0, help="run time; 0 = until Ctrl+C (hardware only)")
    ap.add_argument("--log-dir", default="logs")
    run(ap.parse_args())
