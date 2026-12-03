"""Latency / FPS benchmark for one model on the Pi (or laptop). Run once per model, same images, same imgsz.

    python3 benchmark_latency.py --model yolov8n.pt --tag fp32 --images calib_images --n 200
    python3 benchmark_latency.py --model exports/yolov8n_int8_640.tflite --tag int8 --images calib_images --n 200

Reports preprocess / inference / postprocess (from Ultralytics' own timers) and end-to-end per frame,
as mean, p50, p95, p99, plus FPS, CPU temperature and throttle flags at the end. Writes bench_<tag>.json.
Warm-up frames are discarded. Close other programs and let the Pi settle (same temperature) between runs.
"""
import argparse
import glob
import json
import os
import statistics
import subprocess
import time

import numpy as np


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def summarize(xs):
    return {"mean": statistics.mean(xs), "p50": pct(xs, 50), "p95": pct(xs, 95), "p99": pct(xs, 99),
            "min": min(xs), "max": max(xs)}


def vc(arg):
    try:
        return subprocess.run(["vcgencmd", arg], capture_output=True, text=True, timeout=1).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--images", default=None, help="folder of jpg/png; random noise frames if omitted")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()

    from ultralytics import YOLO
    import cv2
    model = YOLO(args.model, task="detect")

    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")) + glob.glob(os.path.join(args.images, "*.png"))) \
        if args.images else []
    frames = [cv2.imread(f) for f in files[:args.n]] if files else \
        [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(8)]
    print(f"{len(frames)} distinct frames, cycling to {args.n + args.warmup} runs")

    pre, inf, post, e2e = [], [], [], []
    for i in range(args.n + args.warmup):
        frame = frames[i % len(frames)]
        t0 = time.perf_counter()
        r = model.predict(frame, imgsz=args.imgsz, verbose=False)[0]
        dt = (time.perf_counter() - t0) * 1000.0
        if i >= args.warmup:
            pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"])
            post.append(r.speed["postprocess"]); e2e.append(dt)

    out = {"tag": args.tag, "model": args.model, "imgsz": args.imgsz, "n": args.n,
           "size_mb": os.path.getsize(args.model) / 1e6 if os.path.isfile(args.model) else None,
           "preprocess_ms": summarize(pre), "inference_ms": summarize(inf),
           "postprocess_ms": summarize(post), "end_to_end_ms": summarize(e2e),
           "fps_mean": 1000.0 / statistics.mean(e2e), "temp": vc("measure_temp"), "throttled": vc("get_throttled")}
    with open(f"bench_{args.tag}.json", "w") as f:
        json.dump(out, f, indent=2)
    e = out["end_to_end_ms"]
    print(f"{args.tag}: e2e mean {e['mean']:.1f} ms  p50 {e['p50']:.1f}  p95 {e['p95']:.1f}  "
          f"p99 {e['p99']:.1f}  ->  {out['fps_mean']:.1f} FPS  | inference only {out['inference_ms']['mean']:.1f} ms"
          f"  | {out['temp']} {out['throttled']}")


if __name__ == "__main__":
    main()
