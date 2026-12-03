"""Export YOLOv8n to LiteRT (.tflite) FP32 and INT8 with Ultralytics, then print file sizes.

INT8 post-training quantization needs a calibration set: ~200-300 representative, unlabeled images from
the deployment domain (sidewalks, hallways, indoor). The converter runs them through the FP32 graph,
records each activation's min/max, and picks a scale S and zero point Z so r ~ S(q - Z) with q in int8.
Weights are quantized per output channel, activations per tensor.

Usage (Linux x86 or Mac only; Windows is not supported by Ultralytics LiteRT export, use WSL):
    pip install ultralytics litert-torch
    python3 quantize_int8.py --weights yolov8n.pt --calib-dir calib_images --imgsz 640
Copy the resulting *_int8.tflite to the Pi and run benchmark_latency.py there.

STATUS: run end to end on Linux x86 with Ultralytics 8.4.218 (FP32 12.8 MB, INT8 3.6 MB). Not yet run on the Pi.
"""
import argparse
import os
import shutil
import sys


def make_calib_yaml(calib_dir: str, names: dict, out="calib_nav.yaml") -> str:
    """Ultralytics reads calibration images from the dataset yaml's 'val' split. Labels are not needed."""
    imgs = [f for f in os.listdir(calib_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if len(imgs) < 100:
        print(f"WARNING: only {len(imgs)} calibration images; aim for 200-300.")
    lines = [f"path: {os.path.abspath(calib_dir)}", "train: .", "val: .", "names:"]
    lines += [f"  {i}: {n}" for i, n in names.items()]
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--calib-dir", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out-dir", default="exports")
    args = ap.parse_args()

    from ultralytics import YOLO
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.weights))[0]
    data = make_calib_yaml(args.calib_dir, YOLO(args.weights).names)
    results = {}

    # Ultralytics 8.4+ replaced format="tflite" with "litert" (Linux x86 / macOS only, pip install litert-torch).
    for tag, kw in (("fp32", {}), ("int8", {"quantize": 8, "data": data})):
        print(f"--- exporting {tag}")
        try:
            path = YOLO(args.weights).export(format="litert", imgsz=args.imgsz, **kw)
        except Exception as e:   # keep going so one failure does not lose the other
            print(f"{tag} export failed: {e}")
            continue
        dst = os.path.join(args.out_dir, f"{stem}_{tag}_{args.imgsz}.tflite")
        shutil.move(str(path), dst)
        results[tag] = os.path.getsize(dst) / 1e6
    print("\nmodel size (MB):")
    for tag, mb in results.items():
        print(f"  {tag:5s} {mb:6.2f}")
    if "fp32" in results and "int8" in results:
        print(f"  int8 is {results['fp32'] / results['int8']:.1f}x smaller than fp32")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
