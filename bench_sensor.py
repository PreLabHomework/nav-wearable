"""Bench the HC-SR04P on the Pi. Produces the numbers that replace our placeholder thresholds.

accuracy: put a flat object at each known distance (tape measure), press Enter, we record N readings.
    python3 bench_sensor.py accuracy 30 60 100 150 200 300
cone:     object at a fixed distance, slide it sideways in steps; we record whether it is still detected.
    python3 bench_sensor.py cone --distance 150 --steps 0 10 20 30 40 50 60
Results are written to bench_sensor_<mode>.csv. Use the cone result to set SENSOR_CONE_HALF_DEG
(half_angle = atan(last_detected_offset / distance)).
"""
import argparse
import csv
import math
import statistics
import time


def sample(sensor, n, gap=0.06):
    vals, misses = [], 0
    for _ in range(n):
        r = sensor.read()
        if r.cm is None:
            misses += 1
        else:
            vals.append(r.cm)
        time.sleep(gap)
    return vals, misses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["accuracy", "cone"])
    ap.add_argument("distances", nargs="*", type=float)
    ap.add_argument("--distance", type=float, default=150.0)
    ap.add_argument("--steps", nargs="*", type=float, default=[0, 10, 20, 30, 40, 50, 60])
    ap.add_argument("-n", type=int, default=50)
    args = ap.parse_args()

    from sensor import UltrasonicSensor
    s = UltrasonicSensor()
    rows = []
    try:
        if args.mode == "accuracy":
            for d in args.distances:
                input(f"Object at {d:.0f} cm, press Enter...")
                vals, miss = sample(s, args.n)
                mean = statistics.mean(vals) if vals else float("nan")
                sd = statistics.pstdev(vals) if len(vals) > 1 else float("nan")
                rows.append({"true_cm": d, "mean_cm": f"{mean:.1f}", "err_cm": f"{mean - d:.1f}",
                             "std_cm": f"{sd:.2f}", "no_echo_pct": f"{100 * miss / args.n:.0f}"})
                print(rows[-1])
        else:
            for off in args.steps:
                input(f"Object at {args.distance:.0f} cm ahead, {off:.0f} cm sideways, press Enter...")
                vals, miss = sample(s, args.n)
                hit = len(vals) / args.n
                ang = math.degrees(math.atan2(off, args.distance))
                rows.append({"offset_cm": off, "angle_deg": f"{ang:.1f}", "detect_rate": f"{hit:.2f}"})
                print(rows[-1])
    finally:
        s.close()
    if rows:
        with open(f"bench_sensor_{args.mode}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
