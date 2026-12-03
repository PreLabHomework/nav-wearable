"""Pairing rule: decide which detected object the ultrasonic reading belongs to.

Geometry: the sensor looks straight ahead with a cone of +/- SENSOR_CONE_HALF_DEG. The camera frame
spans CAMERA_HFOV_DEG. A ray at angle theta lands at normalized x = 0.5 + tan(theta) / (2 * tan(HFOV/2)),
so the cone maps to a central vertical band of the image.

Rule:
  1. Keep detections that are fresh, confident (>= CONF_MIN), and an obstacle class.
  2. Detections whose box overlaps the central band are "in the cone". Pick the one with the largest
     box area (a closer object appears larger); ties go to higher confidence.
  3. That detection's class is paired with the distance reading. Its box and confidence are reported.
  4. If nothing is in the cone, the result is unpaired: distance still drives urgency, audio says "obstacle".
  5. Obstacle classes outside the band are reported as 'left'/'right' (not used for urgency).
  6. Info-only classes (traffic light, stop sign) are reported separately and never drive urgency.
A stale distance reading (older than MAX_DISTANCE_AGE_S) is treated as no reading.
"""
import math
from typing import Iterable, Optional, Tuple

import config as C
from contracts import Detection, DistanceReading, Paired


def center_band(hfov_deg: float = None, cone_half_deg: float = None) -> Tuple[float, float]:
    hfov = C.CAMERA_HFOV_DEG if hfov_deg is None else hfov_deg
    cone = C.SENSOR_CONE_HALF_DEG if cone_half_deg is None else cone_half_deg
    half = math.tan(math.radians(cone)) / (2.0 * math.tan(math.radians(hfov / 2.0)))
    return (0.5 - half, 0.5 + half)


def _area(d: Detection) -> float:
    x1, y1, x2, y2 = d.box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def pair(detections: Iterable[Detection], reading: Optional[DistanceReading], now: float,
         band: Optional[Tuple[float, float]] = None) -> Paired:
    band = band or center_band()

    dist = None
    if reading is not None and reading.cm is not None and (now - reading.t) <= C.MAX_DISTANCE_AGE_S:
        dist = reading.cm

    fresh = [d for d in detections if d.conf >= C.CONF_MIN and (now - d.t) <= C.MAX_DETECTION_AGE_S]
    info = tuple(sorted({d.cls for d in fresh if d.cls in C.INFO_ONLY}))
    obstacles = [d for d in fresh if d.cls in C.OBSTACLE_CLASSES]

    in_band, aside = [], []
    for d in obstacles:
        x1, _, x2, _ = d.box
        overlap = min(x2, band[1]) - max(x1, band[0])
        (in_band if overlap > 0 else aside).append(d)

    aside_t = tuple((d.cls, "left" if (d.box[0] + d.box[2]) / 2 < 0.5 else "right") for d in aside)

    if in_band:
        best = max(in_band, key=lambda d: (_area(d), d.conf))
        return Paired(best.cls, best.conf, dist, True, aside_t, info)
    return Paired(None, 0.0, dist, False, aside_t, info)
