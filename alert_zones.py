"""Alert-zone logic. Distance alone sets urgency; the camera never delays a warning.

Zones (placeholder thresholds in config.py):
    distance <= 75 cm   STOP   solid vibration
    distance <= 150 cm  FAST   fast pulse
    distance <= 300 cm  SLOW   slow pulse
    otherwise           SILENT

Two stabilizers keep the wristband from flickering:
  * hysteresis: stepping DOWN a zone needs HYSTERESIS_CM of extra distance; stepping UP is immediate.
  * echo hold: if the sensor loses its echo, keep the current zone for NO_ECHO_HOLD_S before dropping.
"""
from typing import Optional

import config as C
from contracts import Zone


def _edges(scale: float):
    return (C.ZONE_EDGES_CM[Zone.STOP] * scale,
            C.ZONE_EDGES_CM[Zone.FAST] * scale,
            C.ZONE_EDGES_CM[Zone.SLOW] * scale)


def raw_zone(distance_cm: Optional[float], scale: float = 1.0) -> Zone:
    """Stateless mapping from distance to zone."""
    if distance_cm is None:
        return Zone.SILENT
    stop, fast, slow = _edges(scale)
    if distance_cm <= stop:
        return Zone.STOP
    if distance_cm <= fast:
        return Zone.FAST
    if distance_cm <= slow:
        return Zone.SLOW
    return Zone.SILENT


class ZoneTracker:
    def __init__(self):
        self.zone = Zone.SILENT
        self._last_valid_t: Optional[float] = None

    def update(self, distance_cm: Optional[float], cls: Optional[str], now: float) -> Zone:
        scale = C.CLASS_SCALE.get(cls, 1.0) if cls else 1.0

        if distance_cm is None:
            # lost echo: hold the zone briefly, then fall silent
            if self._last_valid_t is not None and now - self._last_valid_t <= C.NO_ECHO_HOLD_S:
                return self.zone
            self.zone = Zone.SILENT
            return self.zone

        self._last_valid_t = now
        candidate = raw_zone(distance_cm, scale)
        if candidate >= self.zone:
            self.zone = candidate                      # more urgent or same: act immediately
        else:
            relaxed = raw_zone(distance_cm - C.HYSTERESIS_CM * scale, scale)
            if relaxed < self.zone:                    # clearly out of the current zone
                self.zone = relaxed
        return self.zone
