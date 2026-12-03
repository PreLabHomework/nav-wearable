"""Simulated hardware so the whole firmware runs on a laptop (python main.py --sim).

One scripted walk, compressed into --seconds:
  0.00-0.15  clear, no echo
  0.15-0.55  a person in the center approaches from 350 cm to 60 cm
  0.55-0.70  person leaves, echo drops out
  0.70-0.85  chair to the left, wall echo at 250 cm ahead (unpaired obstacle)
  0.85-1.00  traffic light visible, no echo
"""
import time

from contracts import Detection, DistanceReading, Zone


class Scenario:
    def __init__(self, duration_s: float):
        self.t0 = time.monotonic()
        self.dur = max(0.5, duration_s)

    def phase(self) -> float:
        return min(1.0, (time.monotonic() - self.t0) / self.dur)

    def truth(self):
        """(distance_cm or None, [(cls, conf, box)])"""
        p = self.phase()
        if p < 0.15:
            return None, []
        if p < 0.55:
            f = (p - 0.15) / 0.40
            return 350.0 - f * 290.0, [("person", 0.82, (0.38, 0.15, 0.62, 0.95))]
        if p < 0.70:
            return None, []
        if p < 0.85:
            return 250.0, [("chair", 0.71, (0.05, 0.50, 0.25, 0.95))]
        return None, [("traffic light", 0.66, (0.70, 0.05, 0.78, 0.25))]


class SimSensor:
    def __init__(self, scenario: Scenario):
        self.s = scenario

    def read(self):
        return DistanceReading(self.s.truth()[0], time.monotonic())

    def close(self):
        pass


class SimDetector:
    def __init__(self, scenario: Scenario):
        self.s = scenario
        self._n = 0

    def latest(self):
        now = time.monotonic()
        self._n += 1
        dets = [Detection(c, p, box, now) for c, p, box in self.s.truth()[1]]
        return dets, self._n, 40.0

    def close(self):
        pass


class PrintHaptic:
    def __init__(self):
        self.zone = None

    def set_zone(self, zone: Zone):
        if zone != self.zone:
            print(f"  [haptic] -> {zone.name}")
            self.zone = zone

    def close(self):
        pass


class PrintSpeaker:
    def say(self, text: str, interrupt: bool = False):
        print(f"  [audio{' !' if interrupt else ''}] {text}")
