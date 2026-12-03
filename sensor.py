"""HC-SR04P ultrasonic distance sensor on the Pi, via gpiozero.

Wiring (BCM numbers, see config.py): VCC to the 3.3 V pin, GND to ground, TRIG to GPIO23, ECHO to GPIO24.
Powering at 3.3 V keeps ECHO at or below 3.3 V even if the board turns out to be a plain 5 V HC-SR04.
gpiozero keeps a background sampler and averages SENSOR_QUEUE_LEN readings, so read() returns the latest
smoothed value without blocking.
"""
import time
from typing import Optional

import config as C
from contracts import DistanceReading


class UltrasonicSensor:
    def __init__(self, trig: int = C.TRIG_PIN, echo: int = C.ECHO_PIN,
                 max_cm: float = C.SENSOR_MAX_CM, queue_len: int = C.SENSOR_QUEUE_LEN):
        from gpiozero import DistanceSensor   # imported here so the logic tests run on any machine
        self.max_cm = max_cm
        self._s = DistanceSensor(echo=echo, trigger=trig, max_distance=max_cm / 100.0, queue_len=queue_len)

    def read(self) -> DistanceReading:
        cm = self._s.distance * 100.0
        # gpiozero reports max_distance when no echo comes back
        valid = C.SENSOR_MIN_CM <= cm < self.max_cm * 0.995
        return DistanceReading(cm if valid else None, time.monotonic())

    def close(self) -> None:
        self._s.close()
