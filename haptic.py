"""Vibration module driver. Module wiring: VCC to the 5 V pin (needs >= 3.7 V to start), GND to ground,
IN to GPIO18. High on IN turns the motor on, PWM on IN is also possible."""
import config as C
from contracts import Zone


class Haptic:
    def __init__(self, pin: int = C.VIB_PIN):
        from gpiozero import PWMOutputDevice   # imported here so the logic tests run on any machine
        self._dev = PWMOutputDevice(pin)
        self._zone = None

    def set_zone(self, zone: Zone) -> None:
        if zone == self._zone:
            return
        self._zone = zone
        if zone == Zone.SILENT:
            self._dev.off()
        elif zone == Zone.STOP:
            self._dev.on()
        else:
            on_t, off_t = C.HAPTIC_PATTERNS[zone]
            self._dev.blink(on_time=on_t, off_time=off_t, background=True)

    def close(self) -> None:
        self._dev.off()
        self._dev.close()
