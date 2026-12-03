"""Spoken alerts. The wristband carries urgency, the audio carries the object name.

Rules for what gets spoken (Announcer.decide):
  * STOP:                    "Stop, person"   (interrupts anything currently speaking)
  * SLOW / FAST, named:      "person ahead, 1.2 meters"
  * SLOW / FAST, unnamed:    "Obstacle ahead, 1.2 meters"
  * named object, no echo:   "person ahead"
  * info-only classes:       "traffic light ahead" (rare: INFO_COOLDOWN_S)
A message repeats only after AUDIO_COOLDOWN_S. A change of object or an escalation to a more urgent
zone is announced right away, subject only to a short minimum gap (escalation bypasses even that).
"""
import os
import shutil
import subprocess
from typing import Optional

import config as C
from contracts import Paired, Zone


def message_for(paired: Paired, zone: Zone) -> Optional[str]:
    name = paired.cls if paired.paired and paired.cls else None
    d = paired.distance_cm
    if zone == Zone.STOP:
        return f"Stop, {name or 'obstacle'}"
    if zone in (Zone.SLOW, Zone.FAST) and d is not None:
        meters = round(d / 100.0, 1)
        return f"{name or 'Obstacle'} ahead, {meters} meters"
    if name:
        return f"{name} ahead"
    return None


class Announcer:
    def __init__(self, speaker):
        self.speaker = speaker
        self._last_key = None
        self._last_zone = Zone.SILENT
        self._last_t = -1e9
        self._info_t = {}

    def decide(self, paired: Paired, zone: Zone, now: float) -> Optional[str]:
        text = message_for(paired, zone)
        if text is not None:
            key = (paired.cls if paired.paired else None, zone)
            escalated = zone > self._last_zone
            if key != self._last_key:
                allowed = escalated or (now - self._last_t) >= C.AUDIO_MIN_GAP_S
            else:
                allowed = (now - self._last_t) >= C.AUDIO_COOLDOWN_S
            if allowed:
                self._last_key, self._last_t = key, now
                self.speaker.say(text, interrupt=(zone == Zone.STOP))
                self._last_zone = zone
                return text
        # info-only objects never compete with obstacle alerts and repeat rarely
        for cls in paired.info:
            if now - self._info_t.get(cls, -1e9) >= C.INFO_COOLDOWN_S and zone == Zone.SILENT:
                self._info_t[cls] = now
                msg = f"{cls} ahead"
                self.speaker.say(msg, interrupt=False)
                return msg
        if zone == Zone.SILENT:
            self._last_zone = Zone.SILENT
        return None


def clip_for(text: str):
    """Map a spoken sentence to the class name it mentions, e.g. 'person ahead, 1.2 meters' -> 'person'.
    Returns None for messages with no class name (such as 'Obstacle ahead')."""
    t = text.lower()
    for name in sorted(C.NAV_CLASSES, key=len, reverse=True):
        if name in t:
            return name
    return None


class AplaySpeaker:
    """Plays pre-recorded class-name clips (ml_pipeline/alerts/person.wav ...) with aplay. No admin install needed.
    Says only the object name; distance and urgency are carried by the wristband."""
    def __init__(self, clip_dir: str):
        self.dir = clip_dir
        self.exe = shutil.which("aplay")
        self._proc = None
        if self.exe is None:
            print("[audio] aplay not found, speech disabled")

    def say(self, text: str, interrupt: bool = False) -> None:
        name = clip_for(text)
        if self.exe is None or name is None:
            return
        clip = os.path.join(self.dir, name.replace(" ", "_") + ".wav")
        if not os.path.isfile(clip):
            return
        if self._proc is not None and self._proc.poll() is None:
            if not interrupt:
                return
            self._proc.terminate()
        self._proc = subprocess.Popen([self.exe, "-q", clip])


class EspeakSpeaker:
    """Speaks through espeak-ng (sudo apt install espeak-ng). Works with the 3.5 mm jack or paired Bluetooth."""
    def __init__(self, rate_wpm: int = 170):
        self.exe = shutil.which("espeak-ng") or shutil.which("espeak")
        self.rate = str(rate_wpm)
        self._proc = None
        if self.exe is None:
            print("[audio] espeak-ng not found, speech disabled (install: sudo apt install espeak-ng)")

    def say(self, text: str, interrupt: bool = False) -> None:
        if self.exe is None:
            return
        if self._proc is not None and self._proc.poll() is None:
            if not interrupt:
                return
            self._proc.terminate()
        self._proc = subprocess.Popen([self.exe, "-s", self.rate, text])
