"""Shared data types. This file is the interface contract between the detector
and the alert/firmware side. Change it only by agreement."""
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Tuple


class Zone(IntEnum):
    SILENT = 0
    SLOW = 1
    FAST = 2
    STOP = 3


@dataclass(frozen=True)
class Detection:
    """One detected object. Box is normalized to the frame: (x1, y1, x2, y2), each 0..1.
    t is time.monotonic() at frame capture."""
    cls: str
    conf: float
    box: Tuple[float, float, float, float]
    t: float


@dataclass(frozen=True)
class DistanceReading:
    """cm is None when the sensor got no valid echo. t is time.monotonic()."""
    cm: Optional[float]
    t: float


@dataclass(frozen=True)
class Paired:
    """Result of fusing camera and distance sensor for one control-loop tick.
    paired=True  : a camera detection sits inside the sensor cone, cls names the obstacle.
    paired=False : no named object in the cone; distance alone still drives urgency.
    aside        : navigation objects outside the cone, as (class, 'left'|'right').
    info         : info-only classes seen (traffic light, stop sign)."""
    cls: Optional[str]
    conf: float
    distance_cm: Optional[float]
    paired: bool
    aside: Tuple[Tuple[str, str], ...] = ()
    info: Tuple[str, ...] = ()
