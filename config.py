"""Every tunable number lives here. Zone thresholds, cone angle and field of view are
PLACEHOLDERS until bench data replaces them (see bench_sensor.py)."""
from contracts import Zone

# Classes (the nine from the proposal). INFO_ONLY classes are announced but never drive urgency,
# because an ultrasonic sensor pointed ahead cannot measure a traffic light or a sign.
NAV_CLASSES = ("person", "chair", "bicycle", "car", "dog", "bench", "backpack", "traffic light", "stop sign")
INFO_ONLY = frozenset({"traffic light", "stop sign"})
OBSTACLE_CLASSES = tuple(c for c in NAV_CLASSES if c not in INFO_ONLY)

# GPIO, BCM numbering (physical pin in comments)
TRIG_PIN = 23   # physical 16
ECHO_PIN = 24   # physical 18
VIB_PIN = 18    # physical 12 (hardware PWM capable)

# Ultrasonic sensor
SENSOR_MIN_CM = 2.0
SENSOR_MAX_CM = 400.0
SENSOR_QUEUE_LEN = 5          # gpiozero averages this many samples

# Alert zones: upper distance bound of each zone, in cm
ZONE_EDGES_CM = {Zone.STOP: 75.0, Zone.FAST: 150.0, Zone.SLOW: 300.0}
HYSTERESIS_CM = 10.0          # extra distance required before stepping DOWN a zone
NO_ECHO_HOLD_S = 0.5          # keep the current zone this long if the echo drops out
CLASS_SCALE = {c: 1.0 for c in NAV_CLASSES}   # Tier 3: e.g. CLASS_SCALE["person"] = 1.3 warns earlier

# Haptic patterns: (on_seconds, off_seconds). STOP is solid on, SILENT is off.
HAPTIC_PATTERNS = {Zone.SLOW: (0.15, 0.85), Zone.FAST: (0.10, 0.25)}

# Pairing geometry
CONF_MIN = 0.35
CAMERA_HFOV_DEG = 66.0        # Camera Module 3 standard, horizontal field of view
SENSOR_CONE_HALF_DEG = 10.0   # half-angle of the ultrasonic cone; measure it and update
MAX_DETECTION_AGE_S = 1.0     # ignore detections older than this
MAX_DISTANCE_AGE_S = 0.3      # ignore distance readings older than this

# Audio
AUDIO_COOLDOWN_S = 3.0        # repeat the same message no sooner than this
AUDIO_MIN_GAP_S = 1.0         # minimum gap between different messages (escalation bypasses it)
INFO_COOLDOWN_S = 8.0         # traffic light / sign announcements are rarer

# Control loop
LOOP_HZ = 20
