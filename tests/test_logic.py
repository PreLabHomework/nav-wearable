import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from alert_zones import ZoneTracker, raw_zone
from audio import Announcer, clip_for, message_for
from contracts import Detection, DistanceReading, Paired, Zone
from pairing import center_band, pair


class Rec:
    def __init__(self):
        self.said = []

    def say(self, text, interrupt=False):
        self.said.append((text, interrupt))


def det(cls, box, conf=0.8, t=0.0):
    return Detection(cls, conf, box, t)


class ZoneTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(raw_zone(None), Zone.SILENT)
        self.assertEqual(raw_zone(75), Zone.STOP)
        self.assertEqual(raw_zone(75.1), Zone.FAST)
        self.assertEqual(raw_zone(150), Zone.FAST)
        self.assertEqual(raw_zone(150.1), Zone.SLOW)
        self.assertEqual(raw_zone(300), Zone.SLOW)
        self.assertEqual(raw_zone(300.1), Zone.SILENT)

    def test_escalation_is_immediate(self):
        z = ZoneTracker()
        self.assertEqual(z.update(280, None, 0.0), Zone.SLOW)
        self.assertEqual(z.update(70, None, 0.05), Zone.STOP)

    def test_hysteresis_holds_then_releases(self):
        z = ZoneTracker()
        z.update(70, None, 0.0)                              # STOP
        self.assertEqual(z.update(80, None, 0.1), Zone.STOP)   # inside 75 + 10 margin, stays
        self.assertEqual(z.update(86, None, 0.2), Zone.FAST)   # past the margin, drops one zone

    def test_no_flicker_at_edge(self):
        z = ZoneTracker()
        seen = {z.update(d, None, i * 0.05) for i, d in enumerate([151, 149, 152, 148, 153, 147])}
        self.assertEqual(seen, {Zone.SLOW, Zone.FAST} & seen)
        zones = [z.update(d, None, 1 + i * 0.05) for i, d in enumerate([149, 152, 148, 153])]
        self.assertEqual(set(zones), {Zone.FAST})

    def test_echo_hold_and_timeout(self):
        z = ZoneTracker()
        z.update(60, None, 0.0)
        self.assertEqual(z.update(None, None, 0.3), Zone.STOP)
        self.assertEqual(z.update(None, None, 0.6), Zone.SILENT)

    def test_class_scale_warns_earlier(self):
        old = C.CLASS_SCALE["person"]
        C.CLASS_SCALE["person"] = 1.5
        try:
            self.assertEqual(ZoneTracker().update(100, "person", 0.0), Zone.STOP)   # 75 * 1.5 = 112.5
            self.assertEqual(ZoneTracker().update(100, "chair", 0.0), Zone.FAST)
        finally:
            C.CLASS_SCALE["person"] = old


class PairingTests(unittest.TestCase):
    def test_band_geometry(self):
        lo, hi = center_band()
        self.assertAlmostEqual((lo + hi) / 2, 0.5)
        self.assertAlmostEqual(hi - lo, 0.2718, places=3)     # tan10 / tan33 = 0.2715 total width

    def test_center_object_pairs(self):
        r = DistanceReading(120.0, 1.0)
        p = pair([det("person", (0.4, 0.1, 0.6, 0.9), t=1.0)], r, 1.05)
        self.assertTrue(p.paired)
        self.assertEqual((p.cls, p.distance_cm), ("person", 120.0))

    def test_largest_box_wins(self):
        r = DistanceReading(120.0, 1.0)
        small = det("chair", (0.45, 0.6, 0.55, 0.8), t=1.0)
        big = det("person", (0.30, 0.1, 0.70, 0.95), t=1.0)
        self.assertEqual(pair([small, big], r, 1.0).cls, "person")

    def test_side_object_does_not_pair(self):
        r = DistanceReading(200.0, 1.0)
        p = pair([det("chair", (0.05, 0.5, 0.25, 0.9), t=1.0), det("dog", (0.8, 0.5, 0.95, 0.9), t=1.0)], r, 1.0)
        self.assertFalse(p.paired)
        self.assertEqual(p.distance_cm, 200.0)
        self.assertEqual(set(p.aside), {("chair", "left"), ("dog", "right")})

    def test_info_only_never_pairs(self):
        r = DistanceReading(200.0, 1.0)
        p = pair([det("traffic light", (0.4, 0.1, 0.6, 0.3), t=1.0)], r, 1.0)
        self.assertFalse(p.paired)
        self.assertEqual(p.info, ("traffic light",))

    def test_low_confidence_and_stale_dropped(self):
        r = DistanceReading(100.0, 1.0)
        self.assertFalse(pair([det("person", (0.4, 0.1, 0.6, 0.9), conf=0.2, t=1.0)], r, 1.0).paired)
        self.assertFalse(pair([det("person", (0.4, 0.1, 0.6, 0.9), t=0.0)], r, 2.5).paired)

    def test_stale_distance_ignored(self):
        p = pair([], DistanceReading(100.0, 0.0), 1.0)
        self.assertIsNone(p.distance_cm)


class AudioTests(unittest.TestCase):
    def mk(self, cls="person", d=120.0, paired=True, info=()):
        return Paired(cls if paired else None, 0.8 if paired else 0.0, d, paired, (), tuple(info))

    def test_messages(self):
        self.assertEqual(message_for(self.mk(d=60), Zone.STOP), "Stop, person")
        self.assertEqual(message_for(self.mk(d=120), Zone.FAST), "person ahead, 1.2 meters")
        self.assertEqual(message_for(self.mk(paired=False, d=250), Zone.SLOW), "Obstacle ahead, 2.5 meters")
        self.assertIsNone(message_for(self.mk(paired=False, d=None), Zone.SILENT))

    def test_cooldown_repeat(self):
        sp = Rec(); a = Announcer(sp)
        p = self.mk()
        a.decide(p, Zone.FAST, 0.0)
        a.decide(p, Zone.FAST, 1.0)
        a.decide(p, Zone.FAST, 2.9)
        self.assertEqual(len(sp.said), 1)
        a.decide(p, Zone.FAST, 3.1)
        self.assertEqual(len(sp.said), 2)

    def test_escalation_bypasses_gap_and_interrupts(self):
        sp = Rec(); a = Announcer(sp)
        a.decide(self.mk(d=140), Zone.FAST, 0.0)
        a.decide(self.mk(d=60), Zone.STOP, 0.1)
        self.assertEqual(sp.said[-1], ("Stop, person", True))

    def test_new_object_respects_min_gap(self):
        sp = Rec(); a = Announcer(sp)
        a.decide(self.mk("person"), Zone.FAST, 0.0)
        a.decide(self.mk("chair"), Zone.FAST, 0.5)
        self.assertEqual(len(sp.said), 1)
        a.decide(self.mk("chair"), Zone.FAST, 1.1)
        self.assertEqual(sp.said[-1][0], "chair ahead, 1.2 meters")

    def test_info_only_when_silent_and_rare(self):
        sp = Rec(); a = Announcer(sp)
        p = self.mk(paired=False, d=None, info=["traffic light"])
        a.decide(p, Zone.SILENT, 0.0)
        a.decide(p, Zone.SILENT, 4.0)
        a.decide(p, Zone.SILENT, 8.5)
        self.assertEqual([t for t, _ in sp.said], ["traffic light ahead", "traffic light ahead"])
        sp2 = Rec(); a2 = Announcer(sp2)
        a2.decide(self.mk(paired=False, d=100, info=["stop sign"]), Zone.FAST, 0.0)
        self.assertEqual(sp2.said[0][0], "Obstacle ahead, 1.0 meters")
        self.assertEqual(len(sp2.said), 1)


class ClipTests(unittest.TestCase):
    def test_clip_for(self):
        self.assertEqual(clip_for("person ahead, 1.2 meters"), "person")
        self.assertEqual(clip_for("Stop, car"), "car")
        self.assertEqual(clip_for("traffic light ahead"), "traffic light")
        self.assertEqual(clip_for("stop sign ahead"), "stop sign")
        self.assertIsNone(clip_for("Obstacle ahead, 2.5 meters"))
        self.assertIsNone(clip_for("Stop, obstacle"))


if __name__ == "__main__":
    unittest.main()
