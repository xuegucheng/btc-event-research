import csv
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R06/run01"


def rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class TestR06(unittest.TestCase):
    def test_frozen_events(self):
        old = rows(ROOT.parents[1]/"R05/run01/events.csv")
        new = rows(ROOT/"events.csv")
        keys = ("period", "utc", "w1", "w5")
        self.assertEqual([tuple(r[k] for k in keys) for r in old if r["period"]!="history"],
                         [tuple(r[k] for k in keys) for r in new if r["period"] not in ("history23","new24")])

    def test_selection_and_results(self):
        events = rows(ROOT/"events.csv")
        for s in rows(ROOT/"summary.csv"):
            group = [r for r in events if r["period"] == s["period"]]
            self.assertEqual(len(group), int(s["original"]))
            times = [datetime.fromisoformat(r["utc"]) for r in group]
            self.assertTrue(all((b-a).total_seconds()>=900 for a,b in zip(times,times[1:])))
            self.assertTrue(all(float(r["move"]) <= -.0023471560562991376 for r in group))
            base = [r for r in group if r["trend"]]
            up = [r for r in base if float(r["trend"])>0]
            for prefix, data in (("base_", base), ("", up)):
                w = sum(float(r["w1"])>0 for r in data)
                l = sum(float(r["w1"])<0 for r in data)
                self.assertEqual(len(data), int(s[prefix+"n"]))
                self.assertEqual(w, int(s[prefix+"win"]))
                self.assertAlmostEqual(w/(w+l), float(s[prefix+"rate"]))
                self.assertAlmostEqual((.8*w-l)/len(data), float(s[prefix+"net"]))
            self.assertAlmostEqual(float(s["rate"])-float(s["base_rate"]), float(s["delta"]))
