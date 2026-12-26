import csv
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "experiments/R04/run01"


def table(name):
    with (ROOT / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class TestSpotConfirmation(unittest.TestCase):
    def test_groups_and_weighting(self):
        params = {k: float(v) for k, v in table("thresholds.csv")[0].items()}
        rows = table("events.csv")
        for summary in table("summary.csv"):
            counts = Counter()
            previous = None
            for r in rows:
                if not r["t"].startswith(summary["year"]):
                    continue
                t = datetime.fromisoformat(r["t"])
                if previous:
                    self.assertGreaterEqual((t-previous).total_seconds(), 900)
                previous = t
                rise = float(r["rise"])
                self.assertGreaterEqual(rise, params["rise95"])
                self.assertGreater(float(r["perp"]), 0)
                arm = float(r["spot"]) <= 0
                self.assertEqual(str(arm), r["div"])
                cell = 2*sum(rise > params[k] for k in ("low", "high"))
                cell += int(float(r["vol"]) > params["vol50"])
                self.assertEqual(cell, int(r["cell"]))
                counts[cell, arm, float(r["y1"])] += 1
            expected = wins = total = 0
            for c in range(6):
                n = counts[c, True, 1] + counts[c, True, -1]
                wins += counts[c, True, 1]
                total += n
                ref = counts[c, False, 1]
                expected += n*ref/(ref + counts[c, False, -1])
            self.assertEqual(total, int(summary["total"]) - int(summary["tie"]))
            self.assertEqual(wins, int(summary["win"]))
            self.assertAlmostEqual((wins-expected)/total, float(summary["gap"]))
