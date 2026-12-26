import csv
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R07/run01"


def table(name):
    with (ROOT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class TestDepth(unittest.TestCase):
    def test_matching(self):
        events = table("events.csv")
        for s in table("summary.csv"):
            c = Counter()
            for r in events:
                if r["period"] != s["period"]:
                    continue
                for key in ("lagA","lagB","lagC"):
                    self.assertTrue(0 < int(r[key]) <= 60)
                self.assertGreater(float(r["A"]),float(r["B"]))
                self.assertGreater(float(r["sell"]),0)
                group = float(r["C"]) >= float(r["A"])
                self.assertEqual(str(group),r["restored"])
                cell = 2*(float(r["sell"])>float(s["sell_cut"])) + (-float(r["move"])>float(s["drop_cut"]))
                self.assertEqual(cell,int(r["cell"]))
                c[cell,group,float(r["w3"])] += 1
            win = total = expected = 0
            for k in range(4):
                w = c[k,True,1]
                n = w+c[k,True,-1]
                ref = c[k,False,1]
                expected += n*ref/(ref+c[k,False,-1])
                total += n
                win += w
            self.assertEqual(win,int(s["win"]))
            self.assertEqual(total,int(s["total"])-int(s["tie"]))
            self.assertAlmostEqual((win-expected)/total,float(s["gap"]))
