"""CI checks on the archived tables, independent of raw market data."""
import csv
import gzip
import unittest
from pathlib import Path
from datetime import date, timedelta
from collections import Counter, defaultdict

BASE=Path(__file__).resolve().parents[1]/"experiments"/"R03"

def table(name,run="run02"):
    with (BASE/run/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

class TestR03Replication(unittest.TestCase):
    def test_calendar(self):
        original={r["day"] for r in table("manifest.csv","run01")}
        dates=[r["day"] for r in table("manifest.csv")]
        expected={(date(2026,1,1)+timedelta(days=i)).isoformat() for i in range(334)}
        self.assertEqual(len(dates),286)
        self.assertEqual(set(dates),expected-original)
        self.assertTrue(set(dates).isdisjoint(original))

    def test_common_support_and_summary(self):
        last={}
        outcomes=defaultdict(Counter)
        with gzip.open(BASE/"run02/events.csv.gz","rt",encoding="utf8") as f:
            for row in csv.DictReader(f):
                day=row["day"]
                t=int(row["minute"])
                self.assertGreaterEqual(t-last.get(day,-13),13)
                last[day]=t
                v=float(row["V"])
                self.assertGreaterEqual(abs(v),0.3899018210172387)
                self.assertNotEqual(float(row["C"]),0)
                self.assertTrue(t+14<1440 and int(row["active"])>=20 and int(row["n"])>=30)
                y=(1 if v>0 else -1)*int(float(row["r1"]))
                arm=v*float(row["C"])<0
                outcomes[(row["cell"],arm)][y]+=1
        self.assertEqual(len(last),286)
        summary=next(r for r in table("summary.csv") if r["delay"]=="1")
        wins=losses=ties=0
        expected=0.
        for (cell,arm),counts in list(outcomes.items()):
            if not arm: continue
            ref=outcomes[(cell,False)]
            nt=counts[1]+counts[-1]
            nr=ref[1]+ref[-1]
            if nt and nr:
                wins+=counts[1]
                losses+=counts[-1]
                ties+=counts[0]
                expected+=nt*ref[1]/nr
        self.assertEqual([wins,losses,ties],[int(summary[k]) for k in ("win","loss","tie")])
        self.assertAlmostEqual((wins-expected)/(wins+losses),float(summary["delta"]),places=7)
        self.assertAlmostEqual((.8*wins-losses)/(wins+losses+ties),float(summary["net"]),places=7)
