import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parents[1] / "experiments/R11/run01"


def read(name):
    path = HERE / name
    with (gzip.open if name.endswith(".gz") else open)(path, "rt", encoding="utf8") as f:
        yield from csv.DictReader(f)


class Replay(unittest.TestCase):
    def test_replay(self):
        limits = {r["cell"]: float(r["median_impact"]) for r in read("limits.csv")}
        signals = {}
        counts = Counter()
        rules = "all_up active A B C support r10 D DA DB DC".split()
        for r in read("signals.csv.gz"):
            t = r["t"]
            self.assertLess(datetime.fromisoformat(t).weekday(), 5)
            self.assertNotIn(t, signals)
            signals[t] = r
            flags = {k for k in rules if r[k]=="True"}
            counts.update((r["period"],k) for k in flags)
            self.assertEqual("D" in flags, "r10" in flags and bool(flags.intersection("ABC")))
            for k in "ABC":
                self.assertEqual("D"+k in flags, "r10" in flags and k in flags)
            if "active" in flags:
                self.assertEqual("A" in flags, float(r["impact5"])<=limits[r["cell"]])
                self.assertEqual("B" in flags, float(r["early"])>0 and float(r["impact_before"])>0
                                 and float(r["impact_after"])<=float(r["impact_before"])/2)
                self.assertEqual("C" in flags, 5*float(r["volume2"])>2*float(r["volume5"])
                                 and float(r["low2"])>=float(r["low5"]))
                self.assertEqual("r10" in flags, float(r["score"])>=.5924552813892748)
        totals = {}
        last = None
        for r in read("ledger.csv.gz"):
            key = r["period"],r["rule"],r["delay"]
            t = datetime.fromisoformat(r["t"])
            if key != last:
                self.assertNotIn(key, totals)
                totals[key] = c = Counter()
                last,day,free = key,None,datetime.min
            if t.date()!=day:
                day,n,loss = t.date(),0,0
            s = signals[r["t"]]
            self.assertEqual(s[key[1]],"True")
            delay = int(key[2])
            move = float(s["p"+str(delay+10)])-float(s["p"+str(delay)])
            y = (move>0)-(move<0)
            self.assertEqual(y,int(r["result"]))
            trade = t+timedelta(minutes=2)>=free and n<8 and loss<3
            self.assertEqual(trade,r["action"]=="trade")
            c["candidates"] += 1
            if trade:
                free = t+timedelta(minutes=delay+10)
                n += 1
                loss = loss+1 if y<0 else 0
                c["n"] += 1
                c["win"] += y>0
                c["pnl"] += {1:8,-1:-10,0:0}[y]
            self.assertEqual(10000+c["pnl"],int(r["equity"]))
        for r in read("summary.csv"):
            key = r["period"],r["rule"],r["delay"]
            c = totals.pop(key)
            self.assertEqual(counts[key[:2]],c["candidates"])
            for k in ("n","win","pnl","candidates"):
                self.assertEqual(c[k],int(r[k]))
        self.assertFalse(totals)
