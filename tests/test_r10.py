import csv
import gzip
import unittest
from collections import Counter,defaultdict
from datetime import datetime,timedelta
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]/"experiments/R10/run01"


def rows(name):
    with (gzip.open(HERE/name,"rt") if name.endswith(".gz") else (HERE/name).open()) as f:
        yield from csv.DictReader(f)


class TestPressure(unittest.TestCase):
    def test_pressure_groups(self):
        cuts=list(rows("cuts.csv"))
        cut=float(cuts[-1]["edge"])
        counts=defaultdict(Counter)
        for r in rows("signals.csv.gz"):
            if r["active"]!="True":
                self.assertEqual(r["D"],"False")
                continue
            self.assertEqual(float(r["score"])>=cut,r["D"]=="True")
            if r["weekend"]=="False" and r["ended"]:
                for name in ("all","selected" if r["D"]=="True" else "other"):
                    counts[r["period"],name][int(float(r["ended"]))]+=1
        for r in rows("forecast.csv"):
            c=counts[r["period"],r["group"]]
            self.assertEqual(sum(c.values()),int(r["n"]))
            self.assertAlmostEqual(c[1]/sum(c.values()),float(r["actual"]))

    def test_accounts(self):
        outcomes={r["t"]:float(r["y"]) for r in rows("signals.csv.gz")}
        count=defaultdict(Counter)
        for r in rows("ledger.csv.gz"):
            key=r["period"],r["rule"],r["delay"]
            if key not in count:
                ready,capital,daily=datetime.min,10000,defaultdict(list)
                count[key]=Counter()
            t=datetime.fromisoformat(r["t"])
            self.assertLess(t.weekday(),5)
            seq=daily[t.date()]
            action="overlap" if t+timedelta(minutes=2)<ready else "cap" if len(seq)>=8 else "stop" if seq[-3:]==[-1]*3 else "trade"
            self.assertEqual(action,r["action"])
            if action=="trade":
                ready=t+timedelta(minutes=10+int(r["delay"]))
                y=int(r["result"])
                if r["delay"]=="3":
                    self.assertEqual(y,outcomes[r["t"]])
                seq.append(y)
                count[key][y]+=1
                capital+={1:8,0:0,-1:-10}[y]
            self.assertEqual(capital,int(r["equity"]))
        self.assertEqual(len(count),42)
        for r in rows("summary.csv"):
            c=count[r["period"],r["rule"],r["delay"]]
            self.assertEqual(int(r["n"]),sum(c.values()))
            self.assertEqual(int(r["pnl"]),8*c[1]-10*c[-1])
            self.assertAlmostEqual(float(r["rate"]),c[1]/(c[1]+c[-1]))
