import csv
import gzip
import unittest
from collections import Counter,defaultdict
from datetime import datetime,timedelta
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/"experiments/R09/run01"


def read(name):
    path=ROOT/name
    with (gzip.open(path,"rt") if name.endswith(".gz") else path.open()) as f:
        yield from csv.DictReader(f)


class TestWeekend(unittest.TestCase):
    def test_accounts(self):
        outcomes=defaultdict(Counter)
        chosen=set()
        for r in read("ledger.csv.gz"):
            key=r["period"],r["rule"]
            if key not in outcomes:
                balance,free,days=10000,datetime.min,defaultdict(list)
                outcomes[key]=Counter()
            t=datetime.fromisoformat(r["t"])
            self.assertLess(t.weekday(),5)
            today=days[t.date()]
            action=("overlap" if t+timedelta(minutes=2)<free else "cap" if len(today)>=8
                    else "stop" if today[-3:]==[-1]*3 else "trade")
            self.assertEqual(action,r["action"])
            if r["rule"]=="similar":
                chosen.add(t)
            if action=="trade":
                y=int(float(r["y"]))
                free=t+timedelta(minutes=13)
                outcomes[key][y]+=1
                today.append(y)
                balance+={1:8,0:0,-1:-10}[y]
            self.assertEqual(balance,int(r["equity"]))
        self.assertEqual(len(outcomes),33)
        cutoff=next(float(r["cut"]) for r in read("model.csv") if r[""]=="score")
        expected=set()
        for r in read("scores.csv.gz"):
            t=datetime.fromisoformat(r["t"])
            if t.weekday()<5 and r["score"] and float(r["score"])>=cutoff:
                expected.add(t)
        self.assertEqual(chosen,expected)
        for r in read("summary.csv"):
            c=outcomes[r["period"],r["rule"]]
            self.assertEqual(sum(c.values()),int(r["n"]))
            self.assertEqual(c[1]*8-c[-1]*10,int(r["pnl"]))
            self.assertAlmostEqual(c[1]/(c[1]+c[-1]),float(r["rate"]))

    def test_matching(self):
        cells=defaultdict(lambda:defaultdict(Counter))
        for r in read("scores.csv.gz"):
            if r["spaced"]!="True" or not r["score"] or not float(r["y"]):
                continue
            t=datetime.fromisoformat(r["t"])
            for mode in ["hour","score"]:
                for area in (["day","asia"] if t.hour<8 else ["day"]):
                    cell=t.hour,r["C1"],r["bin"] if mode=="score" else None
                    cells[r["period"],area,mode][cell][t.weekday()>=5,float(r["y"])]+=1
        for row in read("matched.csv"):
            n=win=ref=0
            for c in cells[row["period"],row["area"],row["adjust"]].values():
                a=c[True,1]+c[True,-1]
                b=c[False,1]+c[False,-1]
                if a*b:
                    n+=a
                    win+=c[True,1]
                    ref+=a*c[False,1]/b
            self.assertEqual(n,int(row["kept"]))
            self.assertAlmostEqual((win-ref)/n,float(row["gap"]))
