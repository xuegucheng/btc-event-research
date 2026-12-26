import csv
import gzip
import unittest
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R08/run02"


def table(name):
    with (ROOT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class TestFilters(unittest.TestCase):
    def test_account_and_contrasts(self):
        ledger = defaultdict(dict)
        with gzip.open(ROOT/"ledger.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                key = r["period"],r["strategy"]
                if key not in ledger:
                    free, balance, history = datetime.min, 10000, defaultdict(list)
                t = datetime.fromisoformat(r["t"])+timedelta(minutes=2)
                moves = history[t.date()]
                expected = ("overlap" if t<free else "cap" if len(moves)>=8 else
                            "stop" if moves[-3:]==[-1]*3 else "funds" if balance<10 else "trade")
                self.assertEqual(expected,r["action"])
                y = int(r["result"])
                if expected=="trade":
                    free = t+timedelta(minutes=11)
                    moves.append(y)
                    balance += {1:8,-1:-10,0:0}[y]
                self.assertEqual(balance,int(r["equity"]))
                ledger[key][t] = (y,expected=="trade")
        self.assertEqual(len(ledger),51)
        scores = {}
        for r in table("summary.csv"):
            p,s,m = r["period"],r["strategy"],r["mode"]
            scores[p,s,m] = [v for v,trade in ledger[p,s].values() if trade or m=="signals"]
            values = scores[p,s,m]
            self.assertEqual(len(values),int(r["n"]))
            self.assertEqual(values.count(1),int(r["win"]))
            if m=="account":
                self.assertEqual(8*values.count(1)-10*values.count(-1),float(r["pnl"]))
        def hit(seq):
            return seq.count(1)/(seq.count(1)+seq.count(-1))
        for r in table("contrasts.csv"):
            p,l,b,m = r["period"],r["left"],r["right"],r["mode"]
            self.assertAlmostEqual(hit(scores[p,l,m])-hit(scores[p,b,m]),float(r["delta"]))
            if m=="signals":
                self.assertTrue(ledger[p,l].keys()<=ledger[p,b].keys())
                rejected = [v for t,(v,_) in ledger[p,b].items() if t not in ledger[p,l]]
                self.assertAlmostEqual(hit(rejected),float(r["reject_rate"]))
