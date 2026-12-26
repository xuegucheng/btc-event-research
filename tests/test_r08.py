import csv
import gzip
import unittest
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R08/run01"


class TestStrategies(unittest.TestCase):
    def test_ledger(self):
        ledgers = defaultdict(list)
        with gzip.open(ROOT/"ledger.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                ledgers[r["period"],r["strategy"],r["offset"]].append(r)
        with (ROOT/"summary.csv").open() as f:
            summary = list(csv.DictReader(f))
        self.assertEqual(len(summary),24)
        for s in summary:
            rows = ledgers[s["period"],s["strategy"],s["offset"]]
            self.assertEqual(len(rows),int(s["candidates"]))
            balance = peak = 10000
            dd = pct = streak = longest = win = loss = tie = 0
            settled = datetime.min
            daily = defaultdict(list)
            for r in rows:
                t = datetime.fromisoformat(r["t"])
                confirm = t+timedelta(minutes=2)
                history = daily[confirm.date()]
                action = ("overlap" if confirm<settled else "cap" if len(history)>=8
                          else "stop" if history[-3:]==[-10]*3 else "funds" if balance<10 else "trade")
                self.assertEqual(r["action"],action)
                if action=="trade":
                    settled = t+timedelta(minutes=int(s["offset"])+10)
                    move = (float(r["exit"])-float(r["entry"]))*int(r["side"])
                    value = 8 if move>0 else -10 if move<0 else 0
                    history.append(value)
                    balance += value
                    peak = max(balance,peak)
                    dd = max(dd,peak-balance)
                    pct = max(pct,(peak-balance)/peak)
                    streak = streak+1 if value<0 else 0
                    longest = max(longest,streak)
                    win += value>0
                    loss += value<0
                    tie += value==0
                self.assertEqual(int(r["equity"]),balance)
            for field,v in dict(win=win,loss=loss,tie=tie,dd=dd,streak=longest,pnl=balance-10000).items():
                self.assertEqual(int(s[field]),v)
            self.assertAlmostEqual(float(s["dd_pct"]),pct)
