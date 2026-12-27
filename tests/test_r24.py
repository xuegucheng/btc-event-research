import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R24/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def account(r):
    return tuple(r[k] for k in ["period","group","rule","delay","bp"])


class R24(unittest.TestCase):
    def test_probabilities(self):
        fits = list(rows("fits.csv"))
        self.assertEqual(len(fits),29*8)
        for r in fits:
            self.assertLess(datetime.fromisoformat(r["last"])+timedelta(minutes=16),datetime.fromisoformat(r["month"]))
        for r in rows("events.csv.gz"):
            self.assertAlmostEqual(sum(float(r[k+"_score"]) for k in ["four","micro","flatdown","down"]),1)
            u,v = float(r["p5"]),float(r["p15"])
            cls = "win" if v*.9998>u else "micro" if v>u else "flatdown" if v*1.0002>=u else "down"
            self.assertEqual(cls,r["class4"])
            self.assertAlmostEqual(float(r["four_score"]),float(r["up_score"])*float(r["safe_score"]))

    def test_fixed(self):
        locked = list(rows("locked.csv"))
        for r in rows("fixed.csv"):
            y = {"warm":"2024","validation":"2025","test":"2026"}[r["period"]]
            b = [x for x in locked if x["t"].startswith(y)]
            reject = [x for x in b if x["keep_"+r["rule"]]=="False"]
            self.assertEqual(len(b),int(r["n"]))
            self.assertEqual(int(r["flips"]),{"2024":0,"2025":8,"2026":7}[y])
            self.assertEqual(sum(x["class4"]=="micro" for x in reject),int(r["blocked"]))
            self.assertEqual(sum(x["class4"]=="win" for x in reject),int(r["missed"]))
        s = {account(r):r for r in rows("summary.csv")}
        self.assertEqual(len(s),900)
        for r in rows("controls.csv"):
            self.assertEqual(int(r["pnl"]),int(s[r["period"],r["group"],r["rule"],"5","2"]["pnl"]))
            self.assertLessEqual(float(r["locked"]),float(r["overlap"]))
            self.assertLessEqual(float(r["overlap"]),int(r["candidates"]))

    def test_accounts(self):
        counts = Counter()
        free = {}
        for r in rows("ledger.csv.gz"):
            key = account(r)
            counts[key,"all"] += 1
            if r["action"]!="trade":
                continue
            t = datetime.fromisoformat(r["t"])
            self.assertGreaterEqual(t+timedelta(minutes=2),free.get(key,t))
            free[key] = t+timedelta(minutes=int(r["delay"])+10)
            result = float(r["exit"])-float(r["entry"])
            self.assertEqual(int(r["result"]),(result>0)-(result<0))
            counts[key,"win" if result>0 else "loss" if result<0 else "tie"] += 1
        months = Counter()
        for r in rows("monthly.csv"):
            months[account(r)] += int(r["pnl"])
        for r in rows("summary.csv"):
            key = account(r)
            self.assertEqual(counts[key,"all"],int(r["candidates"]))
            for k in ["win","loss","tie"]:
                self.assertEqual(counts[key,k],int(r[k]))
            self.assertEqual(months[key],int(r["pnl"]))
            self.assertEqual(8*int(r["win"])-10*int(r["loss"]),int(r["pnl"]))
