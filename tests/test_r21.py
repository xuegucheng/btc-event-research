import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R21/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def account(r):
    return tuple(r[k] for k in ["period","group","rule","delay","bp"])


class R21(unittest.TestCase):
    def test_inputs(self):
        fits = list(rows("fits.csv"))
        self.assertEqual(len(fits),29*4)
        for r in fits:
            self.assertLess(datetime.fromisoformat(r["last"])+timedelta(minutes=16),
                            datetime.fromisoformat(r["month"]))
        for r in rows("events.csv.gz"):
            self.assertEqual(float(r["z"])>=2,r["orig"]=="True")
            self.assertGreaterEqual(float(r["z"]),1.5)
            self.assertLess(datetime.fromisoformat(r["t"]).weekday(),5)
            for tag in ["old","wide"]:
                self.assertEqual(r[tag]=="True",r[tag+"_state"]=="True" and
                    all(float(r[tag+"_"+k])==1 for k in ["pressure","joint"]))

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
