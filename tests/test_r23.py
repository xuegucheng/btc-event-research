import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R23/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def account(r):
    return tuple(r[k] for k in ["period","group","rule","delay","bp"])


class R23(unittest.TestCase):
    def test_features(self):
        fits = list(rows("fits.csv"))
        self.assertEqual(len(fits),58)
        for r in fits:
            self.assertLess(datetime.fromisoformat(r["last"])+timedelta(minutes=16),
                            datetime.fromisoformat(r["month"]))
        for r in rows("events.csv.gz"):
            eligible = bool(r["r2"] and float(r["r2"])<.5 and float(r["early"])>0 and float(r["i0"])>0)
            self.assertEqual(r["eligible"]=="True",eligible)
            weak = eligible and float(r["i1"])<=float(r["i0"])/2
            self.assertEqual(r["weak"]=="True",weak)
            self.assertEqual(r["combo"]=="True",weak and float(r["space_pred"])>0 and float(r["space_bin"])==5)
            self.assertEqual(r["volume"]=="True",weak and float(r["late"])>=float(r["early"]))

    def test_paths(self):
        s = {account(r):r for r in rows("summary.csv")}
        self.assertEqual(len(s),936)
        for r in rows("paths.csv"):
            self.assertEqual(int(r["normal"])-int(r["entry_lost"])+int(r["entry_gained"]),
                             int(r["late_same_expiry"]))
            self.assertEqual(int(r["late_same_expiry"])-int(r["expiry_lost"])+int(r["expiry_gained"]),
                             int(r["late"]))
            self.assertEqual(int(r["late"])-int(r["bias_lost"]),int(s[account(r)]["win"]))
        for r in rows("bias.csv"):
            self.assertEqual(r["same_trades"],"True")
            self.assertEqual(int(r["pnl"]),int(s[r["period"],"all","combo","5","2"]["pnl"]))
        for r in rows("controls.csv"):
            self.assertEqual(int(r["pnl"]),int(s[r["period"],r["group"],r["rule"],"5","2"]["pnl"]))
            if int(r["candidates"]):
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
