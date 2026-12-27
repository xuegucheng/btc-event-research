import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R26/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def account(r):
    return tuple(r[k] for k in ["period","group","rule","delay","bp"])


class R26(unittest.TestCase):
    def test_events(self):
        fixed = list(rows("fixed165.csv"))
        self.assertEqual((len(fixed),sum(int(r["stress"]) for r in fixed)),(165,87))
        for r in rows("events.csv.gz"):
            extra = r["risk_90"]=="True" and r["strict"]=="False"
            self.assertEqual(extra,r["extra"]=="True")
            self.assertLess(float(r["perp_now"]),0)
            self.assertEqual(sum(r["gap"+str(j)]=="True" for j in range(4)),int(extra))
            self.assertEqual(r["gap0"]=="True",extra and float(r["spot_now"])<=float(r["perp_now"]))
            self.assertEqual(r["buy"]=="True",extra and float(r["spot_now"])>0)
            self.assertEqual(r["ease"]=="True",r["buy"]=="True" and float(r["perp_now"])>float(r["perp_pre"]))

    def test_merge(self):
        s = {account(r):r for r in rows("summary.csv")}
        self.assertEqual(len(s),544)
        for p,w,n in [("validation",29,47),("test",15,24)]:
            row = s[p,"core","strict","5","2"]
            self.assertEqual((int(row["win"]),int(row["n"])),(w,n))
        for key,r in s.items():
            if r["group"]=="merged":
                ref = s[key[0],"core","strict",key[3],key[4]]
                self.assertEqual(int(r["n"]),int(ref["n"])+int(r["extra_n"])+int(r["gained"])-int(r["missed"]))
                self.assertEqual(int(r["delta"]),int(r["pnl"])-int(ref["pnl"]))
        for r in rows("controls.csv"):
            self.assertEqual(int(r["pnl"]),int(s[r["period"],r["group"],r["rule"],"5","2"]["pnl"]))
            self.assertLessEqual(int(r["locked"]),int(r["candidates"]))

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
