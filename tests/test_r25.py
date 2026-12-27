import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R25/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def account(r):
    return tuple(r[k] for k in ["period","group","rule","delay","bp"])


class R25(unittest.TestCase):
    def test_history(self):
        for r in rows("fits.csv"):
            self.assertLess(datetime.fromisoformat(r["last"])+timedelta(minutes=16),datetime.fromisoformat(r["month"]))
        events = list(rows("events.csv.gz"))
        for r in events:
            self.assertAlmostEqual(float(r["gap"]),float(r["cover"])-float(r["pr2"]))
            self.assertEqual(r["down2"]=="True",float(r["p15"])*1.0002<float(r["p5"]))
        for r in rows("cuts.csv"):
            if r["score"] not in ["risk","gap"] or r["month"]<"2025":
                continue
            start = datetime.fromisoformat(r["month"])
            hist = sorted(float(e[r["score"]]) for e in events if e["original"]=="True"
                          and e["stress"]=="1" and datetime.fromisoformat(e["t"])+timedelta(minutes=16)<start)
            self.assertEqual(len(hist),int(r["winners"]))
            pos = (len(hist)-1)*(1-int(r["target"])/100)
            j = int(pos)
            self.assertAlmostEqual(float(r["cutoff"]),hist[j]+(hist[j+1]-hist[j])*(pos-j))

    def test_fixed(self):
        locked = list(rows("locked.csv"))
        for r in rows("fixed.csv"):
            y = "2025" if r["period"]=="validation" else "2026"
            b = [x for x in locked if x["t"].startswith(y)]
            reject = [x for x in b if x[r["rule"]]=="False"]
            self.assertEqual(len(b),int(r["n"]))
            self.assertEqual(sum(x["class4"]=="down" for x in reject),int(r["blocked"]))
            self.assertEqual(sum(x["class4"]=="win" for x in reject),int(r["missed"]))
        s = {account(r):r for r in rows("summary.csv")}
        self.assertEqual(len(s),464)
        for p,w,n in [("validation",29,47),("test",15,24)]:
            row = s[p,"original","strict","5","2"]
            self.assertEqual((int(row["win"]),int(row["n"])),(w,n))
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
