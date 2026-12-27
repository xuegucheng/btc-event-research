import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R22/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def account(r):
    return tuple(r[k] for k in ["period","group","rule","delay","bp"])


class R22(unittest.TestCase):
    def test_paths(self):
        events = {r["t"]:r for r in rows("events.csv.gz")}
        for r in events.values():
            if r["high"]=="True":
                self.assertGreater(float(r["share"]),.666284780477376)
                self.assertEqual(sum(r[k]=="True" for k in ["none","partial","half","full"]),1)
                self.assertEqual(sum(r[k]=="True" for k in ["fast","slow"]),1)
                half = (float(r["before"])+float(r["after"]))/2
                self.assertEqual(r["hold"]=="True",min(float(r["close1"]),float(r["close2"]))>=half)
            self.assertEqual(r["confirm"]=="True",r["hold"]==r["spot_nonfall"]=="True")
        seen = set()
        for r in rows("matches.csv"):
            a,b = events[r["target"]],events[r["control"]]
            self.assertEqual((a["Y"],b["Y"],a["high"],b["high"]),("True","True","True","False"))
            if r["mode"]=="strict":
                self.assertEqual(a["stratum"],b["stratum"])
            for k in ["target","control"]:
                key = r["mode"],r[k]
                self.assertNotIn(key,seen)
                seen.add(key)

    def test_controls(self):
        s = {account(r):r for r in rows("summary.csv")}
        self.assertEqual(len(s),594)
        for r in rows("controls.csv"):
            x = s[r["period"],r["group"],r["rule"],"5","2"]
            self.assertEqual(int(x["pnl"]),int(r["pnl"]))
            if int(r["candidates"]):
                self.assertLessEqual(float(r["locked"]),float(r["overlap"]))
                self.assertLessEqual(float(r["overlap"]),int(r["candidates"]))
                if float(r["locked"])==int(r["candidates"]):
                    self.assertEqual(float(r["p"]),1)
        for k,n,w in [("warm",15,10),("validation",16,10),("test",16,13)]:
            x = s[k,"Y","high","5","2"]
            self.assertEqual((int(x["n"]),int(x["win"])),(n,w))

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
