import csv
import gzip
import unittest
from datetime import datetime,timedelta
from pathlib import Path
from collections import Counter
from statistics import median

HERE = Path(__file__).resolve().parents[1]/"experiments/R20/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(HERE/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def key(r):
    return tuple(r[k] for k in ["period","parent","rule","delay","bp"])


class R20(unittest.TestCase):
    def test_filters(self):
        events = list(rows("events.csv.gz"))
        cut = median(float(r["drop_share"]) for r in events if r["t"]<"2024-07")
        self.assertAlmostEqual(cut,float(next(rows("cuts.csv"))["drop_cut"]))
        for r in events:
            def check(k,v):
                self.assertEqual(r[k]=="True",v)
            v = [float(r[f"sell{i}"]) for i in range(7)]
            d = [float(r[f"drop{i}"]) for i in range(5)]
            peak = max(v[:5])
            p = v.index(peak)
            dc = max(d)/sum(d)>=cut
            b = r["burst"]=="True"
            check("drop",dc and r["avoid"]=="True")
            check("joint",b and dc)
            sync = b and dc and p==d.index(max(d))
            check("sync",sync)
            check("fade",b and 5*round(sum(v[5:]),8)<=round(sum(v[:5]),8))
            q = b and max(v[p+1:])<peak/2
            check("quiet",q)
            up = float(r["perp2"])>0
            firm = float(r["spot2"])>=0
            check("perp_up",up and r["narrow"]=="True")
            check("firm",firm and up and r["narrow"]=="True")
            check("spot_ok",firm and b)
            repair = b and up and firm and float(r["repair"])>0
            check("repair_up",repair)
            check("all_ok",repair and q and sync)

    def test_controls(self):
        stats = {(r["period"],r["parent"],r["rule"]):r for r in rows("summary.csv")
                 if r["delay"]=="5" and r["bp"]=="2"}
        controls = list(rows("controls.csv"))
        self.assertEqual(len(controls),66)
        for r in controls:
            a = stats[r["period"],r["parent"],r["rule"]]
            self.assertEqual(int(r["candidates"]),int(a["candidates"]))
            if not int(r["candidates"]):
                self.assertEqual(int(a["n"]),0)
                continue
            for k in ("n","win","pnl"):
                self.assertEqual(float(r[k]),int(a[k]))
            self.assertLessEqual(float(r["locked"]),int(r["candidates"]))
        for r in rows("attribution.csv"):
            if r["part"]=="removed":
                self.assertLessEqual(int(r["n"]),int(stats[r["period"],"Y","burst"]["n"]))

    def test_accounts(self):
        events = {r["t"]:r for r in rows("events.csv.gz")}
        totals = {}
        prev = None
        for r in rows("ledger.csv.gz"):
            k = key(r)
            if k!=prev:
                self.assertNotIn(k,totals)
                totals[k] = c = Counter()
                prev,day,free = k,None,datetime.min
            a = events[r["t"]]
            self.assertEqual(a["valid"],"True")
            self.assertEqual(a[k[1]],"True")
            self.assertEqual(a[k[2]],"True")
            t = datetime.fromisoformat(r["t"])
            d = int(r["delay"])
            if t.date()!=day:
                day,n,loss = t.date(),0,0
            move = float(a[f"p{d+10}"])*(1-int(r["bp"])/10000)-float(a[f"p{d}"])
            y = (move>0)-(move<0)
            self.assertEqual(y,int(r["result"]))
            trade = n<8 and loss<3 and t+timedelta(minutes=2)>=free
            self.assertEqual(trade,r["action"]=="trade")
            if trade:
                n += 1
                loss = loss+1 if y<0 else 0
                free = t+timedelta(minutes=d+10)
                c["n"] += 1
                c["win"] += y>0
                c["pnl"] += {1:8,-1:-10,0:0}[y]
            self.assertEqual(10000+c["pnl"],int(r["equity"]))
        summary = list(rows("summary.csv"))
        self.assertEqual(len(summary),432)
        for r in summary:
            c = totals.pop(key(r),Counter())
            for k in ["n","win","pnl"]:
                self.assertEqual(c[k],int(r[k]))
        self.assertFalse(totals)
