import csv
import gzip
import unittest
from datetime import datetime,timedelta
from pathlib import Path
from collections import Counter
from statistics import median

HERE = Path(__file__).resolve().parents[1]/"experiments/R19/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(HERE/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def key(r):
    return tuple(r[k] for k in ["period","parent","rule","delay","bp"])


class R19(unittest.TestCase):
    def test_filters(self):
        cuts = {}
        for r in rows("fits.csv"):
            self.assertLess(datetime.fromisoformat(r["last"])+timedelta(minutes=16),
                            datetime.fromisoformat(r["month"]))
            cuts[r["month"][:7],r["model"]] = float(r["q80"])
        self.assertEqual(len(cuts),58)
        events = [r for r in rows("events.csv.gz") if r["valid"]=="True"]
        limit = median(float(r["concentration"]) for r in events if r["t"]<"2024-07")
        for r in events:
            def test(k,v):
                self.assertEqual(r[k]=="True",v)
            disc = float(r["basis0"])<=float(r["mean"])-float(r["sd"]) and float(r["perp5"])<0
            test("discount",disc)
            test("narrow",disc and float(r["basis2"])>float(r["basis0"]))
            trend = float(r["direction"])<=-1 and int(r["declines"])>=3
            burst = not trend and float(r["concentration"])>=limit
            test("avoid",not trend)
            test("burst",burst)
            test("both",burst and disc)
            test("buyers",float(r["spot_recent"])<0 and float(r["perp_recent"])<float(r["perp_pre"]))
            if r["t"]>="2024-07":
                for k in ["direct","delay"]:
                    self.assertEqual(float(r["bin_"+k])==5,float(r["prob_"+k])>=cuts[r["t"][:7],k])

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
            if k[2]=="extended":
                self.assertEqual(float(a["bin_"+k[1]]),5)
            else:
                self.assertEqual(a[k[1]],"True")
                if k[2]!="base":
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
        self.assertEqual(len(summary),648)
        for r in summary:
            c = totals.pop(key(r),Counter())
            for k in ["n","win","pnl"]:
                self.assertEqual(c[k],int(r[k]))
        self.assertFalse(totals)
