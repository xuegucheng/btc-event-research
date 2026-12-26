import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from bisect import bisect_left, bisect_right

HERE = Path(__file__).resolve().parents[1]/"experiments/R13/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(HERE/name,"rt",encoding="utf8") as f:
        yield from csv.DictReader(f)


class Forecast(unittest.TestCase):
    def test_training_and_clock(self):
        hist = list(rows("history.csv.gz"))
        times = [datetime.fromisoformat(r["t"])+timedelta(minutes=16) for r in hist]
        diff = [0]
        for r in hist:
            diff.append(diff[-1]+float(r["slow"])-float(r["direct"]))
        cuts = {}
        for r in rows("fits.csv"):
            month = datetime.fromisoformat(r["month"])
            end = bisect_left(times,month)
            self.assertEqual(datetime.fromisoformat(r["last"])+timedelta(minutes=16),times[end-1])
            self.assertLess(times[end-1],month)
            if r["model"]!="hold":
                self.assertEqual(int(r["n"]),end)
            cuts[month.strftime("%Y-%m"),r["model"]] = float(r["q80"])
        self.assertEqual(len(cuts),29*7)
        for r in rows("predictions.csv.gz"):
            d = datetime.fromisoformat(r["t"])+timedelta(minutes=2)
            self.assertLess(d.weekday(),5)
            i,j = bisect_left(times,d-timedelta(days=60)),bisect_right(times,d)
            self.assertEqual(int(r["delay"]),6 if diff[j]>diff[i] else 3)
            self.assertEqual(int(r["history_n"]),j-i)
            for k in ("direct","buyers","joint","product","pressure"):
                self.assertEqual(int(r["bin_"+k])==5,float(r["prob_"+k])>=cuts[r["t"][:7],k])
            self.assertEqual(float(r["joint"]),int(min(float(r["p6"]),float(r["p13"]))>float(r["p3"])))

    def test_ledger(self):
        signals = {r["t"]:r for r in rows("predictions.csv.gz")}
        totals = {}
        last = None
        for r in rows("ledger.csv.gz"):
            key = r["period"],r["rule"]
            if key!=last:
                self.assertNotIn(key,totals)
                totals[key] = c = Counter()
                last,day,free = key,None,datetime.min
            t = datetime.fromisoformat(r["t"])
            if t.date()!=day:
                day,n,loss = t.date(),0,0
            s = signals[r["t"]]
            d = int(r["offset"])
            self.assertEqual(d,int(s["delay"]) if key[1] in ("DA","DC") else
                             6 if key[1].startswith("slow") else 3)
            move = float(s[f"p{d+10}"])-float(s[f"p{d}"])
            y = (move>0)-(move<0)
            self.assertEqual(y,int(r["result"]))
            trade = t+timedelta(minutes=2)>=free and n<8 and loss<3
            self.assertEqual(trade,r["action"]=="trade")
            c["candidates"] += 1
            if trade:
                free = t+timedelta(minutes=d+10)
                n += 1
                loss = loss+1 if y<0 else 0
                c["n"] += 1
                c["win"] += y>0
                c["pnl"] += {1:8,-1:-10,0:0}[y]
            self.assertEqual(int(r["equity"]),10000+c["pnl"])
        self.assertEqual(len(totals),42)
        for r in rows("summary.csv"):
            c = totals.pop((r["period"],r["rule"]))
            for k in ("candidates","n","win","pnl"):
                self.assertEqual(c[k],int(r[k]))
        self.assertFalse(totals)
