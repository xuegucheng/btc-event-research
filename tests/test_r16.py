import csv
import gzip
import unittest
from bisect import bisect_left
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path

EX = Path(__file__).resolve().parents[1]/"experiments"
HERE = EX/"R16/run01"


def rows(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8") as f:
        yield from csv.DictReader(f)


def key(r):
    return tuple(r[k] for k in ("period","rule","recent","prior","delay"))


class R16(unittest.TestCase):
    def test_windows_and_trades(self):
        history = list(rows(EX/"R12/run01/pool.csv.gz"))
        settled = [datetime.fromisoformat(r["t"])+timedelta(minutes=13) for r in history]
        y = [min(float(r["p6"]),float(r["p13"]))>float(r["p3"]) for r in history]
        scores = {r["t"]:r for r in rows(EX/"R13/run01/predictions.csv.gz")}
        signals = {}
        expected = set()
        for r in rows(HERE/"signals.csv.gz"):
            t = r["t"]
            signals[t] = r
            f = scores[t]
            x,c = f["bin_direct"]=="5",f["bin_joint"]=="5"
            flags = dict(X=x,Y=c,I=x and c,U=x or c)
            for k,b in flags.items():
                self.assertEqual(r[k]=="True",b)
            if f["bin_pressure"]!="5" or not flags["U"]:
                continue
            j = bisect_left(settled,datetime.fromisoformat(t)+timedelta(minutes=2))
            for n in [75,100,125]:
                for m in [225,300,375]:
                    allow = m*sum(y[j-n:j])>=n*sum(y[j-n-m:j-n])
                    self.assertEqual(allow,r[f"w{n}_{m}"]=="True")
                    if allow:
                        for k,b in flags.items():
                            if b:
                                for d in ([3,4,5,6] if (n,m)==(100,300) else [3]):
                                    expected.add((k,str(n),str(m),str(d),t))
        totals = {}
        last = None
        for r in rows(HERE/"ledger.csv.gz"):
            k = key(r)
            if k!=last:
                self.assertNotIn(k,totals)
                totals[k] = count = Counter()
                last,free,day = k,datetime.min,None
            expected.remove((*k[1:],r["t"]))
            t = datetime.fromisoformat(r["t"])
            d = int(r["delay"])
            if t.date()!=day:
                day,n,loss = t.date(),0,0
            f = signals[r["t"]]
            move = float(f[f"p{d+10}"])-float(f[f"p{d}"])
            result = (move>0)-(move<0)
            self.assertEqual(result,int(r["result"]))
            trade = n<8 and loss<3 and t+timedelta(minutes=2)>=free
            self.assertEqual(trade,r["action"]=="trade")
            if trade:
                free = t+timedelta(minutes=d+10)
                n += 1
                loss = loss+1 if result<0 else 0
                count["n"] += 1
                count["win"] += result>0
                count["pnl"] += {1:8,-1:-10,0:0}[result]
            self.assertEqual(10000+count["pnl"],int(r["equity"]))
        self.assertFalse(expected)
        self.assertEqual(len(totals),144)
        for r in rows(HERE/"summary.csv"):
            c = totals.pop(key(r))
            for k in ("n","win","pnl"):
                self.assertEqual(int(r[k]),c[k])
        self.assertFalse(totals)

    def test_controls(self):
        ref = {(r["period"],r["rule"]):r for r in rows(HERE/"summary.csv")
               if key(r)[2:]==("100","300","3")}
        for r in rows(HERE/"matched.csv"):
            f = ref[r["period"],r["rule"]]
            self.assertEqual(r["observed"],f["pnl"])
            self.assertEqual(r["kept"],f["candidates"])
        for r in rows(HERE/"prices.csv"):
            if r["mode"]=="0":
                self.assertEqual(r["pnl"],ref[r["period"],r["rule"]]["pnl"])
        for r in rows(HERE/"repriced.csv"):
            base = int(ref[r["period"],r["rule"]]["pnl"])
            self.assertEqual(base+int(r["price_delta"])+int(r["risk_delta"]),int(r["replay_pnl"]))
