import csv
import gzip
import unittest
from collections import Counter,deque
from datetime import datetime,timedelta
from math import comb
from pathlib import Path

EX = Path(__file__).resolve().parents[1]/"experiments"
HERE = EX/"R15/run01"


def rows(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8") as f:
        yield from csv.DictReader(f)


class R15(unittest.TestCase):
    def test_states_and_accounts(self):
        h = deque(rows(EX/"R12/run01/pool.csv.gz"))
        signals = {r["t"]:r for r in rows(EX/"R13/run01/predictions.csv.gz")}
        checks = [(datetime.fromisoformat(r["t"])+timedelta(minutes=2),r)
                  for r in rows(HERE/"state.csv.gz")]
        checks.extend((datetime.fromisoformat(r["start"]),r) for r in rows(HERE/"month_start.csv"))
        hist = deque(maxlen=400)
        active = None
        expected = set()
        for d,r in sorted(checks,key=lambda p:p[0]):
            while h and datetime.fromisoformat(h[0]["t"])+timedelta(minutes=13)<d:
                x = h.popleft()
                hist.append(min(float(x["p6"]),float(x["p13"]))>float(x["p3"]))
                if len(hist)==400:
                    y = list(hist)
                    gap = 3*sum(y[-100:])-sum(y[:300])
                    if active is None or abs(gap)>=15:
                        active = gap>=0
            flags = dict(A=gap>=0,B=sum(y[-50:])>sum(y[-100:-50]),C=active)
            self.assertEqual(gap,int(r["gap300"]))
            for k,v in flags.items():
                self.assertEqual(r[k]=="True",v)
            if "t" not in r:
                continue
            t = r["t"]
            z = signals[t]
            flags["base"] = True
            flags["dual"] = z["bin_pressure"]=="5"
            flags["D"] = flags["dual"] and flags["A"]
            for parent,k in [("A","direct"),("C","joint")]:
                if z["bin_"+k]=="5":
                    expected.update((parent,key,t) for key,ok in flags.items() if ok)
        totals = {}
        last = None
        for r in rows(HERE/"ledger.csv.gz"):
            key = r["period"],r["parent"],r["rule"]
            if key!=last:
                self.assertNotIn(key,totals)
                totals[key] = c = Counter()
                last,free,day = key,datetime.min,None
            expected.remove((key[1],key[2],r["t"]))
            t = datetime.fromisoformat(r["t"])
            if t.date()!=day:
                day,n,loss = t.date(),0,0
            f = signals[r["t"]]
            move = float(f["p13"])-float(f["p3"])
            result = (move>0)-(move<0)
            self.assertEqual(result,int(r["result"]))
            trade = n<8 and loss<3 and t+timedelta(minutes=2)>=free
            self.assertEqual(trade,r["action"]=="trade")
            if trade:
                free = t+timedelta(minutes=13)
                n += 1
                loss = loss+1 if result<0 else 0
                c["n"] += 1
                c["win"] += result>0
                c["pnl"] += {1:8,-1:-10,0:0}[result]
            self.assertEqual(10000+c["pnl"],int(r["equity"]))
        self.assertFalse(expected)
        self.assertEqual(len(totals),36)
        for r in rows(HERE/"summary.csv"):
            c = totals.pop((r["period"],r["parent"],r["rule"]))
            for k in ("n","win","pnl"):
                self.assertEqual(int(r[k]),c[k])
        self.assertFalse(totals)

    def test_random_against_exact_tail(self):
        stats = {(r["period"],r["parent"],r["rule"]):r for r in rows(HERE/"summary.csv")}
        controls = list(rows(HERE/"random.csv"))
        self.assertEqual(len(controls),84)
        for r in controls:
            self.assertEqual(int(r["rounds"]),10000)
            if r["mode"]!="trades":
                continue
            prefix = r["period"],r["parent"]
            src,dst = stats[prefix+(r["ref"],)],stats[prefix+(r["rule"],)]
            self.assertEqual(int(src["tie"])+int(dst["tie"]),0)
            w,l,n,x = int(src["win"]),int(src["loss"]),int(dst["n"]),int(dst["win"])
            for k in ("n_low","n_mid","n_high"):
                self.assertEqual(float(r[k]),n)
            exact = sum(comb(w,i)*comb(l,n-i) for i in range(x,min(n,w)+1))/comb(w+l,n)
            self.assertLess(abs(exact-float(r["p"])),.025)
