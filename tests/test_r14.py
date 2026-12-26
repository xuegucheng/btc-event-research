import csv
import gzip
import unittest
from collections import Counter, deque
from datetime import datetime,timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]/"experiments/R14/run01"
R13 = HERE.parents[1]/"R13/run01"


def rows(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


class Audit(unittest.TestCase):
    def test_decisions(self):
        def records(name):
            return rows(HERE/name)
        signals = {datetime.fromisoformat(r["t"]):r for r in rows(R13/"predictions.csv.gz")}
        pending = deque(signals)
        pool = deque(maxlen=100)
        hist = {k:deque(maxlen=100) for k in ["A","C"]}
        n = total = 0
        expected = set()
        checks = [(datetime.fromisoformat(r["t"])+timedelta(minutes=2),r)
                  for r in records("state.csv.gz")]
        self.assertEqual(len(checks),len(signals))
        checks.extend((datetime.fromisoformat(r["start"]),r) for r in records("month_start.csv"))
        for d,r in sorted(checks,key=lambda pair:pair[0]):
            while pending and pending[0]+timedelta(minutes=13)<d:
                a = signals[pending.popleft()]
                win = float(a["p13"])>float(a["p3"])
                joint = win and float(a["p6"])>float(a["p3"])
                n += 1
                total += joint
                pool.append((win,joint))
                for parent,k,y in [("A","direct",win),("C","joint",joint)]:
                    if a["bin_"+k]=="5":
                        hist[parent].append(float(a["prob_"+k])-y)
            self.assertEqual(n,int(r["pool_n"]))
            held = sum(x[1] for x in pool)
            weak = n>=200 and held*(n-100)<100*(total-held)
            recent = n>=100 and sum(x[0] for x in pool)<=55
            self.assertEqual(weak,r["rebound"]=="True")
            self.assertEqual(recent,r["recent"]=="True")
            for parent,k in [("A","direct"),("C","joint")]:
                bias = len(hist[parent])==100 and sum(hist[parent])>5
                self.assertEqual(bias,r["bias"+parent]=="True")
                if "t" not in r:
                    continue
                f = signals[datetime.fromisoformat(r["t"])]
                if f["bin_"+k]=="5":
                    for gate,stop in (("base",False),("bias",bias),("rebound",weak),
                                      ("recent",recent),("dual",f["bin_pressure"]!="5")):
                        if not stop:
                            expected.add((parent,gate,r["t"]))
        totals = {}
        last = None
        for r in records("ledger.csv.gz"):
            key = r["period"],r["parent"],r["gate"]
            if key!=last:
                self.assertNotIn(key,totals)
                totals[key] = c = Counter()
                last,free,day = key,datetime.min,None
            t = datetime.fromisoformat(r["t"])
            if key[1]!="pressure":
                expected.remove((key[1],key[2],r["t"]))
            if t.date()!=day:
                day,num,loss = t.date(),0,0
            f = signals[t]
            move = float(f["p13"])-float(f["p3"])
            y = (move>0)-(move<0)
            self.assertEqual(y,int(r["result"]))
            trade = num<8 and loss<3 and t+timedelta(minutes=2)>=free
            self.assertEqual(trade,r["action"]=="trade")
            if trade:
                free = t+timedelta(minutes=13)
                num += 1
                loss = loss+1 if y<0 else 0
                c["n"] += 1
                c["win"] += y>0
                c["pnl"] += {1:8,-1:-10,0:0}[y]
            self.assertEqual(10000+c["pnl"],int(r["equity"]))
        self.assertFalse(expected)
        self.assertEqual(len(totals),33)
        for r in records("summary.csv"):
            c = totals.pop((r["period"],r["parent"],r["gate"]))
            for k in ["n","win","pnl"]:
                self.assertEqual(int(r[k]),c[k])
        self.assertFalse(totals)
