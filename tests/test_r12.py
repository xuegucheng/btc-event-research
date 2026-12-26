import csv
import gzip
import unittest
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]/"experiments/R12/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(HERE/name,"rt",encoding="utf8") as f:
        yield from csv.DictReader(f)


class R12(unittest.TestCase):
    def test_accounts(self):
        pool = {r["t"]:r for r in rows("pool.csv.gz")}
        c = {r[""]:float(r["median"]) for r in rows("thresholds.csv") if r["median"]}
        expected = defaultdict(set)
        for stamp,r in pool.items():
            if r["DB"]!="True":
                continue
            s = int(float(r["score"])>c["score"])
            i = int(float(r["ratio"])<=c["ratio"])
            rules = ["DB","flat" if float(r["recovery"])<=0 else "up",
                     f"S{s}I{i}","delay4","delay5","delay6"]
            for k in ("rv","volume","sell5","trend","spot"):
                v = float(r["spot_recent" if k=="spot" else k])
                rules.append(k+str(int(v>c.get(k,0))))
            for name in rules:
                expected[r["period"],name].add(stamp)
        totals = {}
        prev = None
        for r in rows("ledger.csv.gz"):
            key = r["period"],r["rule"]
            if key!=prev:
                self.assertNotIn(key,totals)
                totals[key] = acc = Counter()
                prev,day,free = key,None,datetime.min
            t = datetime.fromisoformat(r["t"])
            if t.date()!=day:
                day,n,loss = t.date(),0,0
            f = pool[r["t"]]
            if key[1] in ("B","r10"):
                self.assertEqual(f[key[1]],"True")
            else:
                expected[key].remove(r["t"])
            d = int(r["delay"])
            move = float(f[f"p{d+10}"])-float(f[f"p{d}"])
            y = (move>0)-(move<0)
            self.assertEqual(y,int(r["result"]))
            execute = t+timedelta(minutes=2)>=free and n<8 and loss<3
            self.assertEqual(execute,r["action"]=="trade")
            if execute:
                free = t+timedelta(minutes=d+10)
                n += 1
                loss = loss+1 if y<0 else 0
                acc["n"] += 1
                acc["win"] += y>0
                acc["pnl"] += {1:8,-1:-10,0:0}[y]
            self.assertEqual(int(r["equity"]),10000+acc["pnl"])
        self.assertFalse(any(expected.values()))
        self.assertEqual(len(totals),66)
        for r in rows("summary.csv"):
            a = totals.pop((r["period"],r["rule"]))
            for k in ("n","win","pnl"):
                self.assertEqual(a[k],int(r[k]))
        self.assertFalse(totals)
        self.assertEqual(len(list(rows("verdict.csv"))),19)
