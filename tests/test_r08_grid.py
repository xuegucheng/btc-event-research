import csv
import gzip
import unittest
from collections import Counter,defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R08/run03"


def table(name):
    with (ROOT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class TestC1Grid(unittest.TestCase):
    def test_ranking(self):
        rank = []
        data = {(r["period"],r["code"]):r for r in table("dev_summary.csv")}
        self.assertEqual(len(data),540)
        for (label,c),r in data.items():
            if label!="train":
                continue
            pair = [r,data["validation",c]]
            counts = [int(x["win"])+int(x["loss"]) for x in pair]
            if min(counts)>=200:
                rank.append((-min(float(x["rate"]) for x in pair),-sum(counts),c))
        self.assertEqual([r[2] for r in sorted(rank)],[r["code"] for r in table("ranking.csv")])

    def test_test_accounts(self):
        rows = table("review.csv")
        self.assertEqual(len(rows),270)
        counts = defaultdict(Counter)
        with gzip.open(ROOT/"test_ledger.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                c,t,y = r["code"],int(r["minute"]),int(r["result"])
                if c not in counts:
                    prev,day = -15,-1
                if t//1440!=day:
                    day,losses,n = t//1440,0,0
                self.assertGreaterEqual(t-prev,15)
                self.assertLess(losses,3)
                self.assertLess(n,8)
                prev = t
                losses = losses+1 if y<0 else 0
                n += 1
                counts[c][y]+=1
        months = defaultdict(list)
        for r in table("test_monthly.csv"):
            months[r["code"]].append(int(r["pnl"]))
        for r in rows:
            c = r["code"]
            x = counts[c]
            self.assertEqual(x[1],int(r["win"]))
            self.assertEqual(x[-1],int(r["loss"]))
            self.assertEqual(x[0],int(r["tie"]))
            self.assertEqual(sum(months[c]),8*x[1]-10*x[-1])
            self.assertEqual(sum(months[c])-max(months[c]),int(r["exclude_best"]))
            passed = (int(r["n"])-x[0]>=200 and int(r["train_n"])-int(r["train_tie"])>=200
                      and int(r["validation_n"])-int(r["validation_tie"])>=200
                      and min(int(r[k]) for k in ("pnl","train_pnl","validation_pnl","exclude_best"))>0
                      and sum(v>0 for v in months[c])>=6 and float(r["lo"])>5/9)
            self.assertEqual(str(passed),r["stable"])
