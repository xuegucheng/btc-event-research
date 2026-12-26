import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path

EX = Path(__file__).resolve().parents[1]/"experiments"
HERE = EX/"R17/run01"


def rows(path):
    with (gzip.open if path.suffix==".gz" else open)(path,"rt",encoding="utf8") as f:
        yield from csv.DictReader(f)


def key(r):
    return tuple(r[k] for k in ["period","parent","rule","delay","bp"])


class R17(unittest.TestCase):
    def test_training_and_flags(self):
        fits = {}
        for r in rows(HERE/"fits.csv"):
            self.assertLess(datetime.fromisoformat(r["last"])+timedelta(minutes=16),
                            datetime.fromisoformat(r["month"]))
            fits[r["month"][:7],r["model"]] = r
        self.assertEqual(len(fits),116)
        prev = {r["t"]:r for r in rows(EX/"R16/run01/signals.csv.gz")}
        counts = Counter()
        for r in rows(HERE/"scores.csv.gz"):
            s = prev[r["t"]]
            self.assertEqual(s["X"],r["F"])
            for p in "YU":
                self.assertEqual(r[p]=="True",all(s[k]=="True" for k in [p,"pressure","w100_300"]))
            for model in ["bp1","bp2","bp5","norm"]:
                q = fits[r["t"][:7],model]
                move = float(r["p13"])/float(r["p3"])-1
                threshold = float(r["rv"])/(2*6**.5) if model=="norm" else int(model[-1])/10000
                self.assertEqual(float(r[model]),int(move>threshold))
                self.assertEqual(r["bin_"+model]=="5",float(r["prob_"+model])>=float(q["q80"]))
            self.assertEqual(r["large"]=="True",float(r["room"])>=float(q["room"]))
            self.assertEqual(r["flat"]=="True",float(r["recovery"])<=0)
            for p in "FYU":
                for k in ["base","large","flat","bp1","bp2","bp5","norm","combo"]:
                    ok = r[p]=="True"
                    if k in ("large","flat"):
                        ok = ok and r[k]=="True"
                    elif k!="base":
                        ok = (ok or p=="F") and r["bin_"+("bp2" if k=="combo" else k)]=="5"
                        if k=="combo":
                            ok = ok and r["large"]=="True"
                    if ok:
                        counts[r["t"][:4],p,k] += 1
        for r in rows(HERE/"summary.csv"):
            year = dict(warm="2024",validation="2025",test="2026")[r["period"]]
            self.assertEqual(counts[year,r["parent"],r["rule"]],int(r["candidates"]))
        self.assertEqual(len(counts),72)

    def test_execution(self):
        signals = {r["t"]:r for r in rows(HERE/"scores.csv.gz")}
        totals = {}
        last = None
        for r in rows(HERE/"ledger.csv.gz"):
            k = key(r)
            if k!=last:
                self.assertNotIn(k,totals)
                totals[k] = c = Counter()
                last,day,free = k,None,datetime.min
            t = datetime.fromisoformat(r["t"])
            if day!=t.date():
                day,n,loss = t.date(),0,0
            s = signals[r["t"]]
            d = int(r["delay"])
            move = float(s[f"p{d+10}"])*(1-int(r["bp"])/10000)-float(s[f"p{d}"])
            y = (move>0)-(move<0)
            self.assertEqual(y,int(r["result"]))
            trade = n<8 and loss<3 and t+timedelta(minutes=2)>=free
            self.assertEqual(trade,r["action"]=="trade")
            if trade:
                free = t+timedelta(minutes=d+10)
                n += 1
                loss = loss+1 if y<0 else 0
                c["n"] += 1
                c["win"] += y>0
                c["pnl"] += {1:8,-1:-10,0:0}[y]
            self.assertEqual(10000+c["pnl"],int(r["equity"]))
        self.assertEqual(len(totals),288)
        months = {}
        for r in rows(HERE/"monthly.csv"):
            c = months.setdefault(key(r),Counter())
            for j in ["win","pnl","n"]:
                c[j] += int(r[j])
        self.assertEqual(len(months),1152)
        for r in rows(HERE/"summary.csv"):
            c = months.pop(key(r))
            if key(r) in totals:
                self.assertEqual(c,totals.pop(key(r)))
            for j in ["win","pnl","n"]:
                self.assertEqual(int(r[j]),c[j])
        self.assertFalse(months or totals)
