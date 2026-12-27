import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R27/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def key(r):
    return tuple(r[k] for k in ["period","group","rule","main_wait","lag","bp"])


class R27(unittest.TestCase):
    def test_paths(self):
        events = [r for r in rows("events.csv.gz") if r["gap0"]=="True"]
        self.assertEqual(len(events),74)
        for r in events:
            flags = []
            for j in range(1,4):
                fade = float(r[f"spot_flow{j}"])>=float(r["spot_now"])/2
                turn = float(r[f"perp_flow{j}"])>0 and float(r[f"perp{j}"])>float(r[f"perp{j-1}"])
                if fade and turn:
                    flags.append(j)
            self.assertEqual(int(r["dual"]),min(flags,default=-1))
        for r in rows("attribution.csv"):
            self.assertEqual(float(r["entry"])+float(r["expiry"]),int(r["end"])-int(r["start"]))

    def test_ledger(self):
        s = {key(r):r for r in rows("summary.csv")}
        self.assertEqual(len(s),352)
        a = {r["t"]:r for r in rows("events.csv.gz")}
        free,counts = {},Counter()
        for r in rows("ledger.csv.gz"):
            k = key(r)
            e = a[r["t"]]
            d = int(r["wait"])
            if e["strict"]=="True":
                self.assertEqual(d,int(r["main_wait"]))
            else:
                j = 0 if r["rule"]=="fixed" else int(e[r["rule"]])
                self.assertGreaterEqual(j,0)
                self.assertEqual(d,j+int(r["lag"]))
            self.assertAlmostEqual(float(r["entry"]),float(e[f"p{d+2}"]))
            self.assertAlmostEqual(float(r["exit"]),float(e[f"p{d+12}"])*(1-int(r["bp"])/10000))
            t = datetime.fromisoformat(r["t"])+timedelta(minutes=2)
            self.assertEqual(t<free.get(k,t),r["action"]=="overlap")
            if r["action"]=="trade":
                free[k] = t+timedelta(minutes=d+10)
                counts[k,"n"] += 1
                counts[k,"pnl"] += int(r["pnl"])
        for k,r in s.items():
            for field in ["n","pnl"]:
                self.assertEqual(counts[k,field],int(r[field]))
        for r in rows("controls.csv"):
            k = (r["period"],r["group"],r["rule"],"3" if r["group"]=="merged" else "-1",r["lag"],"2")
            self.assertEqual(r["pnl"],s[k]["pnl"])
            self.assertTrue(0<float(r["p"])<=1)

    def test_reference(self):
        fixed = [r for r in rows("summary.csv") if r["group"]=="merged" and r["rule"]=="fixed"
                 and r["main_wait"]==r["lag"]=="3" and r["bp"]=="2"]
        self.assertEqual([(int(r["n"]),int(r["pnl"])) for r in fixed],[(82,62),(61,74)])
