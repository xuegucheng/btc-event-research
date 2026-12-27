import csv
import gzip
import unittest
from collections import Counter
from datetime import datetime,timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]/"experiments/R28/run01"


def rows(name):
    with (gzip.open if name.endswith(".gz") else open)(ROOT/name,"rt",encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def key(r):
    return tuple(r[k] for k in ["period","pool","group","rule","lag","bp"])


class R28(unittest.TestCase):
    def test_triggers(self):
        a = list(rows("events.csv.gz"))
        self.assertEqual(sum(r["old"]=="True" and int(r["no_dual"])==3 for r in a),29)
        for r in a:
            for pool,part in [("relax","added"),("wide","new")]:
                self.assertEqual(int(r[pool]=="True"),int(r[part]=="True")+int(r["old"]=="True"))
            lows = []
            hold = []
            dip = []
            for j in range(1,4):
                low = float(r[f"low{j}"])
                if 10000*(1-float(r[f"p{2+j}"])/float(r["p2"]))>=5:
                    dip.append(j)
                if j>=2 and low>=min(lows) and max(float(r[f"spot{j}"]),float(r[f"spot{j-1}"]))<0:
                    hold.append(j)
                lows.append(low)
            for k,values in [("dip5",dip),("hold",hold),("hold5",set(dip)&set(hold))]:
                self.assertEqual(int(r[k]),min(values,default=-1))

    def test_replay(self):
        a = {r["t"]:r for r in rows("events.csv.gz")}
        counts = Counter()
        free = {}
        for r in rows("ledger.csv.gz"):
            k = key(r)
            e = a[r["t"]]
            d = int(r["wait"])
            if e["strict"]=="True":
                self.assertEqual(d,3)
            else:
                self.assertEqual(e[r["pool"]],"True")
                self.assertGreater(int(e[r["rule"]]),0)
                self.assertEqual(d,int(e[r["rule"]])+int(r["lag"]))
            self.assertAlmostEqual(float(r["entry"]),float(e[f"p{d+2}"]))
            self.assertAlmostEqual(float(r["exit"]),float(e[f"p{d+12}"])*(1-int(r["bp"])/10000))
            t = datetime.fromisoformat(r["t"])+timedelta(minutes=2)
            self.assertEqual(t<free.get(k,t),r["action"]=="overlap")
            if r["action"]=="trade":
                free[k] = t+timedelta(minutes=d+10)
                counts[k,"n"] += 1
                counts[k,"pnl"] += int(r["pnl"])
        s = {key(r):r for r in rows("summary.csv")}
        self.assertEqual(len(s),2260)
        for k,r in s.items():
            for field in ["n","pnl"]:
                self.assertEqual(counts[k,field],int(r[field]))
        for file in ["controls.csv","supplement.csv"]:
            for r in rows(file):
                k = (r["period"],r["pool"],r.get("group","supp"),r["rule"],"3","2")
                self.assertEqual(r["pnl"],s[k]["pnl"])
        for period,count,win in [("validation",64,41),("test",36,24)]:
            x = s[period,"old","merged","no_dual","3","2"]
            self.assertEqual((int(x["n"]),int(x["win"])),(count,win))
