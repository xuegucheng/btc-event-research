"""Independent test-period reconstruction from cached ZIPs, no strategy imports."""
import csv
import gzip
import math
import statistics
import zipfile
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
START = 1767225600
N = 334*1440


def load():
    p, flow = [None]*N, [None]*N
    for kind, directory in (("index","r06"),("perp","r04")):
        for path in sorted((ROOT/"data"/directory).glob(kind+"-2026-*.zip")):
            if path.stem.split("-")[2]>"11":
                continue
            with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
                for line in f:
                    x = line.decode().split(",")
                    if not x[0].isdigit():
                        continue
                    i = (int(x[0])//1000-START)//60
                    if kind=="index":
                        if p[i] is None:
                            p[i] = float(x[1])
                    else:
                        assert Decimal(x[5])>0
                        flow[i] = int((2*Decimal(x[9])-Decimal(x[5]))*10**8)
    assert None not in p and None not in flow
    return p, flow


def check():
    p, f = load()
    found = {}
    for t in range(65,N-15,5):
        before = sum(f[t-5:t])
        after = sum(f[t:t+2])
        change = p[t]/p[t-5]-1
        trend = p[t-5]/p[t-65]-1
        vol = math.sqrt(math.fsum((p[i]/p[i-1]-1)**2 for i in range(t-64,t-4)))
        turn = p[t+2]-p[t]
        if change<=-.0023471560562991376 and before<0 and after*5>before and turn>0 and p[t+2]>=p[t+1]:
            found["A",t] = 1
        if vol and abs(trend)>=1.5*vol and .2<=-change/trend<=.6 and trend*turn>0 and trend*after>0:
            found["B",t] = 1 if trend>0 else -1
        if vol and abs(trend)<=.5*vol:
            window = p[t-64:t-4]
            mean = statistics.fmean(window)
            sd = math.sqrt(math.fsum((v-mean)**2 for v in window)/59)
            if sd and abs(p[t]-mean)>=2*sd and (mean-p[t+2])*turn>0 and after*turn>0:
                found["C",t] = 1 if turn>0 else -1
    with gzip.open(HERE/"ledger.csv.gz","rt") as f_in:
        rows = [r for r in csv.DictReader(f_in) if r["period"]=="test" and r["strategy"] in ("A","B","C")]
    for offset in (3,5):
        checked = {}
        for r in rows:
            if int(r["offset"])!=offset:
                continue
            t = (int(datetime.fromisoformat(r["t"]).replace(tzinfo=timezone.utc).timestamp())-START)//60
            key = r["strategy"],t
            assert key not in checked
            checked[key] = int(r["side"])
            assert p[t+offset]==float(r["entry"]) and p[t+offset+10]==float(r["exit"])
        assert checked==found, (len(checked),len(found),list(found.keys()-checked.keys())[:5])
        print(offset,len(checked),"signals and endpoints verified")


if __name__=="__main__":
    check()
