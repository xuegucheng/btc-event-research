"""Independent verification of the original C1, the locked pick and two test leaders."""
import csv
import gzip
import math
import statistics
import zipfile
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PICK = "120-35-up-repeat"
MAIN = "060-20-both-all"


def inputs():
    prices, zeros = {}, set()
    for path in sorted((ROOT/"data/r06").glob("index-*.zip")):
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            for row in f:
                ts,op,*_ = row.split(b",")
                if ts.isdigit():
                    prices.setdefault(int(ts)//60000,float(op))
    for path in sorted((ROOT/"data/r04").glob("perp-*.zip")):
        with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
            for row in f:
                fields = row.split(b",")
                if fields[0].isdigit() and not float(fields[5]):
                    zeros.add(int(fields[0])//60000)
    return prices,zeros


def compute(p,zeros,n,k,repeat):
    last = None
    trades = []
    ready, day = 0,-1
    for t in range(0,len(p)-15,5):
        ref = p[t-4-n:t-4] if t>=n+4 else []
        old,last = last,None
        if not ref or None in ref or p[t] is None:
            continue
        avg = statistics.fmean(ref)
        sigma = math.sqrt(math.fsum((x-avg)**2 for x in ref)/(n-1))
        if sigma==0:
            continue
        last = (1 if p[t]<avg else -1) if abs(p[t]-avg)>=k*sigma else 0
        if not last or (repeat and (last!=1 or old!=1)):
            continue
        if t<65 or None in p[t-65:t+3] or zeros.intersection(range(t-5,t+2)):
            continue
        if None in (p[t+3],p[t+5],p[t+13],p[t+15]) or t+2<ready:
            continue
        if t//1440!=day:
            day,losses,num = t//1440,0,0
        if losses==3 or num==8:
            continue
        y = last*((p[t+13]>p[t+3])-(p[t+13]<p[t+3]))
        num += 1
        losses = losses+1 if y<0 else 0
        trades.append((t,last,y))
        ready = t+13
    return trades


if __name__=="__main__":
    price,z = inputs()
    for tag,period,start,days in [("dev","train","2024-01-01",366),("dev","validation","2025-01-01",365),
                                  ("test","test","2026-01-01",334),("extra","history","2023-01-01",365),
                                  ("extra","dec","2026-12-01",24)]:
        base = int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp())//60
        p = [price.get(base+i) for i in range(days*1440)]
        zero = set() if tag=="extra" else {i-base for i in z}
        codes = [MAIN,PICK]+(["030-40-up-repeat","030-35-up-repeat"] if tag=="test" else [])
        logs = {c:[] for c in codes}
        with gzip.open(HERE/f"{tag}_ledger.csv.gz","rt") as f:
            for r in csv.DictReader(f):
                if r["period"]==period and r["code"] in logs:
                    logs[r["code"]].append(tuple(int(r[x]) for x in ("minute","side","result")))
        for c in codes:
            n,k,_,kind = c.split("-")
            expected = compute(p,zero,int(n),int(k)/10,kind=="repeat")
            assert expected==logs[c],(period,c,len(expected),len(logs[c]))
            print(period,c,len(expected))
