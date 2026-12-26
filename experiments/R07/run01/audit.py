"""Check test selections using raw ZIP rows and integer timestamps."""
from bisect import bisect_left
import csv
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def rows(path):
    with zipfile.ZipFile(path) as z, z.open(z.namelist()[0]) as f:
        next(f)
        for line in f:
            yield line.decode().strip().split(",")


def seconds(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def main():
    depth, price, sell = {}, {}, {}
    for file in sorted((ROOT/"data/r07").glob("BTCUSDT-bookDepth-2026-*.zip")):
        if not "2026-07" <= file.stem[-10:] < "2026-12":
            continue
        for t,p,q,_ in rows(file):
            if float(p) == -.2:
                key = seconds(t)
                assert key not in depth
                depth[key] = Decimal(q)
    ts = sorted(depth)
    for m in range(7,12):
        for kind in ("index","perp"):
            for row in rows(ROOT/f"data/r04/{kind}-2026-{m:02}.zip"):
                k = int(row[0])//1000
                if kind=="index":
                    price[k] = Decimal(row[1])
                else:
                    sell[k] = Decimal(row[5])-2*Decimal(row[9])
    with (HERE/"events.csv").open() as f:
        saved = {r["utc"]:r for r in csv.DictReader(f) if r["period"]=="test"}
    with (ROOT/"experiments/R05/run01/events.csv").open() as f:
        original = [r["utc"] for r in csv.DictReader(f) if r["period"]=="holdout"]
    matched = aligned = 0
    for utc in original:
        t = seconds(utc)
        points = [t-300,t,t+120]
        i,j,k = [bisect_left(ts,v)-1 for v in points]
        if i<0 or any(v-ts[p]>60 for v,p in zip(points,[i,j,k])):
            continue
        if any(ts[u+1]-ts[u]>60 for u in range(i,k)):
            continue
        aligned += 1
        a,b,c = [depth[ts[u]] for u in (i,j,k)]
        flow = sum(sell[u] for u in range(t-300,t,60))
        if a<=b or flow<=0:
            continue
        r = saved[utc]
        assert [Decimal(r[key]) for key in ("A","B","C","sell")] == [a,b,c,flow]
        for d in (2,3,5):
            move = price[t+d*60+600]-price[t+d*60]
            assert float(r[f"w{d}"]) == (move>0)-(move<0)
        matched += 1
    assert matched==len(saved)
    print(len(original), aligned, matched)


if __name__=="__main__":
    main()
