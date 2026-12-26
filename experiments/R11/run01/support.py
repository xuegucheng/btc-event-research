"""Offline R11 features. The R10 weights and score threshold remain frozen."""
from pathlib import Path
import sys
import hashlib
import zipfile
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
R10=ROOT/"experiments/R10/run01"
sys.path.insert(0,str(R10))
import signals as frozen
bt=frozen.bt


def inputs(period):
    x=frozen.read(period)
    year=str(x.index[0].year)
    # Verify raw market inputs and the cached values actually used by R10.
    for r in pd.read_csv(R10/"markets.csv").itertuples():
        if not r.stamp.startswith(year):
            continue
        path=ROOT/f"data/r04/{r.kind}-{r.stamp}.zip"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
        d=pd.read_csv(path,header=None,skiprows=int(r.kind=="perp"),usecols=[0,5,9])
        d.index=pd.to_datetime(d[0],unit="us" if r.kind=="spot" and year>"2024" else "ms")
        vol=d[5].where(d[5]>0)
        np.testing.assert_array_equal(x.loc[d.index,r.kind+"_q"],vol)
        np.testing.assert_array_equal(x.loc[d.index,r.kind+"_v"],(2*d[9]-vol).round(8))
    prices=pd.DataFrame(index=x.index,columns=[1,3],dtype=float)
    for r in pd.read_csv(R10/"inputs.csv").itertuples():
        if not r.path.startswith("data/r06/index-"+year):
            continue
        path=ROOT/r.path
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
        with zipfile.ZipFile(path) as z:
            skip=int(z.open(z.namelist()[0]).read(1)==b"o")
        d=pd.read_csv(path,header=None,skiprows=skip,usecols=[0,1,3])
        d.index=pd.to_datetime(d.pop(0),unit="ms")
        assert (d[3]>0).all() and (d[3]<=d[1]).all() and d.index.is_unique
        prices.loc[d.index]=prices.loc[d.index].fillna(d)
    np.testing.assert_array_equal(prices[1],x.price)
    x["low"]=prices[3]
    return x


def candidates(x):
    a=frozen.features(x)
    frozen.predict(a)
    a=a[(a.C1==1)&~a.weekend].copy()
    a["r10"]=a.D
    a["all_up"]=True
    t=x.index.get_indexer(a.index)
    ids=t[:,None]+np.arange(-5,2)
    q=x.perp_q.to_numpy()[ids]
    sell=-x.perp_v.to_numpy()[ids]
    lows=x.low.to_numpy()[ids]
    a["sell5"]=sell[:,:5].sum(1).round(8)
    a["early"]=sell[:,3:5].sum(1).round(8)
    a["late"]=sell[:,5:].sum(1).round(8)
    a["impact5"]=-1e6*a.shock/a.sell5.where(a.sell5>0)
    a["impact_before"]=1e6*(1-a.p0/x.price.to_numpy()[t-2])/a.early.where(a.early>0)
    a["impact_after"]=1e6*(1-a.p2/a.p0)/a.late.where(a.late>0)
    a["low5"]=lows[:,:5].min(1)
    a["low2"]=lows[:,5:].min(1)
    a["volume5"]=q[:,:5].sum(1).round(8)
    a["volume2"]=q[:,5:].sum(1).round(8)
    a["B"]=a.active&(a.impact_before>0)&(a.impact_after<=a.impact_before/2)
    a["C"]=a.active&(5*a.volume2>2*a.volume5)&(a.low2>=a.low5)
    return a


def cells(a,edges):
    return 3*np.searchsorted(edges.sell5,a.sell5)+np.searchsorted(edges.rv,a.rv)


def classify(a):
    e=pd.read_csv(HERE/"edges.csv",float_precision="round_trip")
    limits=pd.read_csv(HERE/"limits.csv",index_col=0,float_precision="round_trip")
    a["cell"]=cells(a,e)
    a["A"]=a.active&(a.impact5<=a.cell.map(limits.median_impact))
    a["support"]=a.A|a.B|a.C
    a["D"]=a.r10&a.support
    for k in "ABC":
        a["D"+k]=a.r10&a[k]
    assert not (a.r10&~a.active).any()
    return a


if __name__=="__main__":
    train=candidates(inputs("train"))
    g=train[train.active].copy()
    edges=g[["sell5","rv"]].quantile([1/3,2/3])
    g["cell"]=cells(g,edges)
    limits=g.groupby("cell").impact5.agg(n="size",median_impact="median")
    assert len(limits)==9
    edges.to_csv(HERE/"edges.csv",index=False)
    limits.to_csv(HERE/"limits.csv")
    print(edges,limits,sep="\n")
