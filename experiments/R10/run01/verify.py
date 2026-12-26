"""Independent raw replay, including a separate, post hoc delayed confirmation."""
import math
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def account(g,offset,confirm):
    ready=datetime.min
    history=defaultdict(list)
    values=[]
    for r in g.itertuples():
        t=r.Index.to_pydatetime()
        now=t+timedelta(minutes=confirm)
        if now<ready:
            continue
        day=history[now.date()]
        if len(day)>=8 or day[-3:]==[-1]*3:
            continue
        entry=t+timedelta(minutes=offset)
        ready=entry+timedelta(minutes=10)
        y=r.C1*np.sign(r.exit-r.entry)
        day.append(y)
        values.append((t,y))
    return values


def extra():
    records=[]
    signals=pd.read_csv(HERE/"signals.csv.gz",parse_dates=["t"],index_col="t")
    for label in ["train","validation","test"]:
        raw=np.load(ROOT/f"data/r10/{label}.npz")
        begin={"train":"2024","validation":"2025","test":"2026"}[label]
        grid=pd.date_range(begin+"-01-01",periods=len(raw["price"]),freq="min")
        p=pd.Series(raw["price"],index=grid)
        a=signals[(signals.period==label)&signals.active].copy()
        a["entry"]=p.shift(-7)
        a["exit"]=p.shift(-17)
        a=a.dropna(subset=["entry","exit","ended"])
        # t+6 confirms, t+7 enters. Calendar eligibility uses the new entry timestamp.
        a=a[(a.index+pd.offsets.Minute(7)).weekday<5]
        for group,g in [("all",a),("ended",a[a.ended==1]),("persist",a[a.ended==0])]:
            vals=account(g,7,6)
            w=sum(y>0 for _,y in vals)
            l=sum(y<0 for _,y in vals)
            records.append(dict(period=label,group=group,n=len(vals),win=w,loss=l,rate=w/(w+l),net=8*w-10*l))
    pd.DataFrame(records).to_csv(HERE/"delayed.csv",index=False)
    print(pd.DataFrame(records))


def verify():
    # Aggregate the downloaded columns independently with integer units.
    days=pd.date_range("2026-01-01","2026-12-01",freq="min",inclusive="left")
    p=pd.Series(index=days,dtype=float)
    for path in sorted((ROOT/"data/r06").glob("index-2026-*.zip")):
        if path.stem[6:13]>"2026-11":
            continue
        a=pd.read_csv(path,usecols=[0,1])
        a.index=pd.to_datetime(a.iloc[:,0],unit="ms")
        p.loc[a.index]=p.loc[a.index].fillna(a.iloc[:,1])
    assert p.notna().all()
    raw={}
    for kind in ("perp","spot"):
        parts=[]
        for m in range(1,12):
            a=pd.read_csv(ROOT/f"data/r04/{kind}-2026-{m:02}.zip",header=None,
                          skiprows=int(kind=="perp"),usecols=[0,5,9])
            a.index=pd.to_datetime(a[0],unit="ms" if kind=="perp" else "us")
            parts.append(a[[5,9]])
        q=pd.concat(parts).reindex(days)
        assert (q[5]>0).all()
        total=np.rint(q[5].to_numpy()*1e8).astype("int64")
        flow=np.rint(q[9].to_numpy()*1e8).astype("int64")*2-total
        raw[kind]=total,flow
    ref=pd.read_csv(HERE/"signals.csv.gz",parse_dates=["t"],index_col="t")
    ref=ref[ref.period=="test"]
    old=pd.read_csv(ROOT/"experiments/R08/run02/ledger.csv.gz",parse_dates=["t"],index_col="t")
    old=old[(old.period=="test")&(old.strategy=="C1")]
    assert old.index.equals(ref.index)
    model=pd.read_csv(HERE/"model.csv",index_col=0).to_dict(orient="index")
    cut=pd.read_csv(HERE/"cuts.csv").edge.iloc[-1]
    px=p.to_numpy()
    for t,r in zip(days.get_indexer(ref.index),ref.itertuples()):
        side=r.C1
        v={}
        for kind,(qty,flow) in raw.items():
            before=qty[t-5:t].sum()
            recent=qty[t:t+2].sum()
            u=-side*flow[t-5:t+2]
            v[kind+"_pre"]=u[:5].sum()/before
            v[kind+"_recent"]=u[5:].sum()/recent
            v[kind+"_last"]=u[-1]/qty[t+1]
            v[kind+"_fraction"]=sum(u>0)/7
            v[kind+"_activity"]=math.log(2.5*recent/before)
            if kind=="perp":
                pos=u>0
                assert bool(-side*flow[t+3:t+6].sum()<=0)==r.ended
        pool=v["perp_pre"]>0
        active=pool and v["perp_recent"]>0
        assert pool==r.pool and active==r.active
        assert (pool and v["perp_recent"]<v["perp_pre"]/2)==r.A
        assert (active and v["spot_recent"]<=0)==r.B
        assert (pool and all(pos[2:5]) and not all(pos[5:]))==r.C
        assert side*np.sign(px[t+13]-px[t+3])==r.y
        if active:
            window=px[t-64:t-4]
            sd=window.std(ddof=1)
            ret=np.diff(px[t-65:t-4])/px[t-65:t-5]
            v.update(C1=side,z=abs(px[t]-window.mean())/sd,
                     recovery=side*(px[t+2]-px[t])/sd,
                     strength=abs(px[t-5]/px[t-65]-1)/np.linalg.norm(ret))
            eta=model["intercept"]["beta"]+sum(model[k]["beta"]*(z-model[k]["mean"])/model[k]["sd"] for k,z in v.items())
            score=1/(1+math.exp(-eta))
            assert abs(r.score-score)<1e-6 and (score>=cut)==r.D
        else:
            assert not r.D
    print(len(ref),"C1 candidates verified")


if __name__=="__main__":
    extra()
    verify()
