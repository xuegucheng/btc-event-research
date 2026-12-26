"""R10 offline features and frozen 2024 pressure classifier."""
import sys
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/"experiments/R08"
sys.path.insert(0,str(BASE/"run01"))
import backtest as bt

FIELDS=[k+"_"+f for k in ("spot","perp") for f in ("pre","recent","last","activity","fraction")]
FIELDS+=["z","C1","strength","recovery"]
CACHE=ROOT/"data/r10"


def prepare():
    # Reuse the exact R08 prices and availability mask. Spot is an additional input.
    bt.HERE=HERE
    raw,_=bt.data()
    assert (HERE/"inputs.csv").read_bytes()==(BASE/"run01/inputs.csv").read_bytes()
    manifest=pd.read_csv(ROOT/"experiments/R04/run01/manifest.csv")
    manifest=manifest[manifest.kind.isin(["spot","perp"])]
    manifest.to_csv(HERE/"markets.csv",index=False)
    for kind in ("spot","perp"):
        parts=[]
        for row in manifest[manifest.kind==kind].itertuples():
            path=ROOT/f"data/r04/{kind}-{row.stamp}.zip"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256
            x=pd.read_csv(path,header=None,skiprows=int(kind=="perp"),usecols=[0,5,9])
            x.index=pd.to_datetime(x[0],unit="us" if kind=="spot" and row.stamp>="2025" else "ms")
            assert x[9].between(0,x[5]).all()
            parts.append(x[[5,9]])
        m=pd.concat(parts,verify_integrity=True).sort_index()
        assert m.index.equals(raw.index)
        raw[kind+"_q"]=m[5].where(m[5]>0)
        raw[kind+"_v"]=(2*m[9]-m[5]).round(8).where(m[5]>0)
    np.testing.assert_allclose(raw.perp_v,raw.flow,atol=1e-8,equal_nan=True)
    CACHE.mkdir(exist_ok=True,parents=True)
    for label,(start,end) in bt.PERIODS.items():
        x=raw[(raw.index>=start)&(raw.index<end)]
        np.savez_compressed(CACHE/f"{label}.npz",**{f:x[f].to_numpy() for f in x})


def read(period):
    lo,hi=bt.PERIODS[period]
    with np.load(CACHE/f"{period}.npz",allow_pickle=False) as z:
        return pd.DataFrame(dict(z),index=pd.date_range(lo,hi,inclusive="left",freq="min"))


def features(x):
    a=bt.signals(x)
    a=a[(a.sd>0)&((a.p0-a["mean"]).abs()>=2*a.sd)].copy()
    a["C1"]=np.sign(a["mean"]-a.p0).astype(int)
    a["weekend"]=a.index.weekday>=5
    a["asia"]=a.index.hour<8
    a["z"]=(a.p0-a["mean"]).abs()/a.sd
    a["recovery"]=a.C1*(a.p2-a.p0)/a.sd
    i=x.index.get_indexer(a.index)[:,None]+np.arange(-5,2)
    for k in ("spot","perp"):
        v=-a.C1.to_numpy()[:,None]*x[k+"_v"].to_numpy()[i]
        q=x[k+"_q"].to_numpy()[i]
        a[k+"_pre"]=v[:,:5].sum(1).round(8)/q[:,:5].sum(1)
        a[k+"_recent"]=v[:,5:].sum(1).round(8)/q[:,5:].sum(1)
        a[k+"_last"]=v[:,-1]/q[:,-1]
        a[k+"_activity"]=np.log(q[:,5:].mean(1)/q[:,:5].mean(1))
        a[k+"_fraction"]=(v>0).mean(1)
        if k=="perp":
            a["three"]=(v[:,2:5]>0).all(1)
            a["broken"]=(v[:,5:]<=0).any(1)
    a["pool"]=(a.perp_pre>0)&a[["spot_pre","spot_recent","perp_recent"]].notna().all(axis=1)
    a["active"]=a.pool&(a.perp_recent>0)
    a["A"]=a.pool&(a.perp_recent<a.perp_pre/2)
    a["B"]=a.active&(a.spot_recent<=0)
    a["C"]=a.pool&a.three&a.broken
    return a


def outcomes(a,x):
    # Post-entry variables are never passed into feature creation or the score.
    g=pd.DataFrame(index=a.index)
    g["y"]=np.sign(a.p13-a.p3)*a.C1
    i=x.index.get_indexer(a.index)[:,None]+np.arange(13)
    for k in ("spot","perp"):
        v=-a.C1.to_numpy()[:,None]*x[k+"_v"].to_numpy()[i]
        q=x[k+"_q"].to_numpy()[i]
        g[k+"_future"]=v[:,3:6].sum(1).round(8)/q[:,3:6].sum(1)
        for j in range(13):
            g[k+str(j)]=v[:,j]/q[:,j]
    g["ended"]=(g.perp_future<=0).where(g.perp_future.notna()).astype(float)
    return g


def fit(a,y):
    g=a[a.active&~a.weekend&y.ended.notna()].dropna(subset=FIELDS)
    mean=g[FIELDS].mean()
    sd=g[FIELDS].std()
    x=np.column_stack([np.ones(len(g)),(g[FIELDS]-mean)/sd])
    target=y.loc[g.index,"ended"].to_numpy()
    b=np.zeros(x.shape[1])
    penalty=np.diag([0]+[1]*len(FIELDS))
    for _ in range(50):
        p=1/(1+np.exp(-x@b))
        step=np.linalg.solve((x.T*(p*(1-p)))@x+penalty,x.T@(target-p)-penalty@b)
        b+=step
        if abs(step).max()<1e-10:
            break
    assert abs(step).max()<1e-8
    model=pd.DataFrame({"mean":mean,"sd":sd,"beta":pd.Series(b,index=["intercept"]+FIELDS)})
    model.to_csv(HERE/"model.csv")
    prob=1/(1+np.exp(-x@b))
    pd.DataFrame({"quantile":[.2,.4,.6,.8],"edge":np.quantile(prob,[.2,.4,.6,.8]),
                  "base":target.mean(),"train_n":len(g)}).to_csv(HERE/"cuts.csv",index=False)
    print(len(g),target.mean(),np.quantile(prob,.8))


def predict(a):
    model=pd.read_csv(HERE/"model.csv",index_col=0,float_precision="round_trip")
    limits=pd.read_csv(HERE/"cuts.csv",float_precision="round_trip")
    params=model.loc[FIELDS]
    eta=((a[FIELDS]-params["mean"])/params.sd)@params.beta+model.at["intercept","beta"]
    a["score"]=(1/(1+np.exp(-eta))).where(a.active)
    a["D"]=a.active&(a.score>=limits.edge.iloc[-1])
    return limits


if __name__=="__main__":
    prepare()
    x=read("train")
    a=features(x)
    fit(a,outcomes(a,x))
