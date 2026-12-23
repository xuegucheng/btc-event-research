import numpy as np
import pandas as pd
import hashlib
from fetch import HERE,ROOT,DATES

events=pd.read_csv(HERE/"events.csv")
summary=pd.read_csv(HERE/"summary.csv")
assert sorted(events.day.unique())==DATES
for r in pd.read_csv(HERE/"manifest.csv").itertuples():
    assert hashlib.sha256((ROOT/(r.day+".zip")).read_bytes()).hexdigest()==r.sha256
for day in ["2025-03-12","2026-04-06","2026-11-14"]:
    raw=pd.read_csv(ROOT/(day+".zip"),header=None,usecols=[2,5,6])
    ix=(raw[5]//60000000)%1440
    side=np.where(raw[6],-1,1)
    vol=raw[2].groupby(ix).sum()
    v=(side*raw[2]).groupby(ix).sum()/vol
    c=pd.Series(side).groupby(ix).mean()
    feat=pd.read_parquet(ROOT/(day+".parquet"))
    for x,y in [(v,feat.V),(c,feat.C),(vol,feat.volume)]:
        np.testing.assert_allclose(x,y,atol=1e-9)
for month,grp in events.groupby(events.day.str[:7]):
    p=pd.read_csv(ROOT.parent/"r05"/f"BTCUSDT-1m-{month}.zip",usecols=[0,1])
    p.index=p.open_time//60000
    for d in [0,1,3]:
        entry=pd.to_datetime(grp.day).astype("int64")//60000000000+grp.minute+1+d
        np.testing.assert_array_equal(grp["r"+str(d)],np.sign(p.open.loc[entry+10].values-p.open.loc[entry].values))
for r in summary.itertuples():
    a=events[events.period==r.period].copy()
    a["win"]=np.sign(a.V)*a["r"+str(r.delay)]
    b=a[a.against]
    ref=a[~a.against & (a.win!=0)].groupby("cell").win.apply(lambda g:(g>0).mean())
    assert b.cell.isin(ref.index).all()
    assert len(b)==r.n and (b.win>0).sum()==r.win
    np.testing.assert_allclose(b[b.win!=0].cell.map(ref).mean(),r.control,atol=1e-7)
print("Independent volume, count, pricing and matching checks passed.")
