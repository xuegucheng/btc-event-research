"""Cross-check the R03-02 events without relying on the vectorized settlement logic."""
import hashlib
import numpy as np
import pandas as pd
from collect import NEW, DATES, HERE, ROOT

def check():
    manifest=pd.read_csv(HERE/"manifest.csv")
    assert manifest.day.tolist()==NEW
    for r in manifest.itertuples():
        assert hashlib.sha256((ROOT/(r.day+".zip")).read_bytes()).hexdigest()==r.sha256
    trades=pd.read_csv(HERE/"events.csv.gz")
    assert set(trades.day)==set(NEW) and not set(trades.day).intersection(DATES)
    assert trades.groupby("day").minute.diff().dropna().ge(13).all()
    assert ((trades.V*trades.C<0)==trades.against).all()
    for month,g in trades.groupby(trades.day.str[:7]):
        stamps=[month]+(["2026-06-29"] if month=="2026-06" else [])
        price=pd.concat(pd.read_csv(ROOT.parent/"r05"/f"BTCUSDT-1m-{s}.zip",usecols=[0,1]) for s in stamps)
        price.index=price.open_time//60000
        assert price.index.is_unique
        for d in (0,1,3):
            minute=pd.to_datetime(g.day).astype("int64")//60000000000+g.minute+1+d
            actual=np.sign(price.open.loc[minute+10].values-price.open.loc[minute].values)
            np.testing.assert_array_equal(actual,g["r"+str(d)])
    for row in pd.read_csv(HERE/"summary.csv").itertuples():
        y=np.sign(trades.V)*trades["r"+str(row.delay)]
        ref=y[~trades.against & (y!=0)].groupby(trades.cell).apply(lambda g:(g>0).mean())
        sample=trades[trades.against & trades.cell.isin(ref.index)]
        z=y.loc[sample.index]
        assert len(z)==row.n and (z>0).sum()==row.win and (z<0).sum()==row.loss
        np.testing.assert_allclose(sample.loc[z!=0,"cell"].map(ref).mean(),row.control,atol=1e-8)
        if row.delay==1:
            np.testing.assert_array_equal(trades.index[trades.matched],sample.index)
            m=pd.read_csv(HERE/"periods.csv")
            for key in ["n","win","loss","tie"]:
                assert m[key][:11].sum()==m[key][11:].sum()==getattr(row,key)
    # Check the first unused day per month directly with pandas instead of Arrow.
    for month in range(1,12):
        day=next(d for d in NEW if int(d[5:7])==month)
        raw=pd.read_csv(ROOT/(day+".zip"),header=None,usecols=[2,5,6])
        minute=raw[5]//60000000%1440
        s=np.where(raw[6],-1,1)
        vol=raw[2].groupby(minute).sum()
        v=(s*raw[2]).groupby(minute).sum()/vol
        c=pd.Series(s).groupby(minute).mean()
        a=pd.read_parquet(ROOT/(day+".parquet"))
        for x,y in [(v,a.V),(c,a.C),(vol,a.volume)]:
            np.testing.assert_allclose(x,y.loc[x.index],atol=1e-9)
        eligible=(a.active>=20)&(a.n>=30)&(a.minute<1426)&(a.C!=0)&(a.V.abs()>=0.3899018210172387)
        selected=[]
        for i in a.index[eligible]:
            if not selected or i-selected[-1]>=13: selected.append(i)
        np.testing.assert_array_equal(selected,trades[trades.day==day].minute)
    print("Verified hashes, 11 raw days, endpoints, paired controls and month totals.")

if __name__=="__main__": check()
