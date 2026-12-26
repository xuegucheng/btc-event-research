"""Descriptive endpoint and offset checks on the same 2026 Asia observations."""
import pandas as pd
import numpy as np
from depth import ROOT,HERE

def main():
    dates=pd.date_range("2026-01-01","2026-12-01",freq="min",inclusive="left")
    price=pd.Series(index=dates,dtype=float)
    for path in sorted((ROOT/"data/r06").glob("index-2026-*.zip")):
        if path.stem[6:13]>"2026-11":
            continue
        x=pd.read_csv(path,usecols=[0,1])
        x.index=pd.to_datetime(x.iloc[:,0],unit="ms")
        price.loc[x.index]=price.loc[x.index].fillna(x.iloc[:,1])
    assert price.notna().all()
    a=pd.read_csv(HERE/"scores.csv.gz",parse_dates=["t"],index_col="t")
    a=a[(a.period=="test")&a.spaced&a.score.notna()&(a.index.hour<8)]
    out=[]
    for wk,g in a.groupby(a.index.weekday>=5):
        t=dates.get_indexer(g.index)
        p=price.to_numpy()
        for start,h in [(3,h) for h in range(1,16)]+[(k,10) for k in range(1,7) if k!=3]:
            edge=g.C1*(p[t+start+h]/p[t+start]-1)*10000
            if start==3 and h==10:
                np.testing.assert_array_equal(np.sign(edge),g.y)
                first=g.C1*(p[t+8]-p[t+3])
                second=g.C1*(p[t+13]-p[t+8])
                print("weekend",wk,"last five correct",sum(second>0),len(g),
                      "loss to win",sum((first<0)&(edge>0)),"win to loss",sum((first>0)&(edge<0)))
                print(g.groupby(g.index.month).y.agg(['size',lambda v: (v>0).mean()]).round(3))
            out.append(dict(weekend=wk,delay=start,horizon=h,n=len(g),wins=sum(edge>0),
                            rate=sum(edge>0)/sum(edge!=0),margin1=sum(edge>1)/len(g)))
    pd.DataFrame(out).to_csv(HERE/"timing.csv",index=False)

if __name__=="__main__":
    main()
