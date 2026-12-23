import numpy as np
import pandas as pd
from fetch import DATA,HERE,MONTHS


def load(market):
    cols = [0,1,4,5,9] if market=="spot" else [0,1]
    frames=[]
    for month in MONTHS:
        path=DATA/market/f"BTCUSDT-1m-{month}.zip"
        df=pd.read_csv(path,header=None,skiprows=int(market=="index"),usecols=cols)
        stamp=df.pop(0)
        df.index=pd.to_datetime(stamp,unit="us" if stamp.iloc[0]>10**14 else "ms")
        assert df.index.is_unique and df.index.is_monotonic_increasing
        assert (df.index.to_period("M")==month).all() and (df.index.second==0).all()
        assert (df[1]>0).all()
        frames.append(df)
    return pd.concat(frames)


def events(x,side):
    a=x.copy()
    a["pressure"]*=side
    a["impact"]*=side
    train=a.index.year==2023
    cutoff=a.loc[train,"pressure"].quantile(.99)
    a=a[(a.pressure>=cutoff)&(a.impact>0)].copy()
    fit=a[a.index.year==2023]
    a["cell"]=0
    for key in ["pressure","activity","vol"]:
        edges=fit[key].quantile([1/3,2/3]).values
        a["cell"]=a.cell*3+np.searchsorted(edges,a[key])
    limits=a[a.index.year==2023].groupby("cell").impact.quantile(.25)
    print("fitted cells, unsupported events",len(limits),(~a.cell.isin(limits.index)).sum())
    a=a[a.cell.isin(limits.index)].copy()
    a["weak"]=a.impact<=a.cell.map(limits)
    selected=[]
    free=pd.Timestamp.min
    for stamp in a.index:
        if stamp>=free:
            selected.append(stamp)
            free=stamp+pd.Timedelta("12min")
    b=a.loc[selected].copy()
    b["side"]=side
    print("side, cutoff, candidates, retained",side,cutoff,len(a),len(b))
    return b


def compare(group,days,bootstrap):
    # Daily counts by matched cell, arm and outcome
    n=np.zeros((days,27,2,3))
    np.add.at(n,(group.index.dayofyear-1,group.cell,group.weak.astype(int),group.y+1),1)
    weights=np.ones((1,days))
    if bootstrap:
        weights=np.vstack([weights,np.random.default_rng(4101).multinomial(days,[1/days]*days,2000)])
    arr=(weights@n.reshape(days,-1)).reshape(-1,27,2,3)
    count=arr[:,:,:,0]+arr[:,:,:,2]
    keep=(count>0).all(axis=2)
    w=count[:,:,1]*keep
    den=w.sum(1)
    with np.errstate(invalid="ignore",divide="ignore"):
        p=(arr[:,:,1,2]*keep).sum(1)/den
        q=(arr[:,:,0,2]*w/np.maximum(count[:,:,0],1)).sum(1)/den
    loss,tie,win=arr[0,keep[0],1,:].sum(0)
    total=win+loss+tie
    result=dict(n=int(total),win=int(win),loss=int(loss),tie=int(tie),
                controls=int(arr[0,keep[0],0,:].sum()),cells=int(keep[0].sum()),
                rate=p[0],control=q[0],delta=p[0]-q[0],
                net=(.8*win-loss)/total if total else np.nan)
    if bootstrap:
        for key,val in [("rate",p),("delta",p-q)]:
            result[key+"_lo"],result[key+"_hi"]=np.nanquantile(val[1:],[.025,.975])
    return result


def main():
    times=pd.date_range("2023-01-01","2026-01-01",freq="min",inclusive="left")
    s=load("spot").reindex(times)
    idx=load("index")[1].reindex(times)
    print("missing by year",idx.isna().groupby(times.year).sum().to_dict(),s[1].isna().groupby(times.year).sum().to_dict())
    print("missing spot/index, zero volume",s[1].isna().sum(),idx.isna().sum(),(s[5]==0).sum())
    assert ((s[9]>=0)&(s[9]<=s[5])).all() or ((s[9].between(0,s[5]))|s[5].isna()).all()
    avg=s[5].shift().rolling(60).mean()
    r=np.log(s[4]/s[1])
    x=pd.DataFrame(dict(pressure=(s[5]-2*s[9])/avg,impact=-r,
                        activity=s[5]/avg,vol=r.shift().rolling(60).std()))
    # Signal time is the first boundary after the completed bar.
    x=x.shift()
    x=x.where((avg.shift()>0)&(times.year==(times+np.timedelta64(12,"m")).year),axis=0)
    x=x.dropna()
    print("eligible",x.groupby(x.index.year).size().to_dict())
    summaries=[]
    monthly=[]
    for side in (1,-1):
        e=events(x,side)
        for name,price,d in [
            ("index",idx,1),("index",idx,0),("index",idx,2),("spot",s[1],1)]:
            y=np.sign(price.shift(-d-10)-price.shift(-d))*side
            a=e.assign(y=y.reindex(e.index)).dropna().astype({"y":int})
            for year,g in a.groupby(a.index.year):
                result=compare(g,366 if year==2024 else 365,d==1 and name=="index")
                summaries.append(dict(year=year,side=side,price=name,delay=d*60,
                                      raw=int(g.weak.sum()),**result))
                if d==1 and name=="index":
                    common=g[g.y!=0].groupby("cell").weak.nunique()
                    used=g[g.cell.isin(common[common==2].index)&g.weak]
                    assert (used.index.to_series().diff().dropna()>=pd.Timedelta("12min")).all()
                    entry=idx.loc[used.index+pd.Timedelta("1min")].to_numpy()
                    exit_price=idx.loc[used.index+pd.Timedelta("11min")].to_numpy()
                    np.testing.assert_array_equal(np.sign(exit_price-entry)*side,used.y)
                    for month,h in used.groupby(used.index.month):
                        w,l,t=(int((h.y==k).sum()) for k in [1,-1,0])
                        monthly.append(dict(year=year,month=month,side=side,win=w,loss=l,tie=t,
                                            rate=w/max(1,w+l),net=(.8*w-l)/len(h)))
    for row in summaries:
        if row["price"]=="index" and row["delay"]==60:
            for key in ("win","loss","tie"):
                assert row[key]==sum(h[key] for h in monthly if h["year"]==row["year"] and h["side"]==row["side"])
    pd.DataFrame(summaries).to_csv(HERE/"summary.csv",index=False,float_format="%.6f")
    pd.DataFrame(monthly).to_csv(HERE/"monthly.csv",index=False,float_format="%.6f")

if __name__=="__main__":
    main()




