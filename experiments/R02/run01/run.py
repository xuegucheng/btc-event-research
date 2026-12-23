import numpy as np
import pandas as pd
from fetch import ROOT,HERE

def load():
    blocks={"spot":[],"index":[],"oi":[]}
    for row in pd.read_csv(HERE/"manifest.csv").itertuples():
        if row.sha256=="404": continue
        m=row.path.split("/")[0]
        if m=="oi":
            a=pd.read_csv(ROOT/row.path,usecols=[0,1,2])
            assert a.symbol.eq("BTCUSDT").all()
            a.index=pd.to_datetime(a.create_time)
            a=a.sum_open_interest
        else:
            a=pd.read_csv(ROOT/row.path,header=None,skiprows=int(m=="index"),
                          usecols=[0,1] if m=="index" else [0,5,9])
            ts=a.pop(0)
            a.index=pd.to_datetime(ts,unit="us" if ts.iloc[0]>10**14 else "ms")
            a=a[1] if m=="index" else a[5]-2*a[9]
        if m=="index" and "2026-06-29" in row.path:
            assert len(a)==1440 and (a.index.normalize()==pd.Timestamp("2026-06-29")).all()
            a=a[~a.index.isin(pd.concat(blocks[m]).index)]
        blocks[m].append(a)
    t=pd.date_range("2024-01-01","2026-07-01",freq="min",inclusive="left")
    data={}
    for m,parts in blocks.items():
        s=pd.concat(parts).sort_index()
        grid=t[::5] if m=="oi" else t
        print(m,"duplicates",s.index.duplicated().sum(),"off-grid",(~s.index.isin(grid)).sum())
        s=s[~s.index.duplicated(keep=False)].reindex(grid)
        if m!="spot": s=s.where(s>0)
        print("gaps",s.isna().groupby(s.index.year).sum().to_dict())
        data[m]=s
    p=data["index"]
    x=pd.DataFrame(index=t[::5])
    x["move"]=p/p.shift(5)-1
    x["vol"]=np.log(p).diff().shift(5).rolling(60).std()
    x["change"]=data["oi"].pct_change(fill_method=None)
    x["sell"]=data["spot"].shift().rolling(5).sum()
    for d in [1,5]:
        x[str(d)]=np.sign(p.shift(-d-10)-p.shift(-d))
    x=x[x.index.year==(x.index+np.timedelta64(15,"m")).year]
    return x.dropna(subset=["move","vol","change"])

def select(x,side):
    train=x[x.index.year==2024]
    cut=(-side*train.move).quantile(.95)
    a=x[-side*x.move>=cut].copy()
    fit=a[a.index.year==2024]
    lo=min(0,fit.change.quantile(.25))
    hi=max(0,fit.change.quantile(.75))
    print("side, shock, oi boundaries",side,cut,lo,hi)
    a["cell"]=a.index.hour//8+3*(a.vol>fit.vol.median())+6*(a.move.abs()>fit.move.abs().median())
    a["weak"]=a.change<=lo
    ids=[]
    for ts in a.index:
        if not ids or (ts-ids[-1]).total_seconds()>=900:
            ids.append(ts)
    a=a.loc[ids]
    return a[a.weak|(a.change>=hi)].copy()

def compare(group,days,bootstrap):
    # Daily counts by matched cell, arm and outcome
    n=np.zeros((days,12,2,3))
    np.add.at(n,(group.index.dayofyear-1,group.cell,group.weak.astype(int),group.y+1),1)
    weights=np.ones((1,days))
    if bootstrap:
        weights=np.vstack([weights,np.random.default_rng(4201).multinomial(days,[1/days]*days,2000)])
    arr=(weights@n.reshape(days,-1)).reshape(-1,12,2,3)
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
    x=load()
    print("eligible",x.groupby(x.index.year).size().to_dict())
    summary=[]
    details=[]
    logs=[]
    for side in (1,-1):
        a=select(x,side)
        for d in [1,5]:
            a["y"]=side*a[str(d)]
            valid=a.dropna(subset=["y"])
            for yr,g in valid.groupby(valid.index.year):
                g=g.astype({"y":int})
                days={2024:366,2025:365,2026:181}[yr]
                res=compare(g,days,True)
                summary.append(dict(year=yr,side=side,delay=d,**res))
                common=g[g.y!=0].groupby("cell").weak.nunique()
                used=g[g.cell.isin(common[common==2].index)].copy()
                assert used.index.to_series().diff().dropna().dt.total_seconds().ge(900).all()
                if d!=1: continue
                logs.append(used.assign(side=side))
                for arm,h in used.groupby("weak"):
                    assert len(h)==res["n" if arm else "controls"]
                    for key,groups in [("month",h.groupby(h.index.month)),("sell",h.dropna(subset=["sell"]).groupby(h.sell>0))]:
                        for label,b in groups:
                            win,loss,tie=[int((b.y==v).sum()) for v in (1,-1,0)]
                            details.append(dict(year=yr,side=side,oi="down" if arm else "up",
                                category=key,label=label,win=win,loss=loss,tie=tie,
                                rate=win/max(1,win+loss),net=(.8*win-loss)/len(b)))
    pd.concat(logs).to_csv(HERE/"events.csv",index_label="utc")
    for name,rows in [("summary",summary),("details",details)]:
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False,float_format="%.6f")

if __name__=="__main__":
    main()


