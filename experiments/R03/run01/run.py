from fetch import DATES,ROOT,HERE
import pandas as pd
import numpy as np
import hashlib

def prepare():
    meta=pd.read_csv(HERE.parents[1]/"R05/run01/manifest.csv")
    parts=[]
    for month in sorted(set(d[:7] for d in DATES)):
        raw=ROOT.parent/"r05"/f"BTCUSDT-1m-{month}.zip"
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta.set_index("stamp").loc[month,"sha256"]
        p=pd.read_csv(raw,usecols=[0,1])
        p.index=pd.to_datetime(p.open_time,unit="ms")
        parts.append(p.open)
    price=pd.concat(parts).sort_index()
    assert price.index.is_unique
    a=pd.concat([pd.read_parquet(ROOT/(d+".parquet")) for d in DATES],ignore_index=True)
    print("records",a.n.sum(),"all minutes",len(a))
    a=a[(a.n>=30)&(a.active>=20)&(a.minute+14<1440)].copy()
    signal=pd.to_datetime(a.day)+pd.to_timedelta(a.minute+1,unit="min")
    for d in (0,1,3):
        entry=signal+pd.to_timedelta(d,unit="min")
        a["r"+str(d)]=np.sign(price.reindex(entry+np.timedelta64(10,"m")).values-price.reindex(entry).values)
    a=a.dropna(subset=["r0","r1","r3"])
    a["period"]=np.select([a.day<"2026",a.day<"2026-07"],["train","validation"],default="holdout")
    print("eligible",a.groupby("period").size().to_dict())
    floor=a.loc[a.period=="train","V"].abs().median()
    a=a[(a.V.abs()>=floor)&(a.C!=0)].copy()
    a["against"]=a.V*a.C<0
    fit=a[a.period=="train"]
    cuts=fit.V.abs().quantile([1/3,2/3]).values
    a["cell"]=np.searchsorted(cuts,a.V.abs())+3*(a.volume>fit.volume.median()).astype(int)+6*(a.n>fit.n.median()).astype(int)+12*(a.V>0).astype(int)
    print("floor, terciles, volume, count",floor,cuts,fit.volume.median(),fit.n.median())
    for col in ["concentration","continuity","response"]:
        threshold=fit[col].median()
        print(col,threshold)
        a["high_"+col]=a[col]>=threshold
    keep=[]
    for day,g in a.groupby("day"):
        free=0
        for idx,t in g.minute.items():
            if t>=free:
                keep.append(idx)
                free=t+13
    a=a.loc[keep].copy()
    assert a.groupby("day").minute.diff().dropna().ge(13).all()
    return a

def stats(y):
    w,l,t=[int((y==k).sum()) for k in [1,-1,0]]
    return dict(n=len(y),win=w,loss=l,tie=t,rate=w/(w+l) if w+l else np.nan,
                net=(.8*w-l)/len(y) if len(y) else np.nan)

def compare(g,d):
    y=(np.sign(g.V)*g["r"+str(d)]).astype(int)
    days=g.day.nunique()
    arr=np.zeros((days,24,2,3))
    np.add.at(arr,(pd.factorize(g.day)[0],g.cell,g.against.astype(int),y+1),1)
    weights=np.vstack([np.ones(days),np.random.default_rng(3101).multinomial(days,[1/days]*days,5000)])
    z=(weights@arr.reshape(days,-1)).reshape(-1,24,2,3)
    n=z[:,:,:,0]+z[:,:,:,2]
    common=(n>0).all(axis=2)
    w=n[:,:,1]*common
    denom=w.sum(1)
    assert (denom>0).all()
    r=(common*z[:,:,1,2]).sum(1)/denom
    control=(w*z[:,:,0,2]/np.maximum(n[:,:,0],1)).sum(1)/denom
    use=g.cell.isin(np.flatnonzero(common[0]))
    test=use&g.against
    assert abs(stats(y[test])["rate"]-r[0])<1e-10
    row=dict(delay=d,days=days,raw=int(g.against.sum()),**stats(y[test]),
             cells=common[0].sum(),controls=int((use&~g.against).sum()),control=control[0],
             delta=r[0]-control[0],fixed_up=stats(g.loc[test,"r"+str(d)])["rate"])
    for key,values in [("rate",r),("delta",r-control)]:
        row[key+"_lo"],row[key+"_hi"]=np.quantile(values[1:],[.025,.975])
    return row,test

def run():
    a=prepare()
    summary,monthly,extra=[],[],[]
    for period,g in a.groupby("period"):
        for d in [0,3,1]:
            row,test=compare(g,d)
            summary.append(dict(period=period,**row))
        a.loc[g.index,"matched_test"]=test
        y=np.sign(g.V)*g.r1
        for month,t in g[test].groupby(g.loc[test,"day"].str[:7]):
            monthly.append(dict(period=period,month=month,**stats(y.loc[t.index])))
        con=g.high_concentration & g.concentration.notna()
        div=g.against
        big=g.big*g.small<0
        for key,vals in dict(volume=y,count=np.sign(g.C)*g.r1,discord=y[div],agree=y[~div],
                high_share=y[con],discord_high=y[div&con],persistent=y[g.high_continuity],
                low_response=y[~g.high_response],big_vs_small=np.sign(g.big[big])*g.r1[big],
                big_weak=(np.sign(g.big)*g.r1)[big&~g.high_response&(g.big*g.V>0)]).items():
            extra.append(dict(period=period,rule=key,**stats(vals)))
    for name,rows in [("summary",summary),("monthly",monthly),("explore",extra)]:
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False,float_format="%.7f")
    a.to_csv(HERE/"events.csv",index=False)
if __name__=="__main__": run()

