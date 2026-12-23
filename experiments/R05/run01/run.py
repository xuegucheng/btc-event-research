import numpy as np
import pandas as pd
from fetch import HERE, MONTHS, grid, series
CUT=.0023471560562991376
PERIODS={"train":("2024-01","2024-12"),"validation":("2025-01","2025-12"),
         "discovery":("2026-01","2026-06"),"holdout":("2026-07","2026-11"),
         "history":("2021-01","2022-12")}

def load():
    manifest=pd.read_csv(HERE/"manifest.csv")
    stamps=manifest.loc[manifest.sha256!="404","stamp"].tolist()
    parts=[]
    for m in MONTHS:
        p=series(m).reindex(grid(m)) if m in stamps else pd.Series(np.nan,index=grid(m))
        before=p.isna().sum()
        for day in stamps:
            if day.startswith(m+"-"):
                p=p.fillna(series(day))
        if before: print(m,before,"remaining",p.isna().sum())
        if m>="2026-07": assert p.notna().all()
        parts.append(p)
    return pd.concat(parts)

def spaced(mask,gap):
    ids=np.flatnonzero(mask)
    kept=[]
    free=-1
    for i in ids:
        if i>=free:
            kept.append(i)
            free=i+gap
    return np.array(kept,dtype=int)

def metrics(a):
    w,l,t=[int((a==k).sum()) for k in [1,-1,0]]
    return dict(n=len(a),win=w,loss=l,tie=t,rate=w/(w+l) if w+l else np.nan,
                net=(.8*w-l)/len(a) if len(a) else np.nan)

def paired(b,days):
    table=np.zeros((days,4))
    for i,d in enumerate(["w1","w5"]):
        np.add.at(table[:,2*i],b.day,(b[d]>0).astype(int))
        np.add.at(table[:,2*i+1],b.day,(b[d]!=0).astype(int))
    rows=np.random.default_rng(5101).multinomial(days,np.ones(days)/days,5000)@table
    r1=rows[:,0]/rows[:,1]
    r5=rows[:,2]/rows[:,3]
    out={}
    for key,data in [("diff",r5-r1),("wait5",r5)]:
        out[key+"_lo"],out[key+"_hi"]=np.quantile(data,[.025,.975])
    return out

def env(p):
    i=np.arange(len(p))
    move=p.pct_change(5,fill_method=None)
    vol=np.log(p).diff().shift(5).rolling(60).std()
    return i,move,vol

def run():
    allp=load()
    train=allp.loc["2024"]
    i,m,v=env(train)
    shocks=(i%5==0)&(m<=-CUT)&v.notna()
    med=-m[shocks].median()
    volcut=v[shocks].median()
    limits={(k,s):(-s*train.pct_change(k,fill_method=None).iloc[::k]).quantile(.95)
            for k in [1,5] for s in [1,-1]}
    limits[5,1]=CUT
    print("median amplitude, volatility, limits",med,volcut,limits)
    main,months,search,events=[],[],[],[]
    for label,(start,end) in PERIODS.items():
        p=allp.loc[start:end]
        i,m,v=env(p)
        days=len(p)//1440
        assert len(p)==days*1440
        price=p.to_numpy()
        eligible=(i%5==0)&m.notna()&(i+15<len(p))
        pos=spaced(eligible&(m<=-CUT),15)
        def outcome(ids,d,h):
            return np.sign(price[ids+d+h]-price[ids+d])
        def frame(ids):
            return pd.DataFrame(dict(utc=p.index[ids],day=ids//1440,
                cell=ids%1440//480+3*(v.iloc[ids].to_numpy()>volcut),
                vol=v.iloc[ids].to_numpy(),move=m.iloc[ids].to_numpy(),
                w1=outcome(ids,1,10),w5=outcome(ids,5,10))).dropna(subset=["w1","w5"])
        b=frame(pos)
        assert b.utc.diff().dropna().dt.total_seconds().ge(900).all()
        events.append(b.assign(period=label))
        normal=frame(np.flatnonzero(eligible&(m>-CUT)&(m<limits[5,-1])&v.notna()))
        fit=b.dropna(subset=["vol"])
        ci=paired(b,days)
        for d in ["w1","w5"]:
            ref=normal[normal[d]!=0].groupby("cell")[d].apply(lambda a:(a>0).mean())
            main.append(dict(period=label,wait=d,eligible=int(eligible.sum()),days=days,
                             **metrics(b[d]),control=fit.cell.map(ref).mean(),**ci))
        for month,g in b.groupby(b.utc.dt.strftime("%Y-%m")):
            for d in ["w1","w5"]:
                months.append(dict(period=label,month=month,wait=d,**metrics(g[d])))
        for (k,s),cut in limits.items():
            r=p.pct_change(k,fill_method=None)
            ids=spaced((i%k==0)&(-s*r>=cut)&(i+45<len(p)),45)
            valid=np.ones(len(ids),dtype=bool)
            waits=[0,1,2,3,5,8,10,15]
            horizons=[1,3,5,10,15,30]
            for offset in {x for d in waits for h in horizons for x in (d,d+h)}:
                valid &= np.isfinite(price[ids+offset])
            ids=ids[valid]
            groups={"all":ids}
            if (k,s)==(5,1):
                speed=-(price[ids]/price[ids-1]-1)
                amp=-m.to_numpy()[ids]
                vol=v.to_numpy()[ids]
                groups.update(large=ids[amp>=med],small=ids[amp<med],
                              fast=ids[speed>=amp/2],slow=ids[speed<amp/2],
                              high=ids[vol>=volcut],low=ids[vol<volcut])
            for name,subset in groups.items():
                for d in waits:
                    for h in horizons:
                        search.append(dict(period=label,shock=k,side=s,group=name,wait=d,horizon=h,
                                           **metrics(s*outcome(subset,d,h))))
    for name,rows in [("summary",main),("monthly",months),("grid",search)]:
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False,float_format="%.7f")
    pd.concat(events).to_csv(HERE/"events.csv",index=False)
if __name__=="__main__":
    run()
