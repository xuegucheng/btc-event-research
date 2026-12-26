import sys
from pathlib import Path
import numpy as np
import pandas as pd
from depth import HERE,ROOT

BASE=ROOT/"experiments/R08"
sys.path.insert(0,str(BASE/"run01"))
import backtest as bt

FEATURES=["volume","risk","ratio","trend60","width","fade"]
NAMES=["similar","asia","both","volume","risk","ratio","trend60","width","fade"]


def load():
    bt.HERE=HERE
    raw,_=bt.data()
    assert (HERE/"inputs.csv").read_bytes()==(BASE/"run01/inputs.csv").read_bytes()
    volumes=[]
    for path in pd.read_csv(HERE/"inputs.csv").path:
        if "perp-" in path:
            x=pd.read_csv(ROOT/path,usecols=[0,5])
            volumes.append(pd.Series(x.iloc[:,1].values,index=pd.to_datetime(x.iloc[:,0],unit="ms")))
    raw["qty"]=pd.concat(volumes,verify_integrity=True).reindex(raw.index)
    assert raw.qty.notna().all()
    return raw


def features(raw):
    p=raw.price
    a=bt.signals(raw)
    a=a[(a.sd>0)&((a.p0-a["mean"]).abs()>=2*a.sd)].copy()
    a["C1"]=np.sign(a["mean"]-a.p0).astype(int)
    a["weekend"]=a.index.dayofweek>=5
    a["hour"]=a.index.hour
    a["slot"]=a.hour//8
    a["y"]=np.sign(a.p13-a.p3)*a.C1
    a["volume"]=raw.qty.shift().rolling(60).sum()
    r2=np.log(p).diff()**2
    v=np.sqrt(r2.rolling(60).mean())
    a["risk"]=np.log(v)
    a["ratio"]=np.sqrt(r2.rolling(15).mean())/v
    a["trend60"]=a.strength
    a["width"]=np.log(4*p.rolling(20).std()/p.rolling(20).mean())
    dif=p.ewm(span=12,adjust=False).mean()-p.ewm(span=26,adjust=False).mean()
    hist=(dif-dif.ewm(span=9,adjust=False).mean()).abs()
    a["fade"]=(hist<hist.shift(5)).astype(float)
    a.loc[p.rolling(121).count().reindex(a.index)!=121,"fade"]=np.nan
    return a


def model(parts):
    train=parts["train"].dropna(subset=FEATURES)
    med=train.groupby("hour").volume.median()
    med.to_csv(HERE/"volume_by_hour.csv")
    for a in parts.values():
        a["volume"]=np.log(a.volume/a.hour.map(med))
    train=parts["train"].dropna(subset=FEATURES)
    mu=train[FEATURES].mean()
    sd=train[FEATURES].std()
    def design(a):
        return np.column_stack([np.ones(len(a)),(a[FEATURES]-mu)/sd])
    x=design(train)
    y=train.weekend.to_numpy(float)
    beta=np.zeros(x.shape[1])
    penalty=np.diag([0]+[1]*6)
    for _ in range(40):
        q=1/(1+np.exp(-x@beta))
        step=np.linalg.solve((x.T*(q*(1-q)))@x+penalty,x.T@(y-q)-penalty@beta)
        beta+=step
        if np.max(np.abs(step))<1e-10:
            break
    assert np.max(np.abs(step))<1e-8
    for a in parts.values():
        a["score"]=1/(1+np.exp(-design(a)@beta))
    train=parts["train"].dropna(subset=FEATURES)
    work=train[~train.weekend]
    cuts=work[FEATURES[:-1]].quantile(.25)
    cuts["score"]=work.score.quantile(.8)
    edges=train.score.quantile([.2,.4,.6,.8]).to_numpy()
    pd.DataFrame(dict(mean=mu,sd=sd,beta=pd.Series(beta,index=["intercept"]+FEATURES),
                      cut=cuts)).to_csv(HERE/"model.csv")
    pd.DataFrame({"edge":edges}).to_csv(HERE/"bins.csv",index=False)
    for a in parts.values():
        a["bin"]=np.searchsorted(edges,a.score)
        a["similar"]=a.score>=cuts["score"]
        a["asia"]=a.slot==0
        a["both"]=a.similar&a.asia
        for f in FEATURES[:-1]:
            a["low_"+f]=a[f]<=cuts[f]


def stats(a):
    win=(a.y>0).sum()
    loss=(a.y<0).sum()
    return dict(n=len(a),win=win,loss=loss,rate=win/(win+loss) if win+loss else np.nan)


def blocks(start,end):
    dates=pd.date_range(start,end,inclusive="left",freq="D")
    nw=(len(dates)-1+start.weekday())//7+1
    return np.random.default_rng(9101).multinomial(nw,np.full(nw,1/nw),20000).astype(float)


def week(a,start):
    return ((a.index.normalize()-start).days.to_numpy()+start.weekday())//7


def account(a,start,end,weight,period):
    rows,monthly,logs=[],[],[]
    days=len(pd.bdate_range(start,end,inclusive="left"))
    w=a[~a.weekend]
    g=w.dropna(subset=FEATURES)
    masks={"original":w,"complete":g}
    for f in NAMES:
        k="low_"+f if f in FEATURES[:-1] else f
        masks[f]=g[g[k].astype(bool)]
    for name,sub in masks.items():
        log=bt.execute(sub,"C1",3)
        log["rule"]=name
        log["period"]=period
        logs.append(log[["rule","period","C1","y","action","equity","pnl"]])
        b=log[log.action=="trade"]
        tab=np.zeros((weight.shape[1],2))
        np.add.at(tab,week(b,start),np.column_stack([b.y>0,b.y!=0]).astype(int))
        z=weight@tab
        r=z[z[:,1]>0,0]/z[z[:,1]>0,1]
        q=.025/9
        lo,hi,low95,high95=np.quantile(r,[q,1-q,.025,.975])
        net=b.pnl.groupby(b.index.month).sum().reindex(range(1,end.month if end.month!=1 else 13),fill_value=0)
        rows.append(dict(period=period,rule=name,days=days,signals=len(sub),coverage=len(b)/len(w),
                         daily=len(b)/days,**bt.metrics(b),lo=lo,hi=hi,low95=low95,high95=high95,
                         valid=len(r),green=(net>0).sum(),without_best=net.sum()-net.max()))
        for m in net.index:
            h=b[b.index.month==m]
            monthly.append(dict(period=period,month=m,rule=name,pnl=net[m],**stats(h)))
    return rows,monthly,logs


def match(a,start,weight,mode):
    # Week x cell x weekend x outcome. Use only cells with non-ties on both sides.
    g=a[a.y!=0]
    cell=2*g.hour+(g.C1>0).astype(int)
    if mode=="score":
        cell=cell*5+g["bin"]
    ids=pd.factorize(cell)[0]
    n=len(set(ids))
    counts=np.zeros((weight.shape[1],n,2,2))
    np.add.at(counts,(week(g,start),ids,g.weekend.astype(int),(g.y>0).astype(int)),1)
    active=counts.sum((0,3)).min(1)>0
    counts=counts[:,active]
    def calc(z):
        den=z.sum(3)
        ok=den.min(2)>0
        w=den[:,:,1]*ok
        total=w.sum(1)
        hit=z[:,:,:,1]/np.maximum(den,1)
        return total,(hit[:,:,1]*w).sum(1)/total,(hit[:,:,0]*w).sum(1)/total
    total,r,c=calc(counts.sum(0,keepdims=True))
    draws=[]
    for batch in np.array_split(weight,40):
        _,u,v=calc((batch@counts.reshape(len(counts),-1)).reshape(len(batch),-1,2,2))
        draws.extend(u-v)
    lo,hi=np.quantile(draws,[.025,.975])
    return dict(adjust=mode,kept=int(total[0]),weekend=r[0],work=c[0],gap=r[0]-c[0],lo=lo,hi=hi)


def spaced(a):
    ids=[]
    for t in a.index:
        if not ids or t.value-ids[-1].value>=900_000_000_000:
            ids.append(t)
    return a.loc[ids]


def main():
    raw=load()
    parts={k:features(raw[(raw.index>=s)&(raw.index<e)]) for k,(s,e) in bt.PERIODS.items()}
    model(parts)
    rows,months,logs,matched,groups,hours,profiles=[],[],[],[],[],[],[]
    for label,a in parts.items():
        start,end=map(pd.Timestamp,bt.PERIODS[label])
        weight=blocks(start,end)
        r,m,l=account(a,start,end,weight,label)
        rows.extend(r); months.extend(m); logs.extend(l)
        original=bt.execute(a,"C1",3)
        original=original[original.action=="trade"]
        b=spaced(a)
        for mode,h in [("account",original),("spaced",b)]:
            for (wk,slot),q in h.groupby(["weekend","slot"]):
                hours.append(dict(period=label,mode=mode,weekend=wk,slot=slot,**stats(q)))
            for (wk,hour),q in h.groupby(["weekend","hour"]):
                hours.append(dict(period=label,mode=mode,weekend=wk,hour=hour,**stats(q)))
        g=b.dropna(subset=FEATURES).copy()
        if label=="test":
            g=g.join(pd.read_csv(ROOT/"data/r07/r09_depth.csv",index_col="t",parse_dates=True))
            g["thin"]=(g.depth<g.cut).where(g.depth.notna()&g.cut.notna())
        for area,h in [("day",g),("asia",g[g.asia])]:
            for mode in ("hour","score"):
                matched.append(dict(period=label,area=area,total=int(h.weekend.sum()),**match(h,start,weight,mode)))
            for wk,sub in h.groupby("weekend"):
                profiles.append(dict(period=label,area=area,weekend=wk,**stats(sub),
                                     **sub[FEATURES+["score","similar"]].mean().to_dict()))
                for f in NAMES+["thin"]:
                    col="low_"+f if f in FEATURES[:-1] else f
                    if col not in sub: continue
                    for yes,u in sub.groupby(col):
                        groups.append(dict(period=label,area=area,weekend=wk,rule=f,selected=bool(yes),**stats(u)))
        a["period"]=label
        a["spaced"]=a.index.isin(b.index)
    s=pd.DataFrame(rows)
    val=s[s.period=="validation"].set_index("rule")
    s["pass_all"]=(s.period=="test")&s.rule.isin(NAMES)&(s.win+s.loss>=200)&(s.pnl>0)&(s.green>=6)&(s.without_best>0)&(s.lo>5/9)&(s.valid>=19000)&s.rule.map((val.pnl>0)&(val.win+val.loss>=200))
    s.to_csv(HERE/"summary.csv",index=False)
    for name,records in [("monthly",months),("matched",matched),("groups",groups),("hours",hours),("profiles",profiles)]:
        pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False)
    for name,df in [("ledger",pd.concat(logs)),("scores",pd.concat(parts.values())[["period","C1","y","score","bin","similar","spaced"]])]:
        df.to_csv(HERE/f"{name}.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
