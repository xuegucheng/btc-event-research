"""Post hoc checks. Do not use for parameter selection."""
import numpy as np
import pandas as pd
from research import HERE,ROOT,load,features,bt,stats,FEATURES


def neighbors(g):
    # Match same UTC hour, direction, within 45 days, six features and absolute z.
    fields=FEATURES+["z"]
    a=g.copy()
    a[fields]=(a[fields]-a[fields].mean())/a[fields].std()
    matches=[]
    for _,part in a.groupby(["hour","C1"]):
        base=part[~part.weekend]
        pool=base[fields].to_numpy()
        for t,row in part[part.weekend].iterrows():
            diff=np.abs(pool-row[fields].to_numpy(float))
            valid=(diff.max(axis=1)<=1)&(np.abs(base.index.asi8-t.value)<=45*86400*10**9)
            if not valid.any():
                continue
            j=np.argmin(np.where(valid,(diff**2).sum(axis=1),np.inf))
            matches.append(dict(t=t,work_time=base.index[j],weekend_y=row.y,work_y=base.y.iloc[j],
                                distance=np.linalg.norm(diff[j])))
    return pd.DataFrame(matches)


def main():
    raw=load()
    scores=pd.read_csv(HERE/"scores.csv.gz",index_col="t",parse_dates=True)
    med=pd.read_csv(HERE/"volume_by_hour.csv",index_col=0).iloc[:,0]
    results=[]
    impact=[]
    for period,(lo,hi) in bt.PERIODS.items():
        x=raw[(raw.index>=lo)&(raw.index<hi)]
        a=features(x)
        a["volume"]=np.log(a.volume/a.hour.map(med))
        a["z"]=(a.p0-a["mean"]).abs()/a.sd
        a=a.join(scores[scores.period==period][["score","spaced"]])
        w=a[~a.weekend].dropna(subset=["score"]).copy()
        # Entire current calendar day excluded. 28 trailing days, warmup 28 days.
        cut=w.score.rolling("28D",closed="left").quantile(.8)
        cut=cut.groupby(cut.index.normalize()).transform(lambda series:series.iloc[0])
        ready=w.index>=pd.Timestamp(lo)+pd.offsets.Day(28)
        rules={"rolling":w[ready&(w.score>=cut)],"after_warmup":w[ready]}
        if period=="test":
            depth=pd.read_csv(ROOT/"data/r07/r09_depth.csv",index_col="t",parse_dates=True)
            h=w.join(depth).dropna(subset=["depth","cut"])
            rules.update(thin=h[h.depth<h.cut],depth_available=h)
        for name,sub in rules.items():
            log=bt.execute(sub,"C1",3)
            b=log[log.action=="trade"]
            results.append(dict(period=period,rule=name,signals=len(sub),**bt.metrics(b)))
        asia=a[a.spaced&(a.slot==0)].dropna(subset=FEATURES).copy()
        pairs=neighbors(asia)
        pairs.to_csv(HERE/f"pairs_{period}.csv",index=False)
        print(period,len(pairs),pairs.work_time.nunique(),(pairs.weekend_y>0).mean(),(pairs.work_y>0).mean())
        for h in [1,3,5,10]:
            edge=asia.C1*(x.price.shift(-3-h).reindex(asia.index)/asia.p3-1)*10000
            for wk,q in asia.groupby("weekend"):
                e=edge.loc[q.index].dropna()
                impact.append(dict(period=period,weekend=wk,horizon=h,n=len(e),wins=(e>0).sum(),
                                   loss=(e<0).sum(),rate=(e>0).sum()/(e!=0).sum(),
                                   median_bp=e.median(),small_win=((e>0)&(e<=1)).mean(),
                                   large_win=(e>1).mean(),large_loss=(e<-1).mean()))
    pd.DataFrame(results).to_csv(HERE/"additional.csv",index=False)
    pd.DataFrame(impact).to_csv(HERE/"movement.csv",index=False)


if __name__=="__main__":
    main()
