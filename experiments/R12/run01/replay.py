from prepare import HERE, R11, R10, SCALE, bt, np, pd
import sys
sys.path.insert(0,str(R11))
from run import boot, raw

ENV = ["rv","volume","sell5","trend","spot"]
REF = ["DB","r10","B"]


def groups(a,c):
    g = {k:a[k] for k in REF}
    db = a.DB
    g["flat"] = db & (a.recovery<=0)
    g["up"] = db & (a.recovery>0)
    for i in (0,1):
        for j in (0,1):
            g[f"S{i}I{j}"] = db & ((a.score>c.score)==i) & ((a.ratio<=c.ratio)==j)
    for name in ENV:
        v = a.spot_recent if name=="spot" else a[name]
        cut = c[name] if name in c.index and pd.notna(c[name]) else 0
        g[name+"0"] = db & (v<=cut)
        g[name+"1"] = db & (v>cut)
        assert (g[name+"0"]|g[name+"1"]).equals(db)
    for d in (4,5,6):
        g[f"delay{d}"] = db
    assert len(g)==22
    return g


def match(a,sd):
    other = a[a.r10 & ~a.B]
    for t,r in a[a.DB].iterrows():
        diff = (other[SCALE]-r[SCALE].astype(float))/sd
        ok = (diff.abs().max(axis=1)<=.5)&(abs(other.index-t)>=np.timedelta64(15,"m"))
        if ok.any():
            dist = diff[ok].pow(2).sum(axis=1)
            u = dist.idxmin()
            yield dict(period=r.period,t=t,control=u,distance=np.sqrt(dist.min()),
                       y=np.sign(r.p13-r.p3),control_y=np.sign(other.at[u,"p13"]-other.at[u,"p3"]))


def interval(x):
    return np.isfinite(x).sum(),*np.nanquantile(x,[.025/19,1-.025/19])


def main():
    a0 = pd.read_csv(HERE/"pool.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")
    cuts = pd.read_csv(HERE/"thresholds.csv",index_col=0,float_precision="round_trip")
    edges = pd.read_csv(R10/"cuts.csv",float_precision="round_trip").edge
    old = pd.read_csv(R11/"summary.csv")
    rng = np.random.default_rng(12101)
    rows,months,logs,pairs,bins,paths,mech = [],[],[],[],[],[],[]
    for label,(start,end) in bt.PERIODS.items():
        a = a0[a0.period==label].copy()
        pairs.extend(match(a,cuts.sd.loc[SCALE]))
        a["band"] = np.searchsorted(edges,a.score,side="right")+1
        for (band,b),f in a.groupby(["band","B"]):
            bins.append(dict(period=label,band=band,B=b,n=len(f),score=f.score.mean(),
                             ended=f.ended.mean(),rate=(f.p13>f.p3).mean()))
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0].to_pydatetime()-pd.Timedelta(int(days[0].weekday()),unit="D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        masks = groups(a,cuts["median"])
        assert not (masks["S1I0"] & ~masks["flat"]).any()
        for rule,mask in masks.items():
            off = int(rule[-1]) if rule.startswith("delay") else 3
            key = dict(period=label,rule=rule,delay=off)
            f = a[mask].dropna(subset=[f"p{off}",f"p{off+10}"])
            log = bt.execute(f,"C1",off)
            logs.append(log[["entry","exit","result","action","equity"]].assign(**key))
            b = log[log.action=="trade"]
            m = bt.metrics(b)
            if rule in REF or off==5:
                ref = old[(old.period==label)&(old.delay==off)&(old.rule==(rule if off==3 else "DB"))].iloc[0]
                assert all(m[k]==ref[k] for k in ["n","win","loss","dd","pnl"])
            if rule=="DB":
                for source,h in [("signals",log),("trades",b)]:
                    for state,j in h.groupby("ended"):
                        early = j.p6>j.p3
                        mech.append(dict(period=label,source=source,ended=state,n=len(j),
                                         early_up=early.sum(),held=(early & (j.result>0)).sum(),
                                         late_up=(j.p13>j.p6).sum(),
                                         wins=(j.result>0).sum(),rate=raw(j),pnl=j.pnl.sum()))
                for i,j in [(3,k) for k in (4,5,6,8,13,14,15,16)]+[(k,j) for k in (4,5,6) for j in (13,k+10)]:
                    move = f[f"p{j}"]/f[f"p{i}"]-1
                    paths.append(dict(period=label,entry=i,exit=j,n=move.count(),
                                      win=(move>0).sum(),rate=(move>0).sum()/(move.abs()>0).sum(),
                                      median_bp=move.median()*10000))
            profit = []
            for month in days.to_period("M").unique():
                h = b[b.index.to_period("M")==month]
                months.append(dict(**key,month=str(month),**bt.metrics(h)))
                profit.append(h.pnl.sum())
            p = boot(b,monday,weights)
            if rule=="DB":
                base,rate = p,m["rate"]
            valid,lo,hi = interval(p)
            paired,dlo,dhi = interval(p-base)
            rows.append(dict(**key,**m,missing=int(mask.sum())-len(log),candidates=len(log),
                        raw=raw(log),raw_wins=(log.result>0).sum(),ended=f.ended.mean(),
                        score=f.score.mean(),coverage=len(log)/a.DB.sum(),per_day=len(b)/(days.weekday<5).sum(),
                        green=sum(x>0 for x in profit),without_best=sum(profit)-max(profit),
                        valid=valid,lo=lo,hi=hi,paired=paired,delta=m["rate"]-rate,dlo=dlo,dhi=dhi))
    df = pd.DataFrame(rows)
    mix,verdict = [],[]
    for name in ENV:
        g = df[df.rule.isin([name+"0",name+"1"])]
        train = g[g.period=="train"].set_index("rule")
        later = g[g.period!="train"].groupby("rule").candidates.sum()
        mix.append(dict(factor=name,train_share1=train.candidates.iloc[1]/train.candidates.sum(),
                        later_share1=later.iloc[1]/later.sum(),weighted=(train.raw*later).sum()/later.sum()))
    for rule,g in df[~df.rule.isin(REF)].groupby("rule"):
        tr,v,t = list(g.itertuples())
        enough = min(v.win+v.loss,t.win+t.loss)>=200
        stable = enough and g.rate.min()>5/9 and g.without_best.min()>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
        better = v.delta>0 and t.delta>0 and t.paired>=19000 and t.dlo>0
        verdict.append(dict(rule=rule,enough=enough,stable=stable,better=better))
    for name,data in dict(summary=rows,monthly=months,matched=pairs,bands=bins,
                          paths=paths,mechanism=mech,mix=mix,verdict=verdict).items():
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
