"""Replay R18 accounts using R17 execution conventions."""
from predict18 import HERE,EX,MODELS,MAIN,DATES,bt,pd,np,read,picks
import sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot


def bounds(x):
    return np.isfinite(x).sum(),*np.nanquantile(x,[.025/90,1-.025/90])


def main():
    f = read()
    old = pd.read_csv(EX/"R17/run01/summary.csv")
    rows,months,logs,joint,cal = [],[],[],[],[]
    rng = np.random.default_rng(18101)
    for period,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for k in MODELS:
            for band in range(6):
                h = a if not band else a[a["bin_"+k]==band]
                y = h[k]
                def loss(q):
                    return -(y*np.log(q)+(1-y)*np.log(1-q)).mean()
                cal.append(dict(period=period,model=k,band=band,n=len(h),forecast=h["prob_"+k].mean(),
                           actual=y.mean(),up=(h.p13>h.p3).mean(),logloss=loss(h["prob_"+k]),constant=loss(h["base_"+k])))
        for parent in "FYU":
            refs = {}
            for rule in ["bp5","base","high"]+MODELS:
                pick = picks(a,parent,rule)
                src = a[pick]
                key = dict(period=period,parent=parent,rule=rule)
                for delay in (3,4,5,6):
                    for bp in (0,1,2,5):
                        config = dict(**key,delay=delay,bp=bp)
                        ec,xc = f"p{delay}",f"p{delay+10}"
                        g = src.dropna(subset=[ec,xc]).copy()
                        g[xc] *= 1-bp/10000
                        log = bt.execute(g,"C1",delay)
                        b = log[log.action=="trade"]
                        m = bt.metrics(b)
                        if delay==3 and bp==0:
                            fixed = b
                            for case,h in [("signals",src),("trades",b)]:
                                joint.append(dict(**key,case=case,n=len(h),all_win=int(h.strict.sum()),
                                    rate=h.strict.mean(),multi=h.multi.mean(),average=h.average.mean(),
                                    high=(h.vol==3).mean()))
                        if rule in ["base","bp5"]:
                            ref = old[(old.period==period)&(old.parent==parent)&(old.rule==rule)&
                                      (old.delay==delay)&(old.bp==bp)].iloc[0]
                            assert all(m[j]==ref[j] for j in ["n","win","loss","pnl","dd"])
                        y = np.sign(fixed[xc]*(1-bp/10000)-fixed[ec])
                        lost = ((fixed.result>0)&(y<=0)).sum()
                        gained = ((fixed.result<=0)&(y>0)).sum()
                        monthly = b.pnl.groupby(b.index.to_period("M")).agg(n="size",pnl="sum",
                                     win=lambda s:(s>0).sum(),loss=lambda s:(s<0).sum())
                        monthly = monthly.reindex(days.to_period("M").unique(),fill_value=0)
                        for date,count,net,w,l in monthly.itertuples():
                            months.append(dict(**config,month=str(date),n=count,pnl=net,win=w,loss=l,tie=count-w-l))
                        stats = {}
                        if (delay,bp) in MAIN:
                            logs.append(log[["entry","exit","result","action","equity"]].assign(**config))
                            p = boot(b,monday,weights)
                            if rule=="bp5":
                                refs[delay,bp] = p,m["rate"]
                            base,rate = refs[delay,bp]
                            valid,lo,hi = bounds(p)
                            paired,dlo,dhi = bounds(p-base)
                            stats = dict(valid=valid,lo=lo,hi=hi,paired=paired,delta=m["rate"]-rate,dlo=dlo,dhi=dhi)
                        rows.append(dict(**config,**m,**stats,green=(monthly.pnl>0).sum(),
                            without_best=m["pnl"]-monthly.pnl.max(),candidates=len(log),missing=len(src)-len(log),
                            coverage=len(log)/len(a),per_day=len(b)/(days.weekday<5).sum(),
                            fixed_n=len(fixed),fixed_win=(y>0).sum(),lost=lost,gained=gained,
                            flip=lost/(fixed.result>0).sum(),fixed_pnl=y.map({1:8,-1:-10,0:0}).sum()))
        print(period,flush=True)
    df = pd.DataFrame(rows)
    rand = pd.read_csv(HERE/"matched.csv")
    verdict = []
    for (parent,rule),g in df[~df.rule.isin(["base","bp5"])&df.lo.notna()].groupby(["parent","rule"]):
        item = dict(parent=parent,rule=rule)
        for (d,bp),h in g.groupby(["delay","bp"]):
            _,v,t = h.itertuples()
            enough = min(v.win+v.loss,t.win+t.loss)>=200
            item[f"pass{d}_{bp}"] = enough and h.rate.min()>5/9 and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
            if d==5 and bp==2:
                item["better"] = v.delta>0 and t.paired>=19000 and t.dlo>0
                if rule in MODELS:
                    q = rand[(rand.parent==parent)&(rand.rule==rule)&(rand.delay==5)&(rand.bp==2)].set_index("period")
                    item["beats_random"] = v.pnl>q.at["validation","rand_pnl"] and q.at["test","p"]<.05/12
        item["robust"] = all(item[f"pass{d}_{bp}"] for d,bp in MAIN)
        verdict.append(item)
    for name,data in dict(summary=rows,monthly=months,joint=joint,calibration=cal,verdict=verdict).items():
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
