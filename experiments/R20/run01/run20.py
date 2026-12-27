"""R20 closed-minute filters. Repeat R19 risk replay under all six scenarios."""
from events20 import HERE,EX,DATES,MAIN,RULES,bt,np,pd,read
import sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot


def bounds(v):
    x = v[np.isfinite(v)]
    return (len(x),*np.quantile(x,[.025/20,1-.025/20])) if len(x) else (0,np.nan,np.nan)


def diagnostics(g):
    return dict(n=len(g),default=g.y.mean(),stress=g.stress.mean(),ended=g.ended.mean(),
                spot_down=(g.spot_next.dropna()<0).mean(),spot_n=g.spot_next.count())


def main():
    f = read()
    ref = pd.read_csv(EX/"R19/run01/summary.csv")
    rng = np.random.default_rng(20101)
    rows,months,logs,diag = [],[],[],[]
    for period,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for parent in ["pool","Y"]:
            orig = a[a[parent]]
            for field,g in [("cell",orig[orig.avoid]),("path",orig[orig.narrow]),("second",orig[orig.burst])]:
                for value,h in g.groupby(field):
                    diag.append(dict(period=period,parent=parent,field=field,value=value,**diagnostics(h)))
            refs = {}
            for rule in ["base","burst"]+RULES:
                g = orig[orig[rule]]
                key = dict(period=period,parent=parent,rule=rule)
                diag.append(dict(**key,field="raw",value=rule,**diagnostics(g)))
                for d,bp in MAIN:
                    cfg = dict(**key,delay=d,bp=bp)
                    src = g[["C1",f"p{d}",f"p{d+10}"]].copy()
                    src[f"p{d+10}"] *= 1-bp/10000
                    log = bt.execute(src,"C1",d)
                    b = log[log.action=="trade"]
                    logs.append(log[["entry","exit","result","action","equity"]].assign(**cfg))
                    met = bt.metrics(b)
                    if rule in ["base","burst"]:
                        r = ref[(ref.period==period)&(ref.parent==parent)&(ref.rule==rule)&(ref.delay==d)&(ref.bp==bp)].iloc[0]
                        assert all(met[k]==r[k] for k in ["n","win","loss","pnl","dd"])
                    if (d,bp)==(3,0):
                        diag.append(dict(**key,field="trades",value=rule,**diagnostics(g.loc[b.index])))
                    monthly = b.pnl.groupby(b.index.to_period("M")).agg(n="size",pnl="sum",
                              win=lambda s:(s>0).sum(),loss=lambda s:(s<0).sum())
                    monthly = monthly.reindex(days.to_period("M").unique(),fill_value=0)
                    for date,count,net,w,l in monthly.itertuples():
                        months.append(dict(**cfg,month=str(date),n=count,pnl=net,win=w,loss=l,tie=count-w-l))
                    p = boot(b,monday,weights)
                    if rule in ["base","burst"]:
                        refs[d,bp] = p,met["rate"]
                    base,rate = refs[d,bp]
                    valid,lo,hi = bounds(p)
                    paired,dlo,dhi = bounds(p-base)
                    rows.append(dict(**cfg,**met,candidates=len(g),coverage=len(g)/len(a),
                        raw=(log.result[log.result!=0]>0).mean(),green=(monthly.pnl>0).sum(),
                        without_best=met["pnl"]-monthly.pnl.max(),per_day=len(b)/(days.weekday<5).sum(),
                        valid=valid,lo=lo,hi=hi,paired=paired,delta=met["rate"]-rate,dlo=dlo,dhi=dhi))
        print(period,flush=True)
    df = pd.DataFrame(rows)
    verdict = []
    for (parent,rule),g in df[df.rule.isin(RULES)].groupby(["parent","rule"]):
        item = dict(parent=parent,rule=rule)
        for (d,bp),h in g.groupby(["delay","bp"]):
            _,v,t = h.itertuples()
            enough = min(v.win+v.loss,t.win+t.loss)>=200
            item[f"pass{d}_{bp}"] = enough and (h.rate>5/9).all() and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
            if d==5 and bp==2:
                item["better"] = v.delta>0 and t.paired>=19000 and t.dlo>0
        item["primary"] = item["pass5_2"]
        item["robust"] = all(item[f"pass{d}_{bp}"] for d,bp in MAIN)
        verdict.append(item)
    for name,data in dict(summary=rows,monthly=months,diagnosis=diag,verdict=verdict).items():
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
