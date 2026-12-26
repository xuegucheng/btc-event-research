"""Six scenarios per account. Diagnostics use future prices only after selection."""
from predict19 import HERE,EX,DATES,MAIN,RULES,bt,np,pd
sys_path = EX/"R11/run01"
import sys
sys.path.insert(0,str(sys_path))
from run import boot


def bounds(v):
    x = v[np.isfinite(v)]
    return (len(x),*np.quantile(x,[.025/180,1-.025/180])) if len(x) else (0,np.nan,np.nan)


def diagnostics(g):
    out = dict(n=len(g),default=g.y.mean(),stress=g.stress.mean(),
               spot_down=(g.spot_next.dropna()<0).mean(),spot_n=g.spot_next.count(),
               spot2_down=(g.spot2<0).mean(),perp2_up=(g.perp2>0).mean(),
               continued=(g.p13<g.p3).mean())
    for j in range(1,11):
        out[f"up{j}"] = (g["p"+str(3+j)]>g.p3).mean()
    start = g[g.p6>g.p3]
    out["held"] = start.y.mean()
    return out


def main():
    f = pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")
    f = f[f.valid]
    ref = pd.read_csv(EX/"R18/run01/summary.csv")
    rng = np.random.default_rng(19101)
    rows,months,logs,diag,cal = [],[],[],[],[]
    for period,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for k,target in [("direct","y"),("delay","stress")]:
            for band in range(6):
                h = a if not band else a[a["bin_"+k]==band]
                y = h[target]
                def loss(q):
                    return -(y*np.log(q)+(1-y)*np.log(1-q)).mean()
                cal.append(dict(period=period,model=k,band=band,n=len(h),forecast=h["prob_"+k].mean(),
                            actual=y.mean(),logloss=loss(h["prob_"+k]),prior=loss(h["original_"+k]),
                            constant=loss(h["base_"+k])))
        for parent in ["pool","Y","multi","late","direct","delay"]:
            model = parent in ["direct","delay"]
            orig = a[a[parent]]
            if not model:
                for field in ["state","discount","narrow","turn","buyers"]:
                    for value,h in orig.groupby(field):
                        diag.append(dict(period=period,parent=parent,field=field,value=value,**diagnostics(h)))
                for (state,discount),h in orig.groupby(["state","discount"]):
                    diag.append(dict(period=period,parent=parent,field="cross",value=f"{state}_{discount}",**diagnostics(h)))
            refs = {}
            for rule in ["base"]+(["extended"] if model else RULES):
                g = orig if rule=="base" else a[a["bin_"+parent]==5] if model else orig[orig[rule]]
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
                    if rule=="base" and parent in ["Y","multi","late"]:
                        name = "base" if parent=="Y" else parent
                        r = ref[(ref.period==period)&(ref.parent=="Y")&(ref.rule==name)&(ref.delay==d)&(ref.bp==bp)].iloc[0]
                        assert all(met[k]==r[k] for k in ["n","win","loss","pnl","dd"])
                    if (d,bp)==(3,0):
                        diag.append(dict(**key,field="trades",value=rule,**diagnostics(g.loc[b.index])))
                    monthly = b.pnl.groupby(b.index.to_period("M")).agg(n="size",pnl="sum",
                              win=lambda s:(s>0).sum(),loss=lambda s:(s<0).sum())
                    monthly = monthly.reindex(days.to_period("M").unique(),fill_value=0)
                    for date,count,net,w,l in monthly.itertuples():
                        months.append(dict(**cfg,month=str(date),n=count,pnl=net,win=w,loss=l,tie=count-w-l))
                    p = boot(b,monday,weights)
                    if rule=="base":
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
    for (parent,rule),g in df[df.rule!="base"].groupby(["parent","rule"]):
        item = dict(parent=parent,rule=rule)
        for (d,bp),h in g.groupby(["delay","bp"]):
            _,v,t = h.itertuples()
            enough = min(v.win+v.loss,t.win+t.loss)>=200
            item[f"pass{d}_{bp}"] = enough and (h.rate>5/9).all() and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
            if d==5 and bp==2:
                item["better"] = v.delta>0 and t.paired>=19000 and t.dlo>0
        item["robust"] = all(item[f"pass{d}_{bp}"] for d,bp in MAIN)
        verdict.append(item)
    for name,data in dict(summary=rows,monthly=months,diagnosis=diag,calibration=cal,verdict=verdict).items():
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
