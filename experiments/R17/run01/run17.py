"""Compare independently risk-managed accounts and fixed-trade diagnostics."""
from predict17 import HERE,EX,TARGETS,DATES,bt,pd,np
import sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot


def rules(f,parent):
    base = f[parent]
    picks = {k:f["bin_"+k]==5 for k in TARGETS}
    out = {"base":base}
    out.update({k:v if parent=="F" else base&v for k,v in picks.items()})
    out["large"] = base&f.large
    out["flat"] = base&f.flat
    out["combo"] = out["bp2"]&f.large
    return out


def margin(h):
    r = 10000*(h.p13/h.p3-1)
    pos = r[r>0]
    losses = r[r<0]
    return dict(n=len(r),win=len(pos),loss=len(losses),rate=len(pos)/(len(pos)+len(losses)) if len(pos)+len(losses) else np.nan,
                median=r.median(),median_win=pos.median(),median_loss=losses.median(),
                **{f"win{k}":(pos<=k).sum() for k in [1,2,5]},
                **{f"loss{k}":(losses>=-k).sum() for k in [1,2,5]})


def bounds(x):
    return np.isfinite(x).sum(),*np.nanquantile(x,[.025/84,1-.025/84])


def main():
    f = pd.read_csv(HERE/"scores.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")
    f["C1"] = 1
    old = pd.read_csv(EX/"R16/run01/summary.csv")
    oldf = pd.read_csv(EX/"R13/run01/summary.csv")
    rng = np.random.default_rng(17101)
    rows,months,logs,margins,cal = [],[],[],[],[]
    for period,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for k in TARGETS:
            for band in range(6):
                h = a if not band else a[a["bin_"+k]==band]
                y = h[k]
                def loss(q):
                    return -(y*np.log(q)+(1-y)*np.log(1-q)).mean()
                cal.append(dict(period=period,model=k,band=band,n=len(h),forecast=h["prob_"+k].mean(),
                           actual=y.mean(),up=h.direct.mean(),logloss=loss(h["prob_"+k]),constant=loss(h["base_"+k])))
        for vol,h in a.groupby("vol"):
            margins.append(dict(period=period,parent="pool",rule="all",vol=vol,**margin(h)))
        for parent in "FYU":
            refs = {}
            for rule,pick in rules(a,parent).items():
                src = a.loc[pick,["C1","vol"]+[f"p{d}" for d in (3,4,5,6,13,14,15,16)]]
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
                            margins.append(dict(**key,vol=0,**margin(b)))
                            for vol,h in b.groupby("vol"):
                                margins.append(dict(**key,vol=vol,**margin(h)))
                            if rule=="base":
                                ref = (oldf[(oldf.period==period)&(oldf.rule=="A")] if parent=="F" else
                                    old[(old.period==period)&(old.rule==parent)&(old.delay==3)&
                                        (old.recent==100)&(old.prior==300)]).iloc[0]
                                assert all(m[k]==ref[k] for k in ["n","win","loss","pnl","dd"])
                        y = np.sign(fixed[xc]*(1-bp/10000)-fixed[ec])
                        lost = ((fixed.result>0)&(y<=0)).sum()
                        gained = ((fixed.result<=0)&(y>0)).sum()
                        monthly = b.pnl.groupby(b.index.to_period("M")).agg(n="size",pnl="sum",
                                     win=lambda s:(s>0).sum(),loss=lambda s:(s<0).sum())
                        monthly = monthly.reindex(days.to_period("M").unique(),fill_value=0)
                        for date,count,net,w,l in monthly.itertuples():
                            months.append(dict(**config,month=str(date),n=count,pnl=net,win=w,loss=l,tie=count-w-l))
                        stats = {}
                        if delay in (3,5) and bp in (0,2):
                            logs.append(log[["entry","exit","result","action","equity"]].assign(**config))
                            p = boot(b,monday,weights)
                            if rule=="base":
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
    verdict = []
    for (parent,rule),g in df[(df.rule!="base")&df.lo.notna()].groupby(["parent","rule"]):
        item = dict(parent=parent,rule=rule)
        for (d,bp),h in g.groupby(["delay","bp"]):
            _,v,t = h.itertuples()
            enough = min(v.win+v.loss,t.win+t.loss)>=200
            item[f"pass{d}_{bp}"] = enough and h.rate.min()>5/9 and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
            if d==5 and bp==2:
                item["better"] = v.delta>0 and t.paired>=19000 and t.dlo>0
        item["robust"] = all(item[f"pass{d}_{bp}"] for d in (3,5) for bp in (0,2))
        verdict.append(item)
    for name,data in dict(summary=rows,monthly=months,margins=margins,calibration=cal,verdict=verdict).items():
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
