"""Independent accounts. All comparisons fixed before inspecting performance."""
from events21 import HERE,EX,DATES,MAIN,bt,np,pd,sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot


def main():
    f = pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")
    rng = np.random.default_rng(21101)
    rows,months,logs,steps = [],[],[],[]
    for period,(start,end) in DATES.items():
        a = f[f.valid&(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),5000).astype(float)

        def replay(group,rule,mask,scenarios=MAIN):
            g = a[mask]
            for d,bp in scenarios:
                cfg = dict(period=period,group=group,rule=rule,delay=d,bp=bp)
                src = g[["C1",f"p{d}",f"p{d+10}"]].copy()
                src[f"p{d+10}"] *= 1-bp/10000
                log = bt.execute(src,"C1",d)
                b = log[log.action=="trade"]
                logs.append(log[["entry","exit","result","action","equity"]].assign(**cfg))
                met = bt.metrics(b)
                monthly = b.pnl.groupby(b.index.to_period("M")).agg(n="size",pnl="sum",
                            win=lambda s:(s>0).sum(),loss=lambda s:(s<0).sum())
                monthly = monthly.reindex(days.to_period("M").unique(),fill_value=0)
                for date,count,net,w,l in monthly.itertuples():
                    months.append(dict(**cfg,month=str(date),n=count,pnl=net,win=w,loss=l,tie=count-w-l,
                                       rate=w/(w+l) if w+l else np.nan))
                p = boot(b,monday,weights)
                lo,hi = np.nanquantile(p,[.025,.975]) if np.isfinite(p).any() else (np.nan,np.nan)
                rows.append(dict(**cfg,**met,candidates=len(g),coverage=len(g)/len(a),
                    per_weekday=len(b)/(days.weekday<5).sum(),raw=(log.result[log.result!=0]>0).mean(),
                    green=(monthly.pnl>0).sum(),empty=(monthly.n==0).sum(),without_best=met["pnl"]-monthly.pnl.max(),
                    lo=lo,hi=hi,valid=np.isfinite(p).sum()))
            return rows[-1],p

        for group,mask,y in [
            ("z2",a.orig,a.old),("z175",a.z>=1.75,a.old),("z15",a.z>=1.5,a.old),
            ("low",a.z<1.75,a.old),("mid",~a.orig&(a.z>=1.75),a.old),("new",~a.orig,a.old),
            ("refit",a.z>=1.5,a.wide),("refit_new",~a.orig,a.wide)]:
            replay(group,"Y",mask&y)
            for k in ["avoid","burst","drop","fade","spot_ok"]:
                replay(group,k,mask&y&a[k])
        for k,col in [("burst","sell"),("drop","price")]:
            parts = dict(state=a.old_state,pressure=a.old_pressure==1,joint=a.old_joint==1,
                         avoid=a.avoid,concentration=a[col])
            for omit in parts:
                replay("omit_"+omit,k,np.logical_and.reduce([v for name,v in parts.items() if name!=omit]))
        for group,mask in [("pool",a.valid),("clean",a.avoid),("filtered",a.old&a.avoid),
                           ("added",a.old&a.avoid&~a.orig)]:
            for k in ["sell","price"]:
                out = [replay(group,k+str(i),mask&(a[k+"_bin"]==i),[(5,2)]) for i in range(1,6)]
                diff = out[-1][1]-out[0][1]
                bounds = np.nanquantile(diff,[.025,.975]) if np.isfinite(diff).any() else (np.nan,np.nan)
                for metric in ["raw","rate"]:
                    v = np.array([r[metric] for r,p in out])
                    steps.append(dict(period=period,group=group,feature=k,metric=metric,
                        **dict(zip(["q1","q2","q3","q4","q5"],v)),up=(np.diff(v)>0).sum(),
                        spread=v[-1]-v[0],lo=bounds[0] if metric=="rate" else np.nan,
                        hi=bounds[1] if metric=="rate" else np.nan))
    s = pd.DataFrame(rows)
    s.to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(steps).to_csv(HERE/"gradient.csv",index=False)
    pd.DataFrame(months).to_csv(HERE/"monthly.csv",index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    checks = []
    for k in ["burst","drop"]:
        x = s[(s.rule==k)&(s.period!="warm")]
        h = x[(x.delay==5)&(x.bp==2)]
        u = h[h.group=="z15"]
        checks.append(dict(rule=k,size=((u.win+u.loss)>=100).all(),above=(u.rate>5/9).all(),
            bound=(u.lo>5/9).all(),added=(h[h.group=="new"].pnl>0).all(),
            scenarios=(x[x.group=="z15"].pnl>0).all()))
    pd.DataFrame(checks).to_csv(HERE/"verdict.csv",index=False)


if __name__=="__main__":
    main()
