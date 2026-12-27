"""Independent accounts. All comparisons fixed before inspecting performance."""
from events26 import PRIMARY,read,RULES,HERE,EX,DATES,MAIN,bt,np,pd,sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot


from matched18 import replay as simulate,N


from run22 import matched


def main():
    f = read()
    rng = np.random.default_rng(26101)
    random = np.random.default_rng(26102)
    rows,months,logs,controls = [],[],[],[]
    changes = []
    counts = pd.read_csv(EX/"R25/run01/events.csv.gz",usecols=["t"],parse_dates=["t"])
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        a = f[f.valid&(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),10000).astype(float)

        total = counts.t.between(start,end,inclusive="left").sum()
        core = {}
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
                main = b.index.intersection(a[a.strict].index)
                added = b.loc[b.index.difference(main)]
                if group=="core":
                    core[d,bp] = b
                ref = core[d,bp]
                if group=="merged":
                    for stamp in main.symmetric_difference(ref.index):
                        changes.append(dict(**cfg,t=stamp,gained=stamp in main,win=a.loc[stamp,f"p{d+10}"]*(1-bp/10000)>a.loc[stamp,f"p{d}"]))
                missed = ref.loc[ref.index.difference(main)] if group=="merged" else ref.iloc[:0]
                monthly = b.pnl.groupby(b.index.to_period("M")).agg(n="size",pnl="sum",
                            win=lambda s:(s>0).sum(),loss=lambda s:(s<0).sum())
                monthly = monthly.reindex(days.to_period("M").unique(),fill_value=0)
                for date,count,net,w,l in monthly.itertuples():
                    months.append(dict(**cfg,month=str(date),n=count,pnl=net,win=w,loss=l,tie=count-w-l,
                                       rate=w/(w+l) if w+l else np.nan))
                p = boot(b,monday,weights)
                lo,hi = np.nanquantile(p,[.025,.975]) if np.isfinite(p).any() else (np.nan,np.nan)
                rows.append(dict(**cfg,**met,candidates=len(g),coverage=len(g)/total,
                    missed=len(missed),missed_win=(missed.result>0).sum(),extra_n=len(added),
                    extra_win=(added.result>0).sum(),extra_pnl=added.pnl.sum(),
                    gained=len(main.difference(ref.index)),delta_n=len(b)-len(ref),delta=met["pnl"]-ref.pnl.sum(),
                    per_weekday=len(b)/(days.weekday<5).sum(),raw=(log.result[log.result!=0]>0).mean(),
                    green=(monthly.pnl>0).sum(),empty=(monthly.n==0).sum(),without_best=met["pnl"]-monthly.pnl.max(),
                    lo=lo,hi=hi,valid=np.isfinite(p).sum(),
                    lower=np.nanquantile(p,.05/4) if np.isfinite(p).any() else np.nan,
                    down=g.loc[b.index,"down2"].sum(),micro=(g.loc[b.index,"class4"]=="micro").sum()))
            return rows[-1],p



        replay("core","strict",a.strict)
        replay("risk","reject",a.reject)
        for rule in RULES:
            results = {}
            for group,mask in [("supp",a[rule]),("merged",a.strict|a[rule])]:
                results[group],_ = replay(group,rule,mask)
            if not a[rule].any():
                continue
            for kind in ["matched","month"]:
                g = a[a.extra].copy()
                if kind=="month":
                    g["stratum"] = g.index.month
                src,ok,locked = matched(g,g[rule],random)
                for group in ["supp","merged"]:
                    if group=="merged":
                        union = pd.concat([src,a[a.strict]]).sort_index()
                        mask = np.ones((len(union),N+1),bool)
                        mask[union.index.get_indexer(src.index)] = ok
                    else:
                        union,mask = src,ok
                    n,r,y = simulate(union,mask,5,2)
                    result = results[group]
                    assert n[-1]==result["n"] and y[-1]==result["pnl"]
                    controls.append(dict(period=period,rule=rule,group=group,kind=kind,
                        candidates=a[rule].sum(),locked=locked,n=n[-1],pnl=y[-1],rate=r[-1],
                        rand_n=np.median(n[:-1]),rand_rate=np.nanmedian(r[:-1]),
                        rand_pnl=np.median(y[:-1]),p=(1+(y[:-1]>=y[-1]).sum())/(N+1)))
        print(period,flush=True)
    s = pd.DataFrame(rows)
    c = pd.DataFrame(controls)
    c.to_csv(HERE/"controls.csv",index=False)
    s.to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(months).to_csv(HERE/"monthly.csv",index=False)
    pd.DataFrame(changes,columns="period group rule delay bp t gained win".split()).to_csv(HERE/"changes.csv",index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    stress = s[(s.delay==5)&(s.bp==2)]
    ref = stress[stress.group=="core"].set_index("period")
    checks = []
    for rule in PRIMARY:
        x = s[(s.group=="merged")&(s.rule==rule)]
        u = x[(x.delay==5)&(x.bp==2)].set_index("period")
        b = stress[(stress.group=="supp")&(stress.rule==rule)]
        ctrl = c[(c.group=="merged")&(c.rule==rule)&(c.kind=="matched")].set_index("period")
        row = dict(rule=rule,standalone=(b.rate>5/9).all(),growth=((u.delta_n>0)&(u.delta>0)).all(),
                   preserve=((u.missed==0)&(u.rate>=ref.rate)).all(),size=((u.win+u.loss)>=100).all(),
                   lower=(u.lower>5/9).all(),without_best=(u.without_best>0).all(),scenarios=(x.pnl>0).all(),
                   matched=len(ctrl)==2 and ctrl.loc["validation","pnl"]>ctrl.loc["validation","rand_pnl"]
                   and ctrl.loc["test","p"]<.05/4)
        row["passed"] = all(row.values())
        checks.append(row)
    pd.DataFrame(checks).to_csv(HERE/"verdict.csv",index=False)


if __name__=="__main__":
    main()
