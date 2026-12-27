"""Independent accounts. All comparisons fixed before inspecting performance."""
from events23 import read,GROUPS,RULES, HERE,EX,DATES,MAIN,bt,np,pd,sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot


from matched18 import replay as simulate,N


from run22 import matched


def main():
    f = read()
    rng = np.random.default_rng(23101)
    random = np.random.default_rng(23102)
    rows,months,logs,controls = [],[],[],[]
    paths,bins = [],[]
    for period,(start,end) in DATES.items():
        a = f[f.valid&(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),10000).astype(float)

        for group in GROUPS:
            for tag in ["basic","space"]:
                for label,sub in a[a[group]].groupby(tag+"_bin"):
                    bins.append(dict(period=period,group=group,model=tag,bin=label,n=len(sub),
                        pred=sub[tag+"_pred"].mean(),actual=sub.net.mean(),rate=sub.stress.mean(),
                        mae=(sub.net-sub[tag+"_pred"]).abs().mean()))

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
                    lo=lo,hi=hi,valid=np.isfinite(p).sum(),
                    lower=np.nanquantile(p,.05/6) if np.isfinite(p).any() else np.nan,
                    ended3=g.loc[b.index,"end3"].mean(),ended5=g.loc[b.index,"end5"].mean(),
                    raw_end3=g.end3.mean(),raw_end5=g.end5.mean()))
                if (d,bp)==(5,2):
                    h = g.loc[b.index]
                    def move(i,j):
                        return 1e4*np.log(h[f"p{j}"]/h[f"p{i}"])
                    # Hold signal timestamps fixed when changing entry or settlement.
                    v0 = h.p13>h.p3
                    v1 = h.p13>h.p5
                    v2 = h.p15>h.p5
                    v3 = h.p15*.9998>h.p5
                    paths.append(dict(**cfg,n=len(h),wait=move(2,5).mean(),wait_median=move(2,5).median(),
                        entry_shift=move(3,5).mean(),expiry_shift=move(13,15).mean(),
                        gross=move(5,15).mean(),net=h.net.mean(),net_median=h.net.median(),
                        pred=h.space_pred.mean(),immediate=(h.p12*.9998>h.p2).sum(),
                        normal=v0.sum(),late_same_expiry=v1.sum(),late=v2.sum(),stress=v3.sum(),
                        entry_lost=(v0&~v1).sum(),entry_gained=(~v0&v1).sum(),
                        expiry_lost=(v1&~v2).sum(),expiry_gained=(~v1&v2).sum(),
                        bias_lost=(v2&~v3).sum()))
            return rows[-1],p


        for group in GROUPS:
            for rule in RULES:
                mask = a[group]&a[rule]
                result,_ = replay(group,rule,mask)
                if rule not in ["weak","combo"]:
                    continue
                parents = {"increment":a[group]&(a.eligible if rule=="weak" else a.weak)}
                if rule=="combo":
                    parents["overall"] = a[group]&a.eligible
                for kind,parent in parents.items():
                    g = a[parent]
                    pick = mask.loc[g.index]
                    assert pick.sum()==mask.sum()
                    row = dict(period=period,group=group,rule=rule,kind=kind,pool=len(g),
                               candidates=pick.sum(),n=result["n"],pnl=result["pnl"],rate=result["rate"])
                    if pick.any():
                        source,ok,locked = matched(g,pick,random)
                        n,r,y = simulate(source,ok,5,2)
                        assert n[-1]==result["n"] and y[-1]==result["pnl"]
                        row.update(locked=locked,rand_n=np.median(n[:-1]),rand_rate=np.nanmedian(r[:-1]),
                                   rand_pnl=np.median(y[:-1]),p=(1+(y[:-1]>=y[-1]).sum())/(N+1),
                                   p_rate=(1+(r[:-1]>=r[-1]).sum())/(N+1),
                                   overlap=np.mean(ok[ok[:,-1],:-1].sum(0)))
                    controls.append(row)
            print(period,group,flush=True)
    pd.DataFrame(paths).to_csv(HERE/"paths.csv",index=False)
    pd.DataFrame(bins).to_csv(HERE/"bins.csv",index=False)
    s = pd.DataFrame(rows)
    c = pd.DataFrame(controls)
    c.to_csv(HERE/"controls.csv",index=False)
    s.to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(months).to_csv(HERE/"monthly.csv",index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    checks = []
    for group in GROUPS:
        for rule in ["weak","combo"]:
            x = s[(s.group==group)&(s.rule==rule)&(s.period!="warm")]
            u = x[(x.delay==5)&(x.bp==2)]
            ctrl = c[(c.group==group)&(c.rule==rule)&(c.kind=="increment")].set_index("period")
            checks.append(dict(group=group,rule=rule,size=((u.win+u.loss)>=100).all(),
                above=(u.rate>5/9).all(),bound=(u.lower>5/9).all(),without_best=(u.without_best>0).all(),
                scenarios=(x.pnl>0).all(),matched=ctrl.loc["validation","pnl"]>ctrl.loc["validation","rand_pnl"]
                and ctrl.loc["test","p"]<.05/6))
    pd.DataFrame(checks).to_csv(HERE/"verdict.csv",index=False)


if __name__=="__main__":
    main()
