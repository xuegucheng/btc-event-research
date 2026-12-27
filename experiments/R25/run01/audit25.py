"""Fixed-list audit, calibration and pre-registered verdicts."""
from events25 import HERE,EX,read,RULES,PRIMARY,DATES,np,pd
from audit24 import tail


def main():
    f = read()
    ids = pd.read_csv(EX/"R24/run01/locked.csv",parse_dates=["t"],index_col="t").index
    b = f.loc[ids].loc["2025-01-01":]
    assert b.original.all() and len(b)==263 and b.stress.sum()==138
    assert b.strict.sum()==70 and b.loc[b.strict,"stress"].sum()==43
    b[["class4","stress","pr2","pr5","pr10","cover","gap"]+RULES].to_csv(HERE/"locked.csv")
    fixed,bins = [],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        a = f[(f.index>=start)&(f.index<end)]
        h = b[(b.index>=start)&(b.index<end)]
        n,w,d = len(h),int(h.stress.sum()),int(h.down2.sum())
        for rule in RULES:
            kept = h[h[rule]]
            m,j = len(kept),int(kept.stress.sum())
            drop = d-int(kept.down2.sum())
            extra = h[h[rule]&~h.strict]
            lost = h[~h[rule]&h.strict]
            fixed.append(dict(period=period,rule=rule,n=n,winners=w,falls=d,kept=m,win=j,
                missed=w-j,blocked=drop,other_loss_removed=n-m-(w-j)-drop,
                retention=j/w,fall_recall=drop/d,strict_win=h.loc[h.strict,"stress"].sum(),
                gained_win=extra.stress.sum(),gained_loss=len(extra)-extra.stress.sum(),
                lost_win=lost.stress.sum(),lost_loss=len(lost)-lost.stress.sum(),
                rate=j/m if m else np.nan,pnl=18*j-10*m,p_keep=tail(n,w,m,j),
                p_block=tail(n,d,n-m,drop)))
        for group in ["all","impact","original"]:
            x = a[a[group]]
            for bp in (2,5,10):
                for i,g in [(0,x),*x.groupby(f"q{bp}")]:
                    y = g[f"down{bp}"].astype(float)
                    def loss(p):
                        return -(y*np.log(p)+(1-y)*np.log1p(-p)).mean()
                    p = g[f"pr{bp}"].clip(1e-12,1-1e-12)
                    bins.append(dict(period=period,group=group,bp=bp,bin=i,n=len(g),
                                    pred=p.mean(),actual=y.mean(),rate=g.stress.mean(),
                                    logloss=loss(p),baseline=loss(g[f"prior{bp}"])))
    pd.DataFrame(bins).to_csv(HERE/"bins.csv",index=False)
    t = pd.DataFrame(fixed)
    t.to_csv(HERE/"fixed.csv",index=False)
    s = pd.read_csv(HERE/"summary.csv")
    c = pd.read_csv(HERE/"controls.csv")
    checks = []
    for rule in PRIMARY:
        x = s[s.rule==rule]
        u = x[(x.delay==5)&(x.bp==2)]
        ctrl = c[(c.rule==rule)&(c.kind=="increment")].set_index("period")
        v = t[t.rule==rule]
        target = int(rule.split("_")[1])/100
        row = dict(rule=rule,retained=((v.retention>=target)&(v.win>v.strict_win)).all(),
                selective=(v.fall_recall>1-v.retention).all(),size=((u.win+u.loss)>=100).all(),
                above=(u.rate>5/9).all(),bound=(u.lower>5/9).all(),without_best=(u.without_best>0).all(),
                scenarios=(x.pnl>0).all(),matched=ctrl.loc["validation","pnl"]>ctrl.loc["validation","rand_pnl"]
                and ctrl.loc["test","p"]<.05/6)
        row["passed"] = all(row.values())
        checks.append(row)
    pd.DataFrame(checks).to_csv(HERE/"verdict.csv",index=False)
    ledger = pd.read_csv(HERE/"ledger.csv.gz",index_col="t",parse_dates=True)
    trades = ledger[(ledger.action=="trade")&(ledger.delay==5)&(ledger.bp==2)]
    rng = np.random.default_rng(25103)
    daily,changes = [],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        days = pd.date_range(start,end,inclusive="left")
        weights = rng.multinomial(len(days),np.full(len(days),1/len(days)),10000)
        for rule,g in trades[trades.period==period].groupby("rule"):
            if rule in RULES:
                z = b[(b.index>=start)&(b.index<end)&b[rule]]
                for stamp in g.index.symmetric_difference(z.index):
                    changes.append(dict(period=period,rule=rule,t=stamp,added=stamp in g.index,
                                        win=f.loc[stamp,"stress"]))
            mat = pd.DataFrame(dict(win=(g.result>0).astype(int),n=(g.result!=0).astype(int),
                                pnl=g.result.map({1:8,-1:-10,0:0}),count=1))
            win,n,pnl,count = (weights@mat.groupby(g.index.normalize()).sum().reindex(days,fill_value=0).values).T
            lo,hi = np.quantile(win[n>0]/n[n>0],[.025,.975])
            x,y = np.quantile(pnl[count>0]/count[count>0],[.025,.975])
            daily.append(dict(period=period,rule=rule,lo=lo,hi=hi,avg_lo=x,avg_hi=y))
    pd.DataFrame(daily).to_csv(HERE/"daily.csv",index=False)
    pd.DataFrame(changes).to_csv(HERE/"changes.csv",index=False)


if __name__=="__main__":
    main()
