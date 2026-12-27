"""Supplemental selection audit: local rolling cutoffs and strict probability gate."""
from events24 import HERE,read,bt,pd,np,DATES,MODELS,pick
from run24 import matched,simulate,N
from audit24 import tail


def main():
    f = read()
    a = f[f.original].copy()
    locked = pd.read_csv(HERE/"locked.csv",index_col="t",parse_dates=True)
    rng = np.random.default_rng(24103)
    for month,g in a.loc["2025":].groupby(pd.Grouper(freq="MS")):
        hist = a[a.index<month]
        for tag in MODELS:
            a.loc[g.index,"local_"+tag] = (g[tag+"_score"]>=hist[tag+"_score"].quantile(.2)).astype(int)
    rows,changes = [],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        h = a[(a.index>=start)&(a.index<end)]
        ids = locked.index[(locked.index>=start)&(locked.index<end)]
        for tag in ["absolute","c2","four","safe","local_c2","local_four","local_safe","local_mean","local_up"]:
            mask = h[tag]==1 if tag.startswith("local") else pick(h,"original",tag)
            fixed = h.loc[ids]
            kept = fixed[mask.loc[ids]]
            source,ok,locked_n = matched(h,mask,rng)
            n,r,y = simulate(source,ok,5,2)
            g = h[mask].copy()
            g["p15"] *= .9998
            log = bt.execute(g,"C1",5)
            b = log[log.action=="trade"]
            assert (len(b),b.pnl.sum())==(n[-1],y[-1])
            for stamp in b.index.symmetric_difference(kept.index):
                changes.append(dict(period=period,rule=tag,t=stamp,added=stamp in b.index,
                                    win=h.loc[stamp,"stress"]))
            rows.append(dict(period=period,rule=tag,original=len(ids),kept=len(kept),wins=kept.stress.sum(),
                        blocked=(fixed.class4=="micro").sum()-(kept.class4=="micro").sum(),
                        missed=fixed.stress.sum()-kept.stress.sum(),
                        random_keep=tail(len(ids),int(fixed.stress.sum()),len(kept),int(kept.stress.sum())),
                        candidates=mask.sum(),locked=locked_n,n=n[-1],rate=r[-1],pnl=y[-1],
                        median=np.median(y[:-1]),p=(1+(y[:-1]>=y[-1]).sum())/(N+1)))
    pd.DataFrame(rows).to_csv(HERE/"supplement.csv",index=False)
    pd.DataFrame(changes).to_csv(HERE/"changes.csv",index=False)
    ledger = pd.read_csv(HERE/"ledger.csv.gz",index_col="t",parse_dates=True)
    trades = ledger[(ledger.action=="trade")&(ledger.delay==5)&(ledger.bp==2)]
    daily = []
    for period,(start,end) in DATES.items():
        days = pd.date_range(start,end,inclusive="left")
        weights = rng.multinomial(len(days),np.full(len(days),1/len(days)),10000)
        for (group,rule),b in trades[trades.period==period].groupby(["group","rule"]):
            mat = pd.DataFrame(dict(win=(b.result>0).astype(int),n=(b.result!=0).astype(int),
                                pnl=b.result.map({1:8,-1:-10,0:0}),count=1))
            win,n,pnl,count = (weights@mat.groupby(b.index.normalize()).sum().reindex(days,fill_value=0).values).T
            lo,hi = np.quantile(win[n>0]/n[n>0],[.025,.975])
            x,y = np.quantile(pnl[count>0]/count[count>0],[.025,.975])
            daily.append(dict(period=period,group=group,rule=rule,lo=lo,hi=hi,avg_lo=x,avg_hi=y))
    pd.DataFrame(daily).to_csv(HERE/"daily.csv",index=False)


if __name__=="__main__":
    main()
