"""Paired daily bootstrap, retained core trades and frozen set crosswalk."""
from events26 import HERE,read,np,pd,DATES,RULES


def main():
    a = read()
    logs = pd.read_csv(HERE/"ledger.csv.gz",index_col="t",parse_dates=True)
    h = logs[(logs.delay==5)&(logs.bp==2)&(logs.action=="trade")].copy()
    h["pnl"] = h.result.map({-1:-10,0:0,1:8})
    rng = np.random.default_rng(26103)
    daily,changes,overlap = [],[],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        x = h[h.period==period]
        pool = a[(a.index>=start)&(a.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        weights = rng.multinomial(len(days),np.full(len(days),1/len(days)),10000)
        def sample(b):
            mat = pd.DataFrame(dict(win=(b.result>0).astype(int),n=(b.result!=0).astype(int),
                                     pnl=b.pnl,count=1))
            return (weights@mat.groupby(b.index.normalize()).sum().reindex(days,fill_value=0).values).T
        core = x[x.group=="core"]
        w0,n0,p0,_ = sample(core)
        def bounds(v):
            return np.nanquantile(v,[.025,.975])
        for (group,rule),b in x.groupby(["group","rule"]):
            w,n,p,count = sample(b)
            rate = w/np.where(n>0,n,np.nan)
            lo,hi = bounds(rate)
            al,ah = bounds(p/np.where(count>0,count,np.nan))
            dl,dh = bounds(p-p0)
            rl,rh = bounds(rate-w0/np.where(n0>0,n0,np.nan))
            daily.append(dict(period=period,group=group,rule=rule,lo=lo,hi=hi,avg_lo=al,avg_hi=ah,
                pnl_delta_lo=dl,pnl_delta_hi=dh,rate_delta_lo=rl,rate_delta_hi=rh))
            if group=="supp":
                fixed = pool[pool.fixed&pool[rule]]
                for t in fixed.index.symmetric_difference(b.index):
                    changes.append(dict(period=period,rule=rule,t=t,added=t in b.index,win=pool.loc[t,"stress"]))
        for i,k in enumerate(RULES):
            for j in RULES[i+1:]:
                overlap.append(dict(period=period,left=k,right=j,common=(pool[k]&pool[j]).sum(),
                                    different=(pool[k]^pool[j]).sum()))
    for name,data in [("daily",daily),("crosswalk",changes),("overlap",overlap)]:
        pd.DataFrame(data).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    main()
