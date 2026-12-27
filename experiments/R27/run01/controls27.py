"""Permutation of complete triggers or timing alone. Primary stress adds 3 minutes."""
from run27 import HERE,read,simulate,pd,np,RULES,PRIMARY,DATES


def main():
    f = read()
    s = pd.read_csv(HERE/"summary.csv")
    rng = np.random.default_rng(27102)
    rows,counts = [],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        a = f[(f.index>=start)&(f.index<end)]
        for rule in RULES:
            obs = a[rule].to_numpy()
            for j in [-1,1,2,3]:
                sub = a[a.gap0&(a[rule]==j)]
                counts.append(dict(period=period,rule=rule,trigger=j,n=len(sub),
                                   fixed_win=(sub.p15*.9998>sub.p5).sum()))
            for mode in ["all","timing"]:
                idx = np.flatnonzero(a.gap0 if mode=="all" else obs>=0)
                shuffle = np.tile(obs[:,None],(1,10001))
                shuffle[idx,:-1] = obs[idx][np.argsort(rng.random((len(idx),10000)),axis=0)]
                assert (np.sort(shuffle[idx],axis=0)==np.sort(obs[idx])[:,None]).all()
                for lag in [0,1,2,3]:
                    offset = np.where(shuffle>=0,shuffle+lag,-1)
                    for group in ["supp","merged"]:
                        if group=="merged":
                            offset[a.strict.to_numpy()] = 3
                        n,w,y = simulate(a,offset,2)
                        r = s.query("period==@period and rule==@rule and group==@group and lag==@lag and bp==2").iloc[0]
                        assert (n[-1],w[-1],y[-1])==(r.n,r.win,r.pnl)
                        rows.append(dict(period=period,rule=rule,mode=mode,lag=lag,group=group,n=n[-1],
                                         pnl=y[-1],median=np.median(y[:-1]),p=(1+(y[:-1]>=y[-1]).sum())/len(y)))
    c = pd.DataFrame(rows)
    c.to_csv(HERE/"controls.csv",index=False)
    pd.DataFrame(counts).to_csv(HERE/"triggers.csv",index=False)
    checks = []
    for k in PRIMARY:
        x = s[s.rule==k]
        u = x[(x.lag==3)&(x.bp==2)]
        b = u[u.group=="merged"]
        row = dict(rule=k,above=(u[u.group=="supp"].rate>5/9).all(),size=((b.win+b.loss)>=100).all(),
                   growth=((b.delta_n>0)&(b.delta>0)&(b.missed==0)).all(),without_best=(b.without_best>0).all(),
                   bound=(b.lower>5/9).all(),scenarios=(x.pnl>0).all())
        for mode in ["all","timing"]:
            z = c[(c.rule==k)&(c.lag==3)&(c.group=="merged")&(c["mode"]==mode)].set_index("period")
            row[mode] = z.loc["validation","pnl"]>z.loc["validation","median"] and z.loc["test","p"]<.05/4
        row["passed"] = all(row.values())
        checks.append(row)
    pd.DataFrame(checks).to_csv(HERE/"verdict.csv",index=False)


if __name__=="__main__":
    main()
