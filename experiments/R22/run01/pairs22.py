"""Exploratory overlap check. Exact strata and nearest non-selected alternatives."""
from events22 import HERE,read,DATES,np,pd,bt


def main():
    f = read()
    rng = np.random.default_rng(22103)
    rows,detail = [],[]
    for period,(lo,hi) in DATES.items():
        a = f[(f.index>=lo)&(f.index<hi)&f.Y]
        for mode in ["strict","nearest"]:
            # Keep calendar month and UTC session. Greedy smallest log-distance first.
            targets,others = a[a.high],a[~a.high]
            choices = []
            for t,x in targets.iterrows():
                mask = (others.index.month==t.month)&(others.index.hour//8==t.hour//8)
                for u,y in others[mask].iterrows():
                    if mode=="strict" and x.stratum!=y.stratum:
                        continue
                    dz,dv = abs(np.log(x.z/y.z)),abs(np.log(x.rv/y.rv))
                    choices.append((dz+dv,t,u,dz,dv))
            left,right = [],[]
            for _,t,u,dz,dv in sorted(choices):
                if t in left or u in right:
                    continue
                left.append(t)
                right.append(u)
                detail.append(dict(period=period,mode=mode,target=t,control=u,z_ratio=np.exp(dz),
                                   rv_ratio=np.exp(dv),target_win=a.loc[t,"stress"],control_win=a.loc[u,"stress"]))
            if not left:
                continue
            def acct(ids):
                b = a.loc[sorted(ids)].copy()
                b["p15"] *= .9998
                log = bt.execute(b,"C1",5)
                return bt.metrics(log[log.action=="trade"])
            x,y = acct(left),acct(right)
            delta = a.loc[left,"stress"].values-a.loc[right,"stress"].values
            # Descriptive paired wins, before account risk filters.
            flips = rng.choice([-1,1],size=(10000,len(left)))
            rows.append(dict(period=period,mode=mode,targets=len(targets),pairs=len(left),
                             target_n=x["n"],target_win=x["win"],control_n=y["n"],control_win=y["win"],
                             better=(delta>0).sum(),worse=(delta<0).sum(),
                             p=(1+((flips@delta)>=delta.sum()).sum())/10001))
    pd.DataFrame(rows).to_csv(HERE/"pairs.csv",index=False)
    pd.DataFrame(detail).to_csv(HERE/"matches.csv",index=False)


if __name__=="__main__":
    main()
