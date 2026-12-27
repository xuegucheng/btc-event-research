"""Diagnostic comparisons on identical selected events, before risk constraints."""
from run28 import HERE,read,pd,np,bt,DATES,POOLS,RULES,simulate


def main():
    f = read()
    rng = np.random.default_rng(28104)
    rows,random = [],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        annual = f[(f.index>=start)&(f.index<end)]
        for pool in POOLS:
            a = annual[annual[pool]]
            p = a[[f"p{i}" for i in range(2,19)]].values
            for rule in RULES:
                j = a[rule].values
                i = np.flatnonzero(j>=0)
                if not len(i):
                    continue
                j = j[i]
                def wins(d):
                    return p[i,d+10]*.9998>p[i,d]
                rows.append(dict(period=period,pool=pool,rule=rule,n=len(i),wait=j.mean(),
                            trigger_draw_bp=(1e4*(1-p[i,j]/p[i,0])).mean(),
                            fill_draw_bp=(1e4*(1-p[i,j+3]/p[i,0])).mean(),
                            instant=wins(j).sum(),delay=wins(j+3).sum(),
                            fixed3=wins(3).sum(),fixed6=wins(6).sum(),
                            gained=(wins(j+3)&~wins(3)).sum(),lost=(~wins(j+3)&wins(3)).sum()))
            if pool not in ["added","relax","old"]:
                continue
            for rule in ["dip10","no_dual5","no_dual"]:
                obs = np.where(a[rule]>=0,a[rule]+3,-1)
                for mode in ["month","matched","timing"]:
                    mat = np.tile(obs[:,None],(1,10001))
                    strata = a.index.month if mode=="month" else a.stratum
                    groups = [np.flatnonzero(obs>=0)] if mode=="timing" else [
                        np.flatnonzero(strata==k) for k in np.unique(strata)]
                    locked = 0
                    for ix in groups:
                        v = obs[ix]
                        if len(np.unique(v))<=1:
                            locked += (v>=0).sum()
                            continue
                        mat[ix,:-1] = v[np.argsort(rng.random((len(v),10000)),axis=0)]
                    n,w,y = simulate(a,mat,2)
                    random.append(dict(period=period,pool=pool,rule=rule,mode=mode,locked=locked,
                                n=n[-1],pnl=y[-1],median=np.median(y[:-1]),p=(1+(y[:-1]>=y[-1]).sum())/10001))
    pd.DataFrame(rows).to_csv(HERE/"comparison.csv",index=False)
    pd.DataFrame(random).to_csv(HERE/"supplement.csv",index=False)


if __name__=="__main__":
    main()
