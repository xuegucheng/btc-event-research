"""Randomize decision schedules within causal market strata or selected times."""
from run28 import HERE,read,np,pd,DATES,PRIMARY,POOLS,simulate


def main():
    f = read()
    rng = np.random.default_rng(28102)
    rows = []
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        annual = f[(f.index>=start)&(f.index<end)]
        for pool in ["wide","new","relax","added","old"]:
            a = annual[annual[pool]|annual.strict]
            for rule in PRIMARY:
                observed = np.where(a.strict,3,np.where(a[rule]>=0,a[rule]+3,-1))
                for mode in ["matched","timing"]:
                    base = a[pool].values
                    if mode=="matched":
                        groups = [np.flatnonzero(base&(a.stratum.values==k)) for k in a.stratum.unique()]
                    else:
                        groups = [np.flatnonzero(base&(observed>=0))]
                    mat = np.tile(observed[:,None],(1,10001))
                    locked = 0
                    for ix in groups:
                        v = observed[ix]
                        if len(np.unique(v))<=1:
                            locked += (v>=0).sum()
                            continue
                        mat[ix,:-1] = v[np.argsort(rng.random((len(v),10000)),axis=0)]
                    assert ((mat>=0).sum(axis=0)==(observed>=0).sum()).all()
                    for group in ["merged","supp"]:
                        if group=="supp":
                            mat[a.strict.values] = -1
                        n,w,y = simulate(a,mat,2)
                        rows.append(dict(period=period,pool=pool,group=group,rule=rule,mode=mode,
                            triggers=(base&(observed>=0)).sum(),locked=locked,n=n[-1],pnl=y[-1],
                            rand_n=np.median(n[:-1]),median=np.median(y[:-1]),
                            p=(1+(y[:-1]>=y[-1]).sum())/10001))
            print(period,pool,flush=True)
    c = pd.DataFrame(rows)
    c.to_csv(HERE/"controls.csv",index=False)
    s = pd.read_csv(HERE/"summary.csv")
    h = s[(s.lag==3)&(s.bp==2)]
    actual = c.merge(h,on=["period","pool","group","rule"],suffixes=("_ref",""))
    assert len(actual)==len(c) and (actual.n_ref==actual.n).all() and (actual.pnl_ref==actual.pnl).all()
    checks = []
    for rule in PRIMARY:
        x = h[(h.pool=="wide")&(h.rule==rule)]
        b = x[x.group=="merged"]
        row = dict(rule=rule,above=(x[x.group=="supp"].rate>5/9).all(),
                   expanded=(h[(h.pool=="new")&(h.rule==rule)&(h.group=="supp")].rate>5/9).all(),
                   scenarios=(s[(s.pool=="wide")&(s.rule==rule)&(s.group=="supp")].pnl>0).all(),
                   size=((b.win+b.loss)>=100).all(),growth=((b.delta_n>0)&(b.delta>0)&(b.missed==0)).all(),
                   without_best=(b.without_best>0).all(),bound=(b.lower>5/9).all())
        for mode in ["matched","timing"]:
            v = c[(c.pool=="wide")&(c.group=="merged")&(c.rule==rule)&(c["mode"]==mode)].set_index("period")
            row[mode] = (mode=="timing" and rule=="no_dual") or (v.loc["validation","pnl"]>v.loc["validation","median"] and v.loc["test","p"]<.05/4)
        row["passed"] = all(row.values())
        checks.append(row)
    pd.DataFrame(checks).to_csv(HERE/"verdict.csv",index=False)


if __name__=="__main__":
    main()
