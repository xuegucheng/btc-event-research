"""Random controls from matching candidates and from executed trades."""
from math import comb
from events20 import HERE,pd,np,bt,read,DATES,RULES
from matched18 import replay,N


def matched(a,pick,rng):
    group = a.index.month*100+a.vol.to_numpy()*10+a.depth.to_numpy()
    ok = np.zeros((len(a),N),bool)
    locked = 0
    for code in np.unique(group):
        ids = np.flatnonzero(group==code)
        n = int(pick.iloc[ids].sum())
        if not n:
            continue
        if n==len(ids):
            ok[ids] = True
            locked += n
        else:
            ranks = np.argpartition(rng.random((N,len(ids))),n-1,axis=1)[:,:n]
            ok[ids[ranks],np.arange(N)[:,None]] = True
        assert (ok[ids].sum(0)==n).all()
    assert (ok.sum(0)==pick.sum()).all()
    ix = ok.any(1)|pick.to_numpy()
    return a[ix],np.column_stack([ok[ix],pick.to_numpy()[ix]]),locked


def main():
    f = read()
    rng = np.random.default_rng(20102)
    rows = []
    for label,(start,end) in DATES.items():
        for parent in ["Y","pool"]:
            a = f[(f.index>=start)&(f.index<end)&f[parent]]
            log = bt.execute(a.assign(p15=a.p15*.9998),"C1",5)
            b = log[log.action=="trade"]
            w,l = int((b.result>0).sum()),int((b.result<0).sum())
            assert len(b)==w+l
            for rule in ["burst"]+RULES:
                pick = a[rule]
                row = dict(period=label,parent=parent,rule=rule,candidates=pick.sum(),source_win=w,source_loss=l)
                if pick.any():
                    g,mask,locked = matched(a,pick,rng)
                    n,r,y = replay(g,mask,5,2)
                    count = int(n[-1])
                    wins = int(round(r[-1]*count))
                    assert count<=w+l and 18*wins-10*count==y[-1]
                    exact = sum(comb(w,i)*comb(l,count-i) for i in range(wins,min(w,count)+1))/comb(w+l,count)
                    row.update(locked=locked,n=count,pnl=y[-1],win=wins,rate=r[-1],exact=exact,
                               rand_n=np.median(n[:-1]),rand_rate=np.median(r[:-1]),rand_pnl=np.median(y[:-1]),
                               p=(1+(y[:-1]>=y[-1]).sum())/(N+1))
                rows.append(row)
            print(label,parent,flush=True)
    res = pd.DataFrame(rows)
    res["beats"] = False
    for _,g in res.groupby(["parent","rule"]):
        _,v,t = g.itertuples()
        res.loc[g.index[-1],"beats"] = v.pnl>v.rand_pnl and t.p<.05/22
    res.to_csv(HERE/"controls.csv",index=False)


if __name__=="__main__":
    main()
