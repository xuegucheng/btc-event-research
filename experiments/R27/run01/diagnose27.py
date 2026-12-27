"""Exploratory after-the-fact checks. The absence of a trigger is known only at wait 3."""
from run27 import HERE,read,simulate,pd,np,DATES,bt
from audit24 import tail


def main():
    f = read()
    rows,flips = [],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        a = f[(f.index>=start)&(f.index<end)]
        for signal in ["dual","fade","turn","repair"]:
            for hit in (True,False):
                selected = a.gap0&((a[signal]>0)==hit)
                g = a[selected]
                for lag in range(4):
                    for merged in [False,True]:
                        wait = np.where(selected,3+lag,np.where(a.strict&merged,3,-1))
                        log = simulate(a,wait,2,True)
                        b = log[log.action=="trade"]
                        candidates = a[a.gap0]
                        total = int((candidates[f"p{15+lag}"]*.9998>candidates[f"p{5+lag}"]).sum())
                        hits = int((g[f"p{15+lag}"]*.9998>g[f"p{5+lag}"]).sum())
                        rows.append(dict(period=period,signal=signal,hit=hit,merged=merged,lag=lag,
                            candidates=len(g),raw_win=hits,raw_random=tail(len(candidates),total,len(g),hits),
                            **bt.metrics(b)))
        g = a[a.gap0]
        for t,r in g.iterrows():
            flips.append(dict(t=t,period=period,immediate=r.p12*.9998>r.p2,late=r.p15*.9998>r.p5,
                entry_bp=1e4*np.log(r.p5/r.p2),expiry_bp=1e4*np.log(r.p15/r.p12),
                dual=r.dual,fade=r.fade,turn=r.turn))
    pd.DataFrame(rows).to_csv(HERE/"diagnostic.csv",index=False)
    pd.DataFrame(flips).to_csv(HERE/"flips.csv",index=False)


if __name__=="__main__":
    main()
