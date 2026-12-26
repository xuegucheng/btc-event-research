"""Post-hoc sensitivity only. Keep R13 scores unchanged, start D history in January."""
from study14 import HERE,R13,DATES,pd,np,state,execute,bt


def main():
    h = pd.read_csv(R13.parents[1]/"R12/run01/pool.csv.gz",parse_dates=["t"],index_col="t")
    f = pd.read_csv(R13/"predictions.csv.gz",parse_dates=["t"],index_col="t")
    z = h.loc[h.index<f.index.min(),["p3","p6","p13"]].copy()
    z["direct"] = (z.p13>z.p3).astype(int)
    z["joint"] = z.direct*(z.p6>z.p3)
    z[["bin_joint","bin_direct"]] = 0
    assert len(z)==1650 and z.notna().all().all()
    s = state(pd.concat([z,f]),f.index+np.timedelta64(2,"m"))
    s.index = f.index
    assert s.pool_n.min()>=1650
    original = pd.read_csv(HERE/"state.csv.gz",parse_dates=["t"],index_col="t")
    ledger = pd.read_csv(HERE/"ledger.csv.gz",parse_dates=["t"])
    rows = []
    for label,(start,end) in DATES.items():
        for parent,k in [("A","direct"),("C","joint")]:
            g = f[(f.index>=start)&(f.index<end)&(f["bin_"+k]==5)]
            log = execute(g[~s.loc[g.index,"rebound"]],3)
            b = log[log.action=="trade"]
            m = b.groupby(b.index.to_period("M")).pnl.sum()
            rows.append(dict(period=label,parent=parent,case="jan_history",
                             without_best=m.sum()-m.max(),**bt.metrics(b)))
            base = ledger[(ledger.parent==parent)&(ledger.period==label)&
                          (ledger.gate=="rebound")&(ledger.action=="trade")].set_index("t")
            for ready,hist in base.groupby(original.loc[base.index,"pool_n"]>=200):
                y = hist.result
                rows.append(dict(period=label,parent=parent,case="active" if ready else "cold",
                    n=len(y),win=(y>0).sum(),loss=(y<0).sum(),rate=(y[y!=0]>0).mean(),
                    pnl=y.map({1:8,-1:-10,0:0}).sum()))
    pd.DataFrame(rows).to_csv(HERE/"history_check.csv",index=False)


if __name__=="__main__":
    main()
