"""Post-hoc signal diagnostics only. Do not select new rules."""
from forecast import HERE, data, fit, pd, np

def main():
    a = data()
    p = pd.read_csv(HERE/"predictions.csv.gz",parse_dates=["t"],index_col="t")
    tr = a[a.index+np.timedelta64(16,"m")<pd.Timestamp("2025-01-01")]
    rows = []
    for k in ("direct","joint"):
        v,q,base,n = fit(tr,a.loc[p.index],k)
        for year in (2025,2026):
            for method,mask in [("fixed",q>=np.quantile(v,.8)),("rolling",p["bin_"+k]==5)]:
                g = p[(p.index.year==year)&mask]
                rows.append(dict(year=year,model=k,method=method,n=len(g),early=g.early_up.mean(),
                                 hold=g.hold.mean(),joint=g.joint.mean(),up=g.direct.mean(),
                                 mean_score=(pd.Series(q,index=p.index) if method=="fixed" else p["prob_"+k]).loc[g.index].mean()))
    pd.DataFrame(rows).to_csv(HERE/"diagnosis.csv",index=False)


if __name__=="__main__":
    main()
