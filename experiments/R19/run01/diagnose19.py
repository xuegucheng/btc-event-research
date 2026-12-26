"""Exploratory breakdown of narrowing and selection; no new trading rules."""
from predict19 import HERE,pd,np,DATES


def main():
    f = pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True)
    vol = pd.read_csv(HERE.parents[1]/"R17/run01/scores.csv.gz",index_col="t",parse_dates=True).vol
    rows,matched = [],[]
    for label,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)&f.valid].copy()
        z = a[a.narrow]
        for (spot,perp),g in z.groupby([z.spot2>0,z.perp2>0]):
            rows.append(dict(period=label,spot_up=spot,perp_up=perp,n=len(g),share=len(g)/len(z),
                             default=g.y.mean(),stress=g.stress.mean()))
        for k in ["pool","Y"]:
            q = a[a[k]]
            for name in ["burst","both","discount","narrow"]:
                pick = q[name]
                weights = pick.groupby([q.index.month,vol.loc[q.index]]).transform("mean")
                assert np.isclose(weights.sum(),pick.sum())
                for target in ["y","stress"]:
                    matched.append(dict(period=label,parent=k,screen=name,target=target,n=pick.sum(),
                        selected=q.loc[pick,target].mean(),control=np.average(q[target],weights=weights),
                        other=q.loc[~pick,target].mean()))
    pd.DataFrame(rows).to_csv(HERE/"narrow.csv",index=False)
    pd.DataFrame(matched).to_csv(HERE/"matched.csv",index=False)


if __name__=="__main__":
    main()
