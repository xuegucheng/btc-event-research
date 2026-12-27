"""Post-hoc attribution only, no changed selection or thresholds."""
from events20 import HERE,pd


def main():
    a = pd.read_csv(HERE/"ledger.csv.gz")
    a = a[(a.parent=="Y")&(a.delay==5)&(a.bp==2)&(a.action=="trade")]
    rows = []
    for period,f in a.groupby("period",sort=False):
        base = f[f.rule=="burst"].set_index("t")
        for k,g in f.groupby("rule"):
            if k in ["base","burst"]:
                continue
            h = g.set_index("t")
            for name,z in [("common",base[base.index.isin(h.index)]),
                           ("removed",base[~base.index.isin(h.index)]),
                           ("added",h[~h.index.isin(base.index)])]:
                rows.append(dict(period=period,rule=k,part=name,n=len(z),win=(z.result>0).sum(),
                                 pnl=z.result.map({1:8,-1:-10,0:0}).sum()))
    pd.DataFrame(rows).to_csv(HERE/"attribution.csv",index=False)


if __name__=="__main__":
    main()
