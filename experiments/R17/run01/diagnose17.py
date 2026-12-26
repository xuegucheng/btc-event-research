"""Exploratory comparison conditional on month and the frozen volatility band."""
from predict17 import HERE,pd,np,DATES


def main():
    f = pd.read_csv(HERE/"scores.csv.gz",index_col="t",parse_dates=True)
    f["bigloss"] = f.p13<f.p3*.9995
    f["stress"] = f.p15*.9998>f.p5
    rows = []
    for label,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)]
        for parent in ("pool","Y","U"):
            h = a if parent=="pool" else a[a[parent]]
            sel = h.bin_bp5==5
            groups = [h.index.month,h.vol]
            weights = sel.groupby(groups).transform("mean")
            assert np.isclose(weights.sum(),sel.sum())
            for name,w in [("selected",sel),("excluded",~sel),("matched",weights)]:
                row = dict(period=label,parent=parent,group=name,n=w.sum(),
                           highvol=np.average(h.vol==3,weights=w))
                for k in ["direct","bp5","bigloss","stress"]:
                    row[k] = np.average(h[k],weights=w)
                rows.append(row)
    pd.DataFrame(rows).to_csv(HERE/"diagnosis.csv",index=False)


if __name__=="__main__":
    main()
