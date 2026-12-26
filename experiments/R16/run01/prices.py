"""Stress the settlement proxy, keeping the decisions frozen."""
import hashlib
from study16 import HERE, EX, DATES, pd, account, bt


def main():
    a = pd.read_csv(HERE/"signals.csv.gz",index_col="t",parse_dates=True)
    a = a[a.U & a.w100_300 & a.pressure].copy()
    for k,manifest in pd.read_csv(EX/"R10/run01/markets.csv").groupby("kind"):
        chunks = []
        for r in manifest.itertuples():
            if not "2024-07"<=r.stamp<"2026-12":
                continue
            path = EX.parent/f"data/r04/{k}-{r.stamp}.zip"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
            x = pd.read_csv(path,header=None,skiprows=int(k=="perp"),usecols=[0,1,5])
            x.index = pd.to_datetime(x[0],unit="us" if k=="spot" and r.stamp>="2025" else "ms")
            chunks.append(x[1].where(x[5]>0))
        price = pd.concat(chunks)
        assert price.index.is_unique
        for j in (3,13):
            a[k+str(j)] = price.reindex(a.index+pd.Timedelta(j,unit="min")).to_numpy()
    a.to_csv(HERE/"alternative.csv",index_label="t")
    rows = []
    for period,(start,end) in DATES.items():
        for k in "XYIU":
            g = a[a[k]&(a.index>=start)&(a.index<end)]
            for mode in [-5,-2,-1,0,1,2,5,"spot","perp"]:
                if isinstance(mode,int):
                    h = g.assign(p13=g.p13*(1+mode/10000))
                else:
                    h = g.assign(p3=g[mode+"3"],p13=g[mode+"13"])
                log,b = account(h)
                rows.append(dict(period=period,rule=k,mode=mode,missing=len(h)-len(log),**bt.metrics(b)))
    pd.DataFrame(rows).to_csv(HERE/"prices.csv",index=False)


if __name__=="__main__":
    main()
