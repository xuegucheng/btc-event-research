from pathlib import Path
import hashlib
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def build():
    frames=[]
    for row in pd.read_csv(ROOT/'experiments/R07/run01/manifest.csv').itertuples():
        if row.sha256=='404':
            continue
        path=ROOT/'data/r07'/row.url.split('/')[-1]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row.sha256
        d=pd.read_csv(path,usecols=['timestamp','percentage','depth'])
        d=d[d.percentage.abs()==.2]
        if d.empty:
            continue
        x=d.pivot(index='timestamp',columns='percentage',values='depth').dropna()
        x.index=pd.to_datetime(x.index)
        frames.append(x.sum(axis=1))
    depth=pd.concat(frames).sort_index()
    m=depth.resample("min").median()
    cutoff=m.rolling(28*1440,min_periods=30800).quantile(.25).shift(1)
    grid=pd.date_range("2026-01-01","2026-12-01",inclusive="left",freq="5min")
    prev=pd.to_datetime(grid.asi8-10**9)
    qty=depth.reindex(prev,method='ffill',tolerance=pd.Timedelta(seconds=59))
    out=pd.DataFrame(dict(depth=qty.to_numpy(),cut=cutoff.reindex(grid).values),index=grid)
    out.to_csv(ROOT/"data/r07/r09_depth.csv",index_label="t")


if __name__=="__main__":
    build()
