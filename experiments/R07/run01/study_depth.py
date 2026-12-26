import sys
import hashlib
import numpy as np
import pandas as pd
from collect import CACHE, HERE, ROOT, DAYS

sys.path.insert(0, str(ROOT/"experiments/R04/run01"))
from run import read

PERIODS = [("train","2026-01-01","2026-05-01"), ("validation","2026-05-01","2026-07-01"),
           ("test","2026-07-01","2026-12-01")]


def depth():
    manifest = pd.read_csv(HERE/"manifest.csv")
    assert manifest.day.tolist() == list(DAYS)
    parts, quality = [], []
    for row in manifest.itertuples():
        if row.sha256 == "404":
            quality.append(dict(day=row.day, count=0))
            continue
        path = CACHE/row.url.split("/")[-1]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
        d = pd.read_csv(path, usecols=["percentage","timestamp","depth"])
        x = d.loc[d.percentage == -.2].set_index("timestamp").depth
        x.index = pd.to_datetime(x.index)
        assert x.index.is_monotonic_increasing and (x >= 0).all()
        assert (x.index.normalize() == pd.Timestamp(row.day)).all()
        dup = x.index.duplicated(keep=False)
        x = x[~dup]
        dt = x.index.to_series().diff().dt.total_seconds()
        quality.append(dict(day=row.day, count=len(x), duplicates=dup.sum(), gaps=(dt>60).sum(),
                            median=dt.median(), longest=dt.max()))
        if len(x):
            parts.append(x)
    pd.DataFrame(quality).to_csv(HERE/"quality.csv",index=False)
    return pd.concat(parts, verify_integrity=True)


def inputs():
    m = pd.concat([pd.read_csv(ROOT/"experiments/R04/run01"/f) for f in ("manifest.csv","daily.csv")])
    m = m[m.stamp.str.startswith("2026") & (m.kind!="spot")]
    data = [pd.concat([read(r) for r in m[m.kind==k].itertuples()],verify_integrity=True).sort_index()
            for k in ("perp","index")]
    p, i = data
    grid = pd.date_range("2026-01-01","2026-12-01",inclusive="left",freq="min")
    assert p.index.equals(grid) and i.index.equals(grid)
    sell = (p[5]-2*p[9]).rolling(5).sum().shift(1).round(8)
    events = pd.read_csv(ROOT/"experiments/R05/run01/events.csv",index_col="utc",parse_dates=True)
    b = events.loc["2026",["move","w5"]].copy()
    b["sell"] = sell
    for d in (2,3,5):
        y = np.sign(i.shift(-d-10)-i.shift(-d))
        if d==5:
            np.testing.assert_array_equal(y.loc[b.index], b.w5)
        b[f"w{d}"] = y
    return b


def align(x,b):
    ts = x.index.asi8//10**9
    t = b.index.asi8//10**9
    points = t[:,None]+np.array([-300,0,120])
    pos = np.searchsorted(ts, points, side="left")-1
    lag = points-ts[pos]
    breaks = np.r_[0, np.cumsum(np.diff(ts)>60)]
    ok = (pos[:,0]>=0) & (lag<=60).all(axis=1) & (breaks[pos[:,2]]==breaks[pos[:,0]])
    a = b.loc[ok].copy()
    a[["A","B","C"]] = x.values[pos[ok]]
    a[["lagA","lagB","lagC"]] = lag[ok]
    return a


def estimate(b, days, start):
    counts = np.zeros((days, 4, 2, 2))
    x = b[b.w3 != 0]
    np.add.at(counts, ((x.index.normalize()-start).days, x.cell, x["restored"].astype(int),
                       (x.w3 > 0).astype(int)), 1)
    weights = np.random.default_rng(7101).multinomial(days, np.full(days, 1/days), size=5000)
    z = (np.vstack([np.ones(days), weights]) @ counts.reshape(days, -1)).reshape(-1, 4, 2, 2)
    n = z.sum(axis=3)
    supported = (n[0] > 0).all(axis=1)
    w = n[:, supported, 1]
    wins = z[:, :, :, 1][:, supported, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        ctrl = np.where(w > 0, w*wins[:, :, 0]/n[:, supported, 0], 0).sum(axis=1)/w.sum(axis=1)
        signal = wins[:, :, 1].sum(axis=1)/w.sum(axis=1)
        rate = z[:, :, 1, 1].sum(axis=1)/n[:, :, 1].sum(axis=1)
    gap = signal - ctrl
    out = dict(cells=supported.sum(), matched=w[0].sum(), signal=signal[0], control=ctrl[0])
    for k, arr in (("gap", gap), ("rate", rate)):
        out[k] = arr[0]
        out[k+"_valid"] = np.isfinite(arr[1:]).sum()
        out[k+"_lo"], out[k+"_hi"] = np.nanquantile(arr[1:], [.025, .975])
    return out


def stats(y):
    win, loss = (y > 0).sum(), (y < 0).sum()
    return dict(total=len(y), win=win, loss=loss, tie=len(y)-win-loss,
                hit=win/(win+loss) if win+loss else np.nan,
                net=(.8*win-loss)/len(y) if len(y) else np.nan)


def main():
    x, b = depth(), inputs()
    summary, monthly, events = [], [], []
    for label, lo, hi in PERIODS:
        start, end = pd.Timestamp(lo), pd.Timestamp(hi)
        days = (end-start).days
        raw = b[(b.index>=start) & (b.index<end)]
        eligible = raw[(raw.index.asi8>=start.value+300_000_000_000) &
                       (raw.index.asi8<end.value-900_000_000_000)]
        a = align(x[(x.index>=start)&(x.index<end)], eligible)
        g = a[(a.A>a.B)&(a.sell>0)].dropna().copy()
        if label=="train":
            sell, drop = g.sell.median(), -g.move.median()
        g["cell"] = 2*(g.sell>sell).astype(int)+(-g.move>drop).astype(int)
        g["restored"] = g.C>=g.A
        g["period"] = label
        events.append(g)
        h = g[g.restored]
        row = dict(period=label, days=days, raw=len(raw), eligible=len(eligible), aligned=len(a),
                   all_n=len(g), all_hit=stats(g.w3)["hit"], sell_cut=sell, drop_cut=drop,
                   daily=len(h)/days, coverage=len(h)/len(raw), wait2=stats(h.w2)["hit"],
                   wait5=stats(h.w5)["hit"], **stats(h.w3), **estimate(g,days,start))
        summary.append(row)
        for month in pd.date_range(start,end,freq="MS",inclusive="left"):
            group = g[g.index.month==month.month]
            monthly.append(dict(month=str(month)[:7], all_n=len(group),
                                **stats(group.loc[group.restored,"w3"])))
    pd.concat(events).to_csv(HERE/"events.csv",index_label="utc")
    for name, records in (("summary",summary),("monthly",monthly)):
        pd.DataFrame(records).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    main()
