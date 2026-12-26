import hashlib
import zipfile

import numpy as np
import pandas as pd
from fetch import CACHE, HERE, MONTHS, SOURCES


def read(row):
    path = CACHE / f"{row.kind}-{row.stamp}.zip"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
    with zipfile.ZipFile(path) as z:
        skip = int(z.open(z.namelist()[0]).read(1) == b"o")
    cols = [0, 1] if row.kind == "index" else [0, 1, 4, 5, 9]
    a = pd.read_csv(path, header=None, skiprows=skip, usecols=cols)
    a.index = pd.to_datetime(a.pop(0), unit="us" if row.kind == "spot" and row.stamp >= "2025" else "ms")
    assert a.index.is_monotonic_increasing and a.index.is_unique
    assert (a.index.floor("min") == a.index).all() and a.index.strftime(
        "%Y-%m" if len(row.stamp) == 7 else "%Y-%m-%d").isin([row.stamp]).all()
    assert np.isfinite(a.values).all() and (a[1] > 0).all()
    if row.kind == "index":
        return a[1]
    assert (a[4] > 0).all() and a[9].between(0, a[5]).all()
    return a.where(a[5] > 0)


def windows(year, manifest):
    months = MONTHS[MONTHS.year == year]
    grid = pd.date_range(months[0].start_time, months[-1].end_time, freq="min")
    data, quality = {}, {}
    for k in SOURCES:
        rows = manifest[(manifest.kind == k) & manifest.stamp.str.startswith(str(year))
                        & (manifest.sha256 != "404")]
        raw = pd.concat([read(r) for r in rows.itertuples()], verify_integrity=True)
        data[k] = raw.reindex(grid)
        quality[k + "_missing"] = len(grid) - len(raw)
        if k != "index":
            quality[k + "_zero"] = int(raw[5].isna().sum())
    p, s, i = (data[k] for k in ("perp", "spot", "index"))
    a = pd.DataFrame(index=grid[::5])
    a["rise"] = p[4].shift(1) / p[1].shift(5) - 1
    a["vol"] = np.log(p[4]).diff().rolling(60).std().shift(1)
    for k, x in (("spot", s), ("perp", p)):
        a[k] = (2*x[9] - x[5]).rolling(5).sum().shift(1).round(8)
    for d in (0, 1, 3):
        a[f"y{d}"] = np.sign(i.shift(-d) - i.shift(-d-10))
    a = a[i.rolling(14).count().shift(-13).reindex(a.index) == 14].dropna()
    quality.update(year=year, eligible=len(a), days=len(grid)//1440)
    return a, quality


def select(a, params):
    if not params:
        params.update(rise95=a.rise.quantile(.95), spot_sd=a.spot.std(), perp_sd=a.perp.std())
    b = a[(a.rise >= params["rise95"]) & (a.perp > 0)]
    keep = []
    for t in b.index:
        if not keep or t.value - keep[-1].value >= 900_000_000_000:
            keep.append(t)
    b = b.loc[keep].copy()
    if "vol50" not in params:
        params.update(low=b.rise.quantile(1/3), high=b.rise.quantile(2/3), vol50=b.vol.median())
    b["cell"] = (2*np.searchsorted([params["low"], params["high"]], b.rise)
                 + (b.vol > params["vol50"]).astype(int))
    b["div"] = b.spot <= 0
    for k in ("spot", "perp"):
        b[k+"_scaled"] = b[k]/params[k+"_sd"]
    return b


def estimate(b, days):
    counts = np.zeros((days, 6, 2, 2))
    x = b[b.y1 != 0]
    np.add.at(counts, (x.index.dayofyear-1, x.cell, x["div"].astype(int),
                       (x.y1 > 0).astype(int)), 1)
    weights = np.random.default_rng(4101).multinomial(days, np.full(days, 1/days), size=5000)
    z = (np.vstack([np.ones(days), weights]) @ counts.reshape(days, -1)).reshape(-1, 6, 2, 2)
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


if __name__ == "__main__":
    manifest = pd.read_csv(HERE/"manifest.csv", dtype=str)
    params, events, summary, monthly = {}, [], [], []
    for year in (2024, 2025, 2026):
        a, row = windows(year, manifest)
        b = select(a, params)
        events.append(b)
        g = b[b["div"]]
        row.update(estimate(b, row["days"]), **stats(g.y1), all_n=len(b),
                   all_hit=stats(b.y1)["hit"], wait0=stats(g.y0)["hit"],
                   wait3=stats(g.y3)["hit"], coverage=len(g)/len(a), daily=len(g)/row["days"])
        summary.append(row)
        for m, group in g.groupby(g.index.strftime("%Y-%m")):
            monthly.append(dict(month=m, **stats(group.y1)))
    pd.concat(events).to_csv(HERE/"events.csv", index_label="t")
    for name, rows in (("thresholds", [params]), ("summary", summary), ("monthly", monthly)):
        pd.DataFrame(rows).to_csv(HERE/f"{name}.csv", index=False)

