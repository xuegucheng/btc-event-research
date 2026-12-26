import numpy as np
import pandas as pd
from source import HERE, prices

PERIODS = dict(train=("2024-01","2024-12"), validation=("2025-01","2025-12"),
               discovery=("2026-01","2026-06"), holdout=("2026-07","2026-11"),
               history23=("2023-01","2023-12"), new24=("2026-12-01","2026-12-24"))
CUT = .0023471560562991376


def events(p):
    x = p.to_numpy()
    ids = np.arange(5, len(x)-15, 5)
    move = x[ids]/x[ids-5]-1
    kept = []
    for t in ids[move <= -CUT]:
        if not kept or t-kept[-1] >= 15:
            kept.append(t)
    k = np.array(kept, dtype=int)
    b = pd.DataFrame(index=p.index[k])
    b["move"] = x[k]/x[k-5]-1
    for d in (1, 3, 5):
        b[f"w{d}"] = np.sign(x[k+d+10]-x[k+d])
    b["trend"] = (p.shift(5)/p.shift(65)-1).where(p.rolling(66).count() == 66)
    return b.dropna(subset=["w1","w5"]), int(np.isfinite(move).sum())


def stats(y):
    y = y.dropna()
    w, l = int((y>0).sum()), int((y<0).sum())
    return dict(n=len(y), win=w, loss=l, tie=len(y)-w-l,
                rate=w/(w+l) if w+l else np.nan,
                net=(.8*w-l)/len(y) if len(y) else np.nan)


def compare(b):
    g = b[b.trend > 0]
    row = stats(g.w1)
    for prefix, y in (("base", b.w1), ("other", b[b.trend <= 0].w1)):
        row.update({prefix+"_"+k:v for k,v in stats(y).items()})
    row["delta"] = row["rate"]-row["base_rate"]
    return row


def paired(b, start, days):
    daily = np.zeros((days, 4))
    for i, g in enumerate((b, b[b.trend > 0])):
        d = (g.index.normalize()-start).days
        np.add.at(daily[:, 2*i], d, (g.w1>0).astype(int))
        np.add.at(daily[:, 2*i+1], d, (g.w1!=0).astype(int))
    counts = np.random.default_rng(6101).multinomial(days, np.full(days, 1/days), 5000) @ daily
    counts = counts[counts[:,3] > 0]
    out = dict(valid=len(counts))
    r = counts[:,2]/counts[:,3]
    for key, values in (("rate", r), ("delta", r-counts[:,0]/counts[:,1])):
        out[key+"_lo"], out[key+"_hi"] = np.quantile(values, [.025,.975]) if len(r) else (np.nan, np.nan)
    return out


def run():
    price = prices()
    old = pd.read_csv(HERE.parents[1]/"R05/run01/events.csv", parse_dates=["utc"], index_col="utc")
    summary, monthly, detail = [], [], []
    for label, (start, end) in PERIODS.items():
        p = price.loc[start:end]
        b, eligible = events(p)
        if label in old.period.unique():
            ref = old.loc[old.period == label]
            assert b.index.equals(ref.index)
            np.testing.assert_array_equal(b[["w1","w5"]], ref[["w1","w5"]])
        a = b.dropna(subset=["trend"])
        detail.append(b.assign(period=label))
        days = len(p)//1440
        row = dict(period=label, days=days, missing=p.isna().sum(), eligible=eligible,
                   original=len(b), dropped=len(b)-len(a), **compare(a), **paired(a, p.index[0], days))
        row.update(daily=row["n"]/days, coverage=row["n"]/eligible if eligible else np.nan)
        for d in (3,5):
            alt = stats(a.loc[a.trend>0, f"w{d}"])
            row[f"wait{d}"] = alt["rate"]
            row[f"n{d}"] = alt["n"]
        summary.append(row)
        for m in p.index.to_period("M").unique():
            monthly.append(dict(period=label, month=str(m), **compare(a[a.index.to_period("M")==m])))
    pd.concat(detail).to_csv(HERE/"events.csv", index_label="utc")
    pd.DataFrame(summary).to_csv(HERE/"summary.csv", index=False)
    pd.DataFrame(monthly).to_csv(HERE/"monthly.csv", index=False)


if __name__ == "__main__":
    run()
