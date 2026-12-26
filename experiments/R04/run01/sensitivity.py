"""Post hoc check with the official daily index file, preserving primary results."""
import pandas as pd
from fetch import HERE, fetch
from run import read, windows, select, estimate, stats

if __name__ == "__main__":
    manifest = pd.read_csv(HERE/"manifest.csv", dtype=str)
    extra = pd.DataFrame([fetch(("index", "2026-06-29"))], columns=manifest.columns)
    daily = read(next(extra.itertuples()))
    assert len(daily) == 1440
    extra.to_csv(HERE/"daily.csv", index=False)
    params = pd.read_csv(HERE/"thresholds.csv", float_precision="round_trip").iloc[0].to_dict()
    a, row = windows(2026, pd.concat([manifest, extra]))
    b = select(a, params)
    g = b[b["div"]]
    row.update(estimate(b, row["days"]), **stats(g.y1), all_n=len(b))
    pd.DataFrame([row]).to_csv(HERE/"sensitivity.csv", index=False)
    base = pd.read_csv(HERE/"events.csv", index_col="t", parse_dates=True)
    base = base[base.index.year == 2026]
    print("removed", len(base.index.difference(b.index)))
    print(b.loc[b.index.difference(base.index), ["div", "y1"]])
    print(row)
