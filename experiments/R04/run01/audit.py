"""Recheck all selected test events against ZIP files, without importing run.py."""
from pathlib import Path
import pandas as pd
import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2]/"data/r04"


def raw(kind, cols):
    frames = []
    for path in sorted(CACHE.glob(kind+"-2026-??.zip")):
        if path.stem[-2:] > "11":
            continue
        frame = pd.read_csv(path, header=None, skiprows=int(kind != "spot"), usecols=cols)
        frame.index = pd.to_datetime(frame.pop(0), unit="us" if kind == "spot" else "ms")
        frames.append(frame)
    return pd.concat(frames, verify_integrity=True)


if __name__ == "__main__":
    a = pd.read_csv(HERE/"events.csv", index_col="t", parse_dates=True).loc["2026"]
    for kind in ("spot", "perp"):
        x = raw(kind, [0, 1, 4, 5, 9])
        bars = x.resample("5min", label="right")
        flow = bars[9].sum()*2 - bars[5].sum()
        np.testing.assert_allclose(flow.loc[a.index], a[kind], atol=1e-8, rtol=0)
        if kind == "perp":
            rise = bars[4].last()/bars[1].first()-1
            np.testing.assert_allclose(rise.loc[a.index], a.rise)
    price = raw("index", [0, 1])[1]
    for delay in (0, 1, 3):
        start = pd.to_datetime(a.index.asi8 + delay*60_000_000_000)
        end = pd.to_datetime(start.asi8 + 600_000_000_000)
        np.testing.assert_array_equal(np.sign(price.loc[start].values-price.loc[end].values),
                                      a[f"y{delay}"])
    print(len(a), "events verified")

