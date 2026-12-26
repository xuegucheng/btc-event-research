from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
import zipfile
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"R04/run01"))
import fetch

fetch.CACHE = HERE.parents[2]/"data/r06"
MONTHS = list(pd.period_range("2023-01", "2026-11", freq="M"))
DAYS = list(pd.period_range("2026-12-01", periods=24, freq="D"))


def acquire(stamp):
    src = fetch.CACHE.parent/"r04"/f"index-{stamp}.zip"
    dest = fetch.CACHE/src.name
    if src.exists() and not dest.exists():
        dest.write_bytes(src.read_bytes())
    return fetch.fetch(("index", str(stamp)))


def read(row):
    if row.sha256 == "404":
        return pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    path = fetch.CACHE/f"index-{row.stamp}.zip"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row.sha256
    with zipfile.ZipFile(path) as z:
        header = int(z.open(z.namelist()[0]).read(1) == b"o")
    a = pd.read_csv(path, header=None, skiprows=header, usecols=[0, 1])
    a.index = pd.to_datetime(a[0], unit="ms")
    p = pd.Period(row.stamp)
    assert a.index.is_unique and a.index.is_monotonic_increasing
    assert (a.index == a.index.floor("min")).all() and (a[1] > 0).all()
    assert a.index.min() >= p.start_time and a.index.max() <= p.end_time
    return a[1]


def prices():
    grid = pd.date_range(MONTHS[0].start_time, DAYS[-1].end_time, freq="min")
    a = pd.Series(index=grid, dtype=float)
    for row in pd.read_csv(HERE/"manifest.csv").itertuples():
        s = read(row)
        a.loc[s.index] = a.loc[s.index].fillna(s)
    return a


if __name__ == "__main__":
    fetch.CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        data = pd.DataFrame(pool.map(acquire, MONTHS+DAYS),
                            columns=["kind", "stamp", "url", "sha256"])
        gaps = []
        for m, row in zip(MONTHS, data.itertuples()):
            missing = pd.date_range(m.start_time, m.end_time, freq="min").difference(read(row).index)
            gaps.extend(missing.to_period("D").unique())
        extra = pd.DataFrame(pool.map(acquire, gaps), columns=data.columns)
    pd.concat([data, extra]).to_csv(HERE/"manifest.csv", index=False)
    print("daily repairs", gaps)
