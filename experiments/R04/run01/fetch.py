import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "data/r04"
MONTHS = pd.period_range("2024-01", "2026-11", freq="M")
SOURCES = {"spot": "spot/{}/klines", "perp": "futures/um/{}/klines",
           "index": "futures/um/{}/indexPriceKlines"}


def fetch(key):
    kind, stamp = key
    freq = "monthly" if len(stamp) == 7 else "daily"
    url = ("https://data.binance.vision/data/" + SOURCES[kind].format(freq)
           + f"/BTCUSDT/1m/BTCUSDT-1m-{stamp}.zip")
    path = CACHE / f"{kind}-{stamp}.zip"
    for attempt in range(4):
        try:
            check = requests.get(url + ".CHECKSUM", timeout=25)
            if check.status_code == 404:
                return kind, stamp, url, "404"
            check.raise_for_status()
            if path.exists():
                raw = path.read_bytes()
            else:
                response = requests.get(url, timeout=45)
                response.raise_for_status()
                raw = response.content
            digest = hashlib.sha256(raw).hexdigest()
            if digest != check.text.split()[0]:
                raise ValueError(url)
            if not path.exists():
                path.write_bytes(raw)
            return kind, stamp, url, digest
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(fetch, [(k, str(m)) for m in MONTHS for k in SOURCES]))
        days = [(k, str(d)) for k, m, _, h in rows if h == "404"
                for d in pd.period_range(m, periods=pd.Period(m).days_in_month, freq="D")]
        rows.extend(pool.map(fetch, days))
    pd.DataFrame(rows, columns=["kind", "stamp", "url", "sha256"]).to_csv(
        HERE / "manifest.csv", index=False)
    print(len(rows), "entries")
