from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time
import hashlib
import requests
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = ROOT/"data/r07"
DAYS = pd.date_range("2026-01-01","2026-11-30").strftime("%Y-%m-%d")


def get(day):
    name = f"BTCUSDT-bookDepth-{day}.zip"
    url = "https://data.binance.vision/data/futures/um/daily/bookDepth/BTCUSDT/"+name
    path = CACHE/name
    for i in range(5):
        try:
            check = requests.get(url+".CHECKSUM",timeout=20)
            if check.status_code == 404:
                return day,url,"404"
            check.raise_for_status()
            if path.exists():
                raw = path.read_bytes()
            else:
                r = requests.get(url,timeout=30)
                r.raise_for_status()
                raw = r.content
            digest = hashlib.sha256(raw).hexdigest()
            if digest != check.text.split()[0]:
                raise ValueError(day)
            if not path.exists():
                path.write_bytes(raw)
            return day,url,digest
        except (requests.RequestException, ValueError):
            if i == 4:
                raise
            time.sleep(2**i)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(10) as pool:
        rows = list(pool.map(get,DAYS))
    pd.DataFrame(rows,columns=["day","url","sha256"]).to_csv(HERE/"manifest.csv",index=False)
