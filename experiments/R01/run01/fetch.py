import concurrent.futures, hashlib, requests, time
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path("data/r01")
MONTHS = pd.period_range("2023-01","2025-12",freq="M")
def fetch(item):
    market, month = item
    route = "spot/monthly/klines" if market=="spot" else "futures/um/monthly/indexPriceKlines"
    name = f"BTCUSDT-1m-{month}.zip"
    url = f"https://data.binance.vision/data/{route}/BTCUSDT/1m/{name}"
    path = DATA/market/name
    path.parent.mkdir(exist_ok=True,parents=True)
    for trial in range(3):
        try:
            raw = path.read_bytes() if path.exists() else requests.get(url,timeout=40).content
            digest = hashlib.sha256(raw).hexdigest()
            if digest != requests.get(url+".CHECKSUM",timeout=25).text.split()[0]:
                raise ValueError((url,raw[:60]))
            path.write_bytes(raw)
            return url,digest
        except Exception:
            if trial==2: raise
            time.sleep(2)
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(fetch,[(m,t) for t in MONTHS for m in ("spot","index")]))
    pd.DataFrame(rows,columns=["url","sha256"]).to_csv(HERE/"manifest.csv",index=False)
