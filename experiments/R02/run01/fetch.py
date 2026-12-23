from pathlib import Path
import requests, threading, hashlib, time, zipfile, io
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent
ROOT=Path("data/r02")
local=threading.local()

def files():
    for month in pd.period_range("2024-01","2026-06",freq="M"):
        for market,route in [("index","futures/um/monthly/indexPriceKlines"),("spot","spot/monthly/klines")]:
            name=f"BTCUSDT-1m-{month}.zip"
            yield market+"/"+name, f"{route}/BTCUSDT/1m/{name}"
    name="BTCUSDT-1m-2026-06-29.zip"
    yield "index/"+name,"futures/um/daily/indexPriceKlines/BTCUSDT/1m/"+name
    for d in pd.date_range("2024-01-01","2026-06-30"):
        name=f"BTCUSDT-metrics-{d.date()}.zip"
        yield "oi/"+name,"futures/um/daily/metrics/BTCUSDT/"+name

def fetch(pair):
    key,route=pair
    url="https://data.binance.vision/data/"+route
    path=ROOT/key
    old=Path("data/r01")/key
    if not hasattr(local,"session"):
        local.session=requests.Session()
    for attempt in range(4):
        try:
            if not path.exists():
                if old.exists():
                    raw=old.read_bytes()
                else:
                    resp=local.session.get(url,timeout=20)
                    if resp.status_code==404:
                        return key,url,"404"
                    resp.raise_for_status()
                    raw=resp.content
                with zipfile.ZipFile(io.BytesIO(raw)) as z:
                    if z.testzip() is not None: raise ValueError("CRC")
                path.write_bytes(raw)
            return key,url,hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)

if __name__=="__main__":
    for m in ("index","spot","oi"):
        (ROOT/m).mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(14) as pool:
        rows=list(pool.map(fetch,files()))
    pd.DataFrame(rows,columns=["path","url","sha256"]).to_csv(HERE/"manifest.csv",index=False)
    print("files, absent",len(rows),sum(r[-1]=="404" for r in rows))

