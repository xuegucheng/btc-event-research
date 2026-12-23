import requests, time, hashlib, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("data/r03")
DATES=[f"2025-{m:02}-12" for m in range(1,13)]+[f"2026-{m:02}-{d:02}" for m in range(1,7) for d in (6,21)]+[f"2026-{m:02}-{d:02}" for m in range(7,12) for d in range(2,27,4)]+["2026-11-30"]
local=threading.local()

def fetch(day):
    path=ROOT/(day+".zip")
    url=f"https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-{day}.zip"
    if not hasattr(local,"s"): local.s=requests.Session()
    for attempt in range(4):
        try:
            s=local.s
            r=s.get(url+".CHECKSUM",timeout=30)
            r.raise_for_status()
            sha=r.text.split()[0]
            if not path.exists():
                with s.get(url,stream=True,timeout=60) as r:
                    r.raise_for_status()
                    tmp=path.with_suffix(".part")
                    with tmp.open("wb") as out:
                        for chunk in r.iter_content(262144): out.write(chunk)
                    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=sha: raise ValueError(day)
                    tmp.replace(path)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=sha: raise ValueError(day)
            print(day,path.stat().st_size,flush=True)
            return day,url,sha,path.stat().st_size
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)

if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(7) as pool:
        rows=list(pool.map(fetch,DATES))
    pd.DataFrame(rows,columns=["day","url","sha256","bytes"]).to_csv(HERE/"manifest.csv",index=False)
