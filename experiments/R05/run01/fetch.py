from pathlib import Path
import io, hashlib, time, requests, zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=Path("data/r05")
MONTHS=[str(t) for t in pd.period_range("2021-01","2026-11",freq="M") if t.year!=2023]

def read(path):
    with zipfile.ZipFile(path) as z:
        header=int(z.open(z.namelist()[0]).read(1)==b"o")
    a=pd.read_csv(path,header=None,skiprows=header,usecols=[0,1])
    a.index=pd.to_datetime(a[0],unit="ms")
    assert a.index.is_unique and a.index.floor("min").equals(a.index) and (a[1]>0).all()
    return a[1].sort_index()

def download(stamp):
    name=f"BTCUSDT-1m-{stamp}.zip"
    freq="monthly" if len(stamp)==7 else "daily"
    url=f"https://data.binance.vision/data/futures/um/{freq}/indexPriceKlines/BTCUSDT/1m/{name}"
    path=ROOT/name
    for attempt in range(4):
        try:
            local=next((p for p in [path,Path("data/r02/index")/name] if p.exists()),None)
            if local:
                raw=local.read_bytes()
            else:
                resp=requests.get(url,timeout=25)
                if resp.status_code==404: return (stamp,url,"404")
                resp.raise_for_status()
                raw=resp.content
            h=hashlib.sha256(raw).hexdigest()
            check=requests.get(url+".CHECKSUM",timeout=25)
            check.raise_for_status()
            if check.text.split()[0]!=h: raise ValueError(stamp)
            path.write_bytes(raw)
            return stamp,url,h
        except Exception:
            if attempt==3: raise
            time.sleep(2**attempt)

def grid(month):
    t=pd.Period(month,"M")
    return pd.date_range(t.start_time,(t+1).start_time,freq="min",inclusive="left")

def series(stamp):
    path=ROOT/f"BTCUSDT-1m-{stamp}.zip"
    return read(path) if path.exists() else pd.Series(dtype=float,index=pd.DatetimeIndex([]))

if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(8) as pool:
        rows=list(pool.map(download,MONTHS))
        gaps=[]
        for month in MONTHS:
            missing=grid(month).difference(series(month).index)
            if len(missing):
                print(month,len(missing))
                gaps.extend(missing.strftime("%Y-%m-%d").unique())
        rows+=list(pool.map(download,gaps))
    pd.DataFrame(rows,columns=["stamp","url","sha256"]).to_csv(HERE/"manifest.csv",index=False)
    print("files",len(rows))
