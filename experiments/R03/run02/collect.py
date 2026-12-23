from pathlib import Path
import sys, time, hashlib
from concurrent.futures import ThreadPoolExecutor,as_completed
import pandas as pd

HERE=Path(__file__).resolve().parent
FIRST=HERE.parent/"run01"
sys.path.insert(0,str(FIRST))
from fetch import fetch, ROOT, DATES
from aggregate import aggregate

NEW=sorted(set(pd.date_range("2026-01-01","2026-11-30").strftime("%Y-%m-%d"))-set(DATES))
assert len(NEW)==286 and set(NEW).isdisjoint(DATES)

if __name__=="__main__":
    ROOT.mkdir(exist_ok=True,parents=True)
    rows=[]
    with ThreadPoolExecutor(14) as pool:
        jobs={pool.submit(fetch,day):day for day in NEW}
        for future in as_completed(jobs):
            day=jobs[future]
            try:
                row=future.result()
                path=ROOT/(day+".parquet")
                if not path.exists():
                    a=aggregate(day)
                    a.to_parquet(path,index=False)
                rows.append(row)
            except Exception as e:
                print("FAILED",day,repr(e),flush=True)
    pd.DataFrame(sorted(rows),columns=["day","url","sha256","bytes"]).to_csv(HERE/"manifest.csv",index=False)
    print("complete",len(rows),flush=True)
