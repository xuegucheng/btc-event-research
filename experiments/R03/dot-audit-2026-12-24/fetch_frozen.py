"""Download frozen manifest files to a separate replay tree; do not change source manifests."""
import csv, hashlib, os, time, urllib.request, zipfile, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime, timezone
root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
def load(p):
    with p.open(encoding="utf-8") as f: return list(csv.DictReader(f))
rows = []
for run in ("run01","run02"):
    for r in load(root/f"experiments/R03/{run}/manifest.csv"):
        rows.append((run, r, root/f"data/r03/{r['day']}.zip"))
days = {r["day"] for _,r,_ in rows}
assert len(rows)==len(days)==346
for r in load(root/"experiments/R05/run01/manifest.csv"):
    if r["stamp"][:7] in {d[:7] for d in days}:
        rows.insert(0,("index", r,root/f"data/r05/BTCUSDT-1m-{r['stamp']}.zip"))
for _,_,p in rows: p.parent.mkdir(parents=True,exist_ok=True)
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def work(job):
    group,r,p=job
    key=r.get("day",r.get("stamp"))
    start=time.monotonic()
    err=""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(r["url"]+".CHECKSUM",timeout=35) as f: current=f.read().decode().split()[0]
            if current!=r["sha256"]: raise ValueError("publisher checksum differs from frozen manifest: "+current)
            if not (p.exists() and sha(p)==current):
                tmp=p.with_suffix(".part")
                with urllib.request.urlopen(r["url"],timeout=90) as f,tmp.open("wb") as w:
                    h=hashlib.sha256()
                    for chunk in iter(lambda:f.read(1<<20),b""):
                        w.write(chunk);h.update(chunk)
                if h.hexdigest()!=current: raise ValueError("download hash mismatch")
                tmp.replace(p)
            if r.get("bytes") and p.stat().st_size!=int(r["bytes"]):raise ValueError("byte count mismatch")
            with zipfile.ZipFile(p) as z:
                bad=z.testzip()
                if bad:raise ValueError("ZIP CRC failure "+bad)
            return dict(group=group,key=key,url=r["url"],expected_sha256=r["sha256"],actual_sha256=current,bytes=p.stat().st_size,utc=datetime.now(timezone.utc).isoformat(),seconds=round(time.monotonic()-start,3),status="OK",error="")
        except Exception as e:
            err=repr(e);time.sleep(2**attempt)
    return dict(group=group,key=key,url=r["url"],expected_sha256=r["sha256"],actual_sha256="",bytes="",utc=datetime.now(timezone.utc).isoformat(),seconds=round(time.monotonic()-start,3),status="FAILED",error=err)
fields="group key url expected_sha256 actual_sha256 bytes utc seconds status error".split()
with out.open("w",encoding="utf-8",newline="") as f,ThreadPoolExecutor(max_workers=10) as pool:
    w=csv.DictWriter(f,fieldnames=fields);w.writeheader();f.flush()
    jobs=[pool.submit(work,j) for j in rows]
    for i,future in enumerate(as_completed(jobs),1):
        r=future.result();w.writerow(r);f.flush()
        if i%10==0 or r["status"]!="OK":print(i,"/",len(jobs),r["group"],r["key"],r["status"],r["error"],flush=True)
