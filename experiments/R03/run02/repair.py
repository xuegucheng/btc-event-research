"""Only discard byte-identical duplicate rows. Never bridge a missing ID."""
import zipfile
import numpy as np
import pandas as pd
from collect import HERE,ROOT,NEW
import aggregate as first
from reader import read
from fetch import fetch

def dedup(path):
    arrays=read(path)
    ids=arrays[0]
    dup=pd.Index(ids).duplicated()
    if not dup.any():
        return arrays
    copies=np.flatnonzero(pd.Index(ids).duplicated(keep=False))
    lines={}
    with zipfile.ZipFile(path) as z,z.open(z.namelist()[0]) as raw:
        it=iter(copies)
        target=next(it)
        for j,line in enumerate(raw):
            if j!=target: continue
            k=int(line.split(b",",1)[0])
            assert k==ids[j] and lines.setdefault(k,line)==line
            target=next(it,None)
            if target is None: break
        assert target is None
    data=tuple(x[~dup] for x in arrays)
    assert np.all(np.diff(data[0])==1) and np.all(np.diff(data[3])>=0)
    print(path.name,"exact duplicates",dup.sum())
    return data

def fix(day):
    first.read=dedup
    try:
        a=first.aggregate(day)
    finally:
        first.read=read
    a.to_parquet(ROOT/(day+".parquet"),index=False)
    return int(a.n.sum())

if __name__=="__main__":
    path=HERE/"manifest.csv"
    table=pd.read_csv(path)
    rows=[]
    for day in sorted(set(NEW)-set(table.day)):
        row=fetch(day)
        n=fix(day)
        rows.append((*row,n))
    if rows:
        fixes=pd.DataFrame(rows,columns=[*table.columns,"clean_rows"])
        fixes.to_csv(HERE/"repairs.csv",index=False)
        pd.concat([table,fixes[table.columns]]).sort_values("day").to_csv(path,index=False)
