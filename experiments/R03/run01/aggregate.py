import numpy as np
import pandas as pd
from fetch import HERE,ROOT,DATES
from reader import read
import time

def aggregate(day):
    ids,p,q,us,m=read(ROOT/(day+".zip"))
    assert (np.diff(ids)==1).all() and (np.diff(us)>=0).all()
    assert (p>0).all() and (q>0).all()
    sec=us//1000000-int(pd.Timestamp(day,tz="UTC").timestamp())
    assert sec.min()>=0 and sec.max()<86400
    signed=np.where(m,-q,q)
    def group(w=None):
        return np.bincount(sec,weights=w,minlength=86400).reshape(1440,60)
    n=group()
    total=group(q)
    net=group(signed)
    active=(n>0).sum(1)
    hi=np.zeros(86400)
    np.maximum.at(hi,sec,q)
    valid=(n>=3).sum(1)
    share=np.divide(hi.reshape(1440,60),total,out=np.zeros_like(total),where=n>=3)
    minute=sec//60
    first=np.searchsorted(minute,np.arange(1441))
    ok=(first[1:]>first[:-1])
    ret=np.full(1440,np.nan)
    ret[ok]=np.log(p[first[1:][ok]-1]/p[first[:-1][ok]])
    side=np.sign(net.sum(1))
    volume=total.sum(1)
    count=n.sum(1)
    with np.errstate(invalid="ignore",divide="ignore"):
        a=pd.DataFrame(dict(day=day,minute=np.arange(1440),active=active,n=count,
          volume=volume,V=net.sum(1)/volume,C=(count-2*group(m).sum(1))/count,
          concentration=np.where(valid>=10,share.sum(1)/valid,np.nan),
          continuity=(net*side[:,None]>0).sum(1)/active,response=side*ret,
          big=group(signed*(q>=.1)).sum(1),small=group(signed*(q<=.01)).sum(1)))
    return a

if __name__=="__main__":
    started=time.perf_counter()
    for d in DATES:
        path=ROOT/(d+".parquet")
        if path.exists(): continue
        while not (ROOT/(d+".zip")).exists():
            if time.perf_counter()-started>900: raise TimeoutError(d)
            time.sleep(1)
        t=time.perf_counter()
        a=aggregate(d)
        a.to_parquet(path,index=False)
        print(d,a.n.sum(),round(time.perf_counter()-t,2),flush=True)
