"""Independent R03 audit. Rebuild from raw ZIPs with grouped reductions, never import original study code."""
from pathlib import Path
from datetime import date, datetime, timezone, timedelta
from collections import defaultdict
import argparse, csv, gzip, hashlib, json, math, sys, zipfile, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as acsv

def days():
    train=[f"2025-{m:02}-12" for m in range(1,13)]
    valid=[f"2026-{m:02}-{d:02}" for m in range(1,7) for d in (6,21)]
    hold=[f"2026-{m:02}-{d:02}" for m in range(7,12) for d in (2,6,10,14,18,22,26)]+["2026-11-30"]
    new=[str(date(2026,1,1)+timedelta(days=i)) for i in range(334) if str(date(2026,1,1)+timedelta(days=i)) not in valid+hold]
    assert len(set(train+valid+hold+new))==346 and len(new)==286
    return dict(train=train,validation=valid,holdout=hold,new=new)

def day_epoch(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())

def seconds_for_day(t,day):
    e=day_epoch(day)
    for scale in (1_000_000,1_000):
        s=t//scale-e
        if (s>=0).all() and (s<86400).all():return s,scale
    raise ValueError("timestamp outside UTC date or unsupported unit")

def raw(path):
    names=["id","price","qty","first","last","time","maker","best"]
    types=[pa.int64(),pa.float64(),pa.float64(),pa.int64(),pa.int64(),pa.int64(),pa.bool_(),pa.bool_()]
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist())==1
        with z.open(z.namelist()[0]) as f:
            t=acsv.read_csv(f,read_options=acsv.ReadOptions(column_names=names,use_threads=False),convert_options=acsv.ConvertOptions(column_types=dict(zip(names,types))))
    assert t.num_rows and all(c.null_count==0 for c in t.columns)
    d={n:t[n].to_numpy() for n in names}
    return d

def clean(d,path):
    ids=d["id"]
    dup=np.r_[False,ids[1:]==ids[:-1]]
    # Detect repeated IDs even when not adjacent; require exact source-line equality.
    if (np.diff(ids)<=0).any():
        _, first,count=np.unique(ids,return_index=True,return_counts=True)
        repeated=ids[first[count>1]]
        if repeated.size:
            target=set(map(int,repeated)); seen={}; allbytes=0
            with zipfile.ZipFile(path) as z,z.open(z.namelist()[0]) as f:
                for row in f:
                    k=int(row.split(b",",1)[0])
                    if k in target:
                        if k in seen: assert seen[k]==row, "nonidentical duplicate";allbytes+=1
                        else:seen[k]=row
            mask=np.ones(len(ids),dtype=bool);mask[first]=False
            assert mask.sum()==allbytes
            d={k:x[~mask] for k,x in d.items()}
            dup=mask
    assert np.all(np.diff(d["id"])==1),"aggregate ID gap or unsorted"
    assert np.all(np.diff(d["time"])>=0),"timestamp decreases"
    assert np.isfinite(d["price"]).all() and np.isfinite(d["qty"]).all()
    assert (d["price"]>0).all() and (d["qty"]>0).all() and (d["first"]<=d["last"]).all()
    return d,int(dup.sum())

def grouped_sum(keys,values,n):
    dest=np.zeros(n,dtype=float)
    if len(keys):
        starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
        dest[keys[starts]]=np.add.reduceat(values,starts)
    return dest

def make_features(d,day):
    sec,unit=seconds_for_day(d["time"],day)
    qty=d["qty"]; p=d["price"]; side=np.where(d["maker"],-1,1)
    # Group sequential runs; unlike original code, minute V/C independently aggregated
    minute=sec//60; sz=1440
    n=grouped_sum(minute,np.ones(len(qty)),sz)
    volume=grouped_sum(minute,qty,sz)
    net=grouped_sum(minute,side*qty,sz)
    cnt=grouped_sum(minute,side,sz)
    starts=np.r_[0,np.flatnonzero(sec[1:]!=sec[:-1])+1]; ends=np.r_[starts[1:],len(sec)]
    sec_minute=sec[starts]//60; counts=ends-starts
    active=grouped_sum(sec_minute,np.ones(len(starts)),sz)
    s_net=np.add.reduceat(side*qty,starts); s_vol=np.add.reduceat(qty,starts)
    s_max=np.maximum.reduceat(qty,starts); eligible=counts>=3
    valid=grouped_sum(sec_minute,eligible.astype(float),sz)
    conc=grouped_sum(sec_minute,np.where(eligible,s_max/s_vol,0),sz)
    same=grouped_sum(sec_minute,(np.sign(net)[sec_minute]*s_net>0).astype(float),sz)
    mstart=np.r_[0,np.flatnonzero(minute[1:]!=minute[:-1])+1]; mend=np.r_[mstart[1:],len(minute)]
    ret=np.full(sz,np.nan);ret[minute[mstart]]=np.log(p[mend-1]/p[mstart])
    with np.errstate(divide="ignore",invalid="ignore"):
        f=pd.DataFrame(dict(day=day,minute=np.arange(sz),active=active,n=n,volume=volume,V=net/volume,C=cnt/n,concentration=np.where(valid>=10,conc/valid,np.nan),continuity=same/active,response=np.sign(net)*ret,big=grouped_sum(minute,np.where(qty>=.1,side*qty,0),sz),small=grouped_sum(minute,np.where(qty<=.01,side*qty,0),sz)))
    return f,unit

def quality_and_features(root,out):
    cache=out/"independent_features";cache.mkdir(parents=True,exist_ok=True)
    result=[]
    for k,ds in days().items():
        for day in ds:
            path=root/"data/r03"/f"{day}.zip"
            target=cache/f"{day}.parquet"; info=cache/f"{day}.json"
            if target.exists() and info.exists():
                r=json.loads(info.read_text());result.append(r);continue
            deadline=time.monotonic()+900
            while not path.exists():
                if time.monotonic()>deadline:raise FileNotFoundError(path)
                time.sleep(2)
            data=raw(path); count=len(data["id"])
            data,dups=clean(data,path)
            f,unit=make_features(data,day)
            r=dict(day=day,period=k,raw_rows=count,clean_rows=len(data["id"]),exact_duplicate_rows=dups,timestamp_unit=unit,first_id=int(data["id"][0]),last_id=int(data["id"][-1]),first_time=int(data["time"][0]),last_time=int(data["time"][-1]),id_gaps=0,active_minutes=int((f.n>0).sum()),active_seconds=int(f.active.sum()))
            f.to_parquet(target,index=False);info.write_text(json.dumps(r))
            result.append(r)
            if len(result)%10==0:print("independent days",len(result),flush=True)
    q=pd.DataFrame(result);q.to_csv(out/"raw_quality.csv",index=False)
    return pd.concat([pd.read_parquet(cache/f"{d}.parquet") for d in sorted(q.day)],ignore_index=True)

def index_prices(root,out):
    data={}
    rows=[]
    for p in sorted((root/"data/r05").glob("*.zip")):
        with zipfile.ZipFile(p) as z,z.open(z.namelist()[0]) as f:
            rr=csv.reader(x.decode("utf-8-sig") for x in f)
            n=0; first=None; last=None
            for line in rr:
                if line[0]=="open_time":continue
                time=int(line[0]);price=float(line[1]);assert time%60000==0 and math.isfinite(price) and price>0
                key=time//60000
                assert key not in data,"duplicate index minute"
                assert last is None or key>last
                if first is None:first=key
                last=key;n+=1;data[key]=price
            rows.append(dict(file=p.name,rows=n,first_minute=first,last_minute=last,internal_missing=last-first+1-n))
    pd.DataFrame(rows).to_csv(out/"index_quality.csv",index=False)
    return pd.Series(data,dtype=float).sort_index()

def clock_labels(a,price):
    e=np.array([day_epoch(d)//60 for d in a.day],dtype=np.int64)
    t=e+a.minute.to_numpy()+1
    for d in (0,1,3):
        entry=t+d;exit=entry+10
        a["r"+str(d)]=np.sign(price.reindex(exit).to_numpy()-price.reindex(entry).to_numpy())
    # prior 60 index-return observations, ending signal minute start
    vol=np.log(price).diff().rolling(60).std()
    a["vol"]=vol.reindex(t-1).to_numpy()
    a.loc[a.minute<60,"vol"]=np.nan
    return a

def select_nonoverlap(a):
    chosen=[]
    for day,g in a.groupby("day",sort=True):
        next_allowed=0
        for i,m in zip(g.index,g.minute):
            if m>=next_allowed:
                chosen.append(i);next_allowed=m+13
    return chosen

def make_events(features,price,causal=False):
    a=features.loc[(features.n>=30)&(features.active>=20)&(features.minute+14<1440)].copy()
    a=clock_labels(a,price)
    a["period"]=a.day.map({d:k for k,ds in days().items() for d in ds})
    complete=a[["r0","r1","r3"]].notna().all(axis=1)
    coverage=a.assign(complete=complete).groupby("period").complete.agg(["size","sum"])
    # Legacy mode filters all endpoints before selecting event; causal version only
    # uses this for historical training (frozen fit), then missing settlement is after selection.
    training=a[a.period=="train"]
    training=training[training[["r0","r1","r3"]].notna().all(axis=1)]
    floor=float(training.V.abs().median())
    fit=training[(training.V.abs()>=floor)&(training.C!=0)]
    cuts=np.quantile(fit.V.abs().to_numpy(),[1/3,2/3]); vmed=float(fit.volume.median()); nmed=float(fit.n.median())
    conf=dict(floor=floor,terciles=list(map(float,cuts)),volume_median=vmed,count_median=nmed,vol_median=float(training.vol.median()))
    for name in ["concentration","continuity","response"]:conf[name]=float(fit[name].median())
    if not causal:a=a.loc[complete].copy()
    a=a[(a.V.abs()>=floor)&(a.C!=0)].copy()
    a["against"]=a.V*a.C<0
    a["cell"]=np.searchsorted(cuts,a.V.abs(),side="left")+3*(a.volume>vmed).astype(int)+6*(a.n>nmed).astype(int)+12*(a.V>0).astype(int)
    for name in ["concentration","continuity","response"]:a["high_"+name]=a[name]>=conf[name]
    a["high_vol"]=a.vol>conf["vol_median"]
    a=a.loc[select_nonoverlap(a)].copy()
    if causal:a=a.dropna(subset=["r0","r1","r3"])
    return a,conf,coverage

def stats(y):
    y=np.asarray(y);win=int((y==1).sum());loss=int((y==-1).sum());tie=int((y==0).sum())
    n=len(y);return dict(n=n,win=win,loss=loss,tie=tie,rate=win/(win+loss) if win+loss else np.nan,net=(.8*win-loss)/n if n else np.nan)

def matched(g,delay):
    y=np.sign(g.V)*g["r"+str(delay)]
    ds=sorted(g.day.unique());di={d:i for i,d in enumerate(ds)}
    # Independent aggregation via groupby count, then weighted day bootstrap.
    table=np.zeros((len(ds),24,2,3),dtype=np.int64)
    counts=g.assign(y=y).groupby(["day","cell","against","y"]).size()
    for (d,c,discord,s),n in counts.items():table[di[d],int(c),int(discord),int(s)+1]=n
    weights=np.concatenate([np.ones((1,len(ds)),dtype=np.int64),np.random.default_rng(3101).multinomial(len(ds),np.repeat(1/len(ds),len(ds)),5000)])
    flat=weights@table.reshape(len(ds),-1); z=flat.reshape(len(weights),24,2,3)
    nz=z[:,:,:,0]+z[:,:,:,2]; common=(nz[:,:,0]>0)&(nz[:,:,1]>0)
    w=np.where(common,nz[:,:,1],0);den=w.sum(1)
    rates=np.divide(z[:,:,0,2],nz[:,:,0],out=np.zeros_like(w,dtype=float),where=nz[:,:,0]>0)
    p=(z[:,:,1,2]*common).sum(1)/den;control=(rates*w).sum(1)/den
    present=set(np.flatnonzero(common[0]));mask=g.against & g.cell.isin(present)
    r=dict(delay=delay,days=len(ds),raw=int(g.against.sum()),**stats(y[mask]),cells=len(present),controls=int((~g.against & g.cell.isin(present)).sum()),control=control[0],delta=p[0]-control[0],fixed_up=stats(g.loc[mask,"r"+str(delay)])["rate"])
    r["rate_lo"],r["rate_hi"]=np.quantile(p[1:],[.025,.975]);r["delta_lo"],r["delta_hi"]=np.quantile((p-control)[1:],[.025,.975])
    return r,mask,y

def independent_tables(events,out,suffix=""):
    summary=[];months=[];diag=[];explore=[];periods=[]
    for period,g in events.groupby("period"):
        for d in (0,3,1):
            r,mask,y=matched(g,d);summary.append(dict(period=period,**r))
        events.loc[g.index,"matched"]=mask
        t=g.loc[mask]; y=np.sign(g.V)*g.r1
        for month,h in t.groupby(t.day.str[:7]):
            months.append(dict(period=period,month=month,**stats(y.loc[h.index])))
        if period=="new":
            for kind,bins in [("month",g.day.str[:7]),("half",np.where(g.day<"2026-07","H1","H2"))]:
                for label,h in g.groupby(bins):
                    selected=h.loc[mask.loc[h.index]]
                    controls=h.loc[~h.against & (y.loc[h.index]!=0)]
                    ref=controls.assign(win=y.loc[controls.index]>0).groupby("cell").win.mean()
                    score=selected.loc[y.loc[selected.index]!=0,"cell"].map(ref)
                    common=score.dropna()
                    periods.append(dict(period=label,**stats(y.loc[selected.index]),control=score.mean(),comparable=len(common),common_rate=(y.loc[common.index]>0).mean()))
        for label,b in [("all",t),("H1",t[t.day<"2026-07"]),("H2",t[t.day>="2026-07"])]:
            if period!="new":continue
            groups={"direction":b.V>0,"volume":(b.cell//3)%2==1,"count":(b.cell//6)%2==1,"session":b.minute//480,"volatility":b.high_vol.where(b.vol.notna()),"concentration":b.high_concentration.where(b.concentration.notna()),"continuity":b.high_continuity,"response":b.high_response}
            for name,bins in groups.items():
                for level,h in b.groupby(bins):diag.append(dict(period=label,feature=name,level=level,**stats(y.loc[h.index])))
        con=g.high_concentration&g.concentration.notna();div=g.against;big=g.big*g.small<0
        rules=dict(volume=y,count=np.sign(g.C)*g.r1,discord=y[div],agree=y[~div],high_share=y[con],discord_high=y[div&con],persistent=y[g.high_continuity],low_response=y[~g.high_response],big_vs_small=(np.sign(g.big)*g.r1)[big],big_weak=(np.sign(g.big)*g.r1)[big&~g.high_response&(g.big*g.V>0)])
        for name,z in rules.items():explore.append(dict(period=period,rule=name,**stats(z)))
    for name,rows in [("summary",summary),("monthly",months),("diagnostics",diag),("explore",explore),("periods",periods)]:
        pd.DataFrame(rows).to_csv(out/f"independent_{name}{suffix}.csv",index=False,float_format="%.12g")
    events.to_csv(out/f"independent_events{suffix}.csv.gz",index=False,compression={"method":"gzip","mtime":0})

def main():
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path);parser.add_argument("out",type=Path);args=parser.parse_args()
    root=args.root.resolve();out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    a=quality_and_features(root,out);p=index_prices(root,out)
    events,conf,cov=make_events(a,p);print(conf,flush=True)
    (out/"independent_thresholds.json").write_text(json.dumps(conf,indent=2)+"\n")
    cov.to_csv(out/"eligible_coverage.csv")
    independent_tables(events,out)
    causal,_,_=make_events(a,p,causal=True)
    independent_tables(causal,out,"_causal")
if __name__=="__main__":main()
