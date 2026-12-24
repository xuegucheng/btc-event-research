"""Correct sign of exact-zero second net volume; no rule/threshold search."""
from independent import *
import pyarrow.csv as arrow
from pathlib import Path
import sys, time
def exact_minute_continuity(path,day):
    with zipfile.ZipFile(path) as z,z.open(z.namelist()[0]) as f:
        t=arrow.read_csv(f,read_options=arrow.ReadOptions(autogenerate_column_names=True,use_threads=False),
                    convert_options=arrow.ConvertOptions(include_columns=["f0","f2","f5","f6"],column_types={"f0":pa.int64(),"f2":pa.float64(),"f5":pa.int64(),"f6":pa.bool_()}))
    ids,qty,ts,maker=[c.to_numpy() for c in t.columns]
    if (np.diff(ids)<=0).any():
        # independently validated byte-identical records; recheck exact duplicates
        d,_=clean(raw(path),path);qty=d["qty"];ts=d["time"];maker=d["maker"];ids=d["id"]
    assert (np.diff(ids)==1).all() and (np.diff(ts)>=0).all()
    sec,unit=seconds_for_day(ts,day)
    scaled=qty*1e8;rounded=np.rint(scaled)
    assert np.max(np.abs(scaled-rounded))<.001, "not exact 1e-8 BTC grid"
    vals=rounded.astype(np.int64)*np.where(maker,-1,1)
    starts=np.r_[0,np.flatnonzero(sec[1:]!=sec[:-1])+1]
    sm=sec[starts]//60; sec_net=np.add.reduceat(vals,starts)
    mstarts=np.r_[0,np.flatnonzero(sm[1:]!=sm[:-1])+1]
    net=np.zeros(1440,dtype=np.int64);net[sm[mstarts]]=np.add.reduceat(sec_net,mstarts)
    good=grouped_sum(sm,(np.sign(net)[sm]*sec_net>0).astype(float),1440)
    active=grouped_sum(sm,np.ones(len(sm)),1440)
    with np.errstate(invalid="ignore"): cont=good/active
    return cont, int((sec_net==0).sum()), float(np.max(np.abs(scaled-rounded)))
def main():
    root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve()
    cache=out/"exact_continuity";cache.mkdir(exist_ok=True)
    complete=[]
    for d in sorted(sum(days().values(),[])):
        path=root/"data/r03"/f"{d}.zip"
        q=cache/f"{d}.npz"
        if not q.exists():
            deadline=time.monotonic()+900
            while not path.exists():
                if time.monotonic()>deadline:raise FileNotFoundError(path)
                time.sleep(2)
            cont,n,residual=exact_minute_continuity(path,d)
            np.savez(q,continuity=cont,balanced_seconds=n,max_grid_residual=residual)
        complete.append(d)
        if len(complete)%20==0:print("exact continuity days",len(complete),flush=True)
    # wait for full independently rebuilt minute features (no author cache)
    independent_dir=out/"independent_features"
    deadline=time.monotonic()+900
    while not all((independent_dir/f"{d}.json").exists() for d in complete):
        if time.monotonic()>deadline:raise TimeoutError("independent features")
        time.sleep(2)
    a=[];rows=[]
    for d in complete:
        f=pd.read_parquet(independent_dir/f"{d}.parquet")
        q=np.load(cache/f"{d}.npz")
        exact=q["continuity"];before=f.continuity.to_numpy()
        bad=~np.isclose(exact,before,atol=1e-12,rtol=0,equal_nan=True)
        rows.append(dict(day=d,balanced_seconds=int(q["balanced_seconds"]),changed_minutes=int(bad.sum()),max_grid_residual=float(q["max_grid_residual"])))
        f["continuity"]=exact;a.append(f)
    pd.DataFrame(rows).to_csv(out/"exact_continuity_quality.csv",index=False)
    a=pd.concat(a,ignore_index=True);p=index_prices(root,out)
    events,conf,cov=make_events(a,p)
    (out/"exact_thresholds.json").write_text(json.dumps(conf,indent=2)+"\n")
    independent_tables(events,out,"_exact")
if __name__=="__main__":main()
