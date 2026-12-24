"""Strict report of original published vs separately replayed vs independent results."""
import json, hashlib, sys
from pathlib import Path
import pandas as pd
import numpy as np
base=Path(sys.argv[1]); replay=Path(sys.argv[2]); out=Path(sys.argv[3])
summary=[];details=[];hashes=[]
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return pd.read_csv(p)
def pair(name,a,b,keys,atol,strict):
    ka=a.set_index(keys);kb=b.set_index(keys)
    assert ka.index.is_unique and kb.index.is_unique,(name,keys)
    absent=ka.index.difference(kb.index);extra=kb.index.difference(ka.index);common=ka.index.intersection(kb.index)
    for x in absent:details.append(dict(comparison=name,key=str(x),column="event_key",original="present",observed="absent"))
    for x in extra:details.append(dict(comparison=name,key=str(x),column="event_key",original="absent",observed="present"))
    field_count=0;mismatch=0;max_abs=0.0
    for c in sorted(set(ka.columns)&set(kb.columns)):
        l=ka.loc[common,c];r=kb.loc[common,c];field_count+=len(l)
        if pd.api.types.is_numeric_dtype(l.dtype) and pd.api.types.is_numeric_dtype(r.dtype):
            x=l.astype(float).to_numpy();y=r.astype(float).to_numpy()
            ok=np.isclose(x,y,atol=0 if c in strict else atol,rtol=0,equal_nan=True)
            diff=np.abs(x-y);valid=np.isfinite(diff)
            if valid.any():max_abs=max(max_abs,float(diff[valid].max()))
        else:
            ok=(l==r).to_numpy() | (l.isna()&r.isna()).to_numpy()
        bad=np.flatnonzero(~ok);mismatch+=len(bad)
        for i in bad:details.append(dict(comparison=name,key=str(common[i]),column=c,original=l.iloc[i],observed=r.iloc[i]))
    summary.append(dict(comparison=name,original_rows=len(a),observed_rows=len(b),common_rows=len(common),missing_keys=len(absent),extra_keys=len(extra),fields_checked=field_count,mismatched_fields=mismatch,max_abs_numeric=max_abs))
def replay_pair(run,f,keys,precision,strict):
    p=base/run/f;q=replay/f"experiments/R03/{run}"/f
    if not q.exists():return
    hashes.append(dict(run=run,file=f,original_sha256=digest(p),replayed_sha256=digest(q),byte_equal=digest(p)==digest(q)))
    pair(run+" replay "+f,read(p),read(q),keys,precision,strict)
strict=set("day minute period delay days raw n win loss tie cells controls against cell matched matched_test r0 r1 r3 comparable active".split())
for run in ("run01","run02"):
    files=[("events.csv" if run=="run01" else "events.csv.gz",["day","minute"],1e-10),("summary.csv",["period","delay"] if run=="run01" else ["delay"],5e-8 if run=="run01" else 5e-9),("manifest.csv",["day"],0)]
    if run=="run01":files += [("monthly.csv",["period","month"],5e-8),("explore.csv",["period","rule"],5e-8)]
    else:files += [("periods.csv",["period"],5e-9),("diagnostics.csv",["period","feature","level"],5e-9),("repairs.csv",["day"],0)]
    for f,k,tol in files:replay_pair(run,f,k,tol+1e-14,strict)

events=read(out/"independent_events.csv.gz")
summary_i=read(out/"independent_summary.csv")
for run in ("run01","run02"):
    p=base/run/("events.csv" if run=="run01" else "events.csv.gz");old=read(p)
    ev=events[events.period.ne("new") if run=="run01" else events.period.eq("new")].copy()
    if run=="run01":ev=ev.rename(columns={"matched":"matched_test"});ev=ev.drop(columns=[c for c in ["vol","high_vol"] if c in ev])
    else:ev["result"]=np.sign(ev.V)*ev.r1;ev=ev.drop(columns=["period"])
    pair(run+" independent events",old,ev,["day","minute"],1e-8,strict)
    sr=summary_i[summary_i.period.ne("new") if run=="run01" else summary_i.period.eq("new")].copy()
    if run=="run02":sr=sr.drop(columns="period")
    pair(run+" independent summary",read(base/run/"summary.csv"),sr,["period","delay"] if run=="run01" else ["delay"],5.1e-8 if run=="run01" else 5.1e-9,strict)
    if run=="run01":
        for f,keys in [("monthly",["period","month"]),("explore",["period","rule"])]:
            q=read(out/f"independent_{f}.csv");q=q[q.period.ne("new")]
            pair(run+" independent "+f,read(base/run/(f+".csv")),q,keys,5.1e-8,strict)
    else:
        for f,keys in [("periods",["period"]),("diagnostics",["period","feature","level"])]:
            pair(run+" independent "+f,read(base/run/(f+".csv")),read(out/f"independent_{f}.csv"),keys,5.1e-9,strict)
pd.DataFrame(summary).to_csv(out/"comparisons.csv",index=False)
pd.DataFrame(details,columns=["comparison","key","column","original","observed"]).to_csv(out/"differences.csv",index=False)
pd.DataFrame(hashes).to_csv(out/"replay_hashes.csv",index=False)
print(pd.DataFrame(summary).to_string(index=False))

daily=[]
for run in ["run01","run02"]:
    f="events.csv" if run=="run01" else "events.csv.gz"
    original=read(base/run/f)
    regenerated=read(replay/f"experiments/R03/{run}"/f)
    independent=events[events.period.ne("new") if run=="run01" else events.period.eq("new")]
    marker="matched_test" if run=="run01" else "matched"
    for day,o in original.groupby("day"):
        r=regenerated[regenerated.day==day];i=independent[independent.day==day]
        indexes=[df.set_index("minute") for df in (o,r,i)]
        key=indexes[0].index
        rec=dict(run=run,day=day,archived_events=len(o),replayed_events=len(r),independent_events=len(i))
        for label,x in zip(["replay","independent"],indexes[1:]):
            common=key.intersection(x.index); rec[label+"_missing"]=len(key.difference(x.index));rec[label+"_extra"]=len(x.index.difference(key))
            rec[label+"_direction_diff"]=int((np.sign(indexes[0].loc[common,"V"])!=np.sign(x.loc[common,"V"])).sum())
            rec[label+"_outcome_diff"]=sum(int((indexes[0].loc[common,"r"+str(d)]!=x.loc[common,"r"+str(d)]).sum()) for d in (0,1,3))
            rec[label+"_main_selection_diff"]=int((indexes[0].loc[common,marker]!=x.loc[common,"matched" if label=="independent" else marker]).sum())
        for label,df,col in [("archived",o,marker),("replay",r,marker),("independent",i,"matched")]:
            a=df[df[col]]; outcome=np.sign(a.V)*a.r1
            rec[label+"_win"]=int((outcome==1).sum());rec[label+"_loss"]=int((outcome==-1).sum());rec[label+"_tie"]=int((outcome==0).sum())
        daily.append(rec)
pd.DataFrame(daily).to_csv(out/"daily_comparison.csv",index=False)
