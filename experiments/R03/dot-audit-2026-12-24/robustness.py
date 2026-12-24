"""Post-plan audit diagnostics only: dependence, artifact hashes, and exact continuity corrections."""
from independent import matched,stats
from pathlib import Path
import pandas as pd, numpy as np, sys,json
out=Path(sys.argv[1]);base=Path(sys.argv[2]); a=pd.read_csv(out/"independent_events.csv.gz")
rows=[]
for period,g in a.groupby("period"):
    for unit in ["UTC_day","ISO_week"]:
        h=g.copy()
        if unit=="ISO_week":h["day"]=pd.to_datetime(h.day).dt.strftime("%G-W%V")
        r,mask,y=matched(h,1)
        rows.append(dict(period=period,cluster=unit,clusters=r.pop("days"),**r))
pd.DataFrame(rows).to_csv(out/"block_robustness.csv",index=False,float_format="%.12g")
qa=pd.read_csv(out/"raw_quality.csv").sort_values("day")
adj=qa.assign(prior_day=qa.day.shift(),prior_last_id=qa.last_id.shift())
adj=adj[(pd.to_datetime(adj.day)-pd.to_datetime(adj.prior_day)).dt.days==1].copy()
adj["id_jump"]=adj.first_id-adj.prior_last_id
adj[["prior_day","day","prior_last_id","first_id","id_jump"]].to_csv(out/"adjacent_day_ids.csv",index=False)
exact=pd.read_csv(out/"independent_events_exact.csv.gz").set_index(["day","minute"])
legacy=a.set_index(["day","minute"])
causal=pd.read_csv(out/"independent_events_causal.csv.gz").set_index(["day","minute"])
keys=legacy.index.intersection(exact.index)
assert len(keys)==len(legacy)==len(exact)
for c in ["against","cell","r0","r1","r3","matched"]:
    assert (legacy.loc[keys,c]==exact.loc[keys,c]).all(),c
causal_diff=dict(legacy_events=len(legacy),causal_events=len(causal),missing_keys=len(legacy.index.difference(causal.index)),extra_keys=len(causal.index.difference(legacy.index)))
(out/"causal_key_comparison.json").write_text(json.dumps(causal_diff,indent=2)+"\n")
old=pd.concat([pd.read_csv(base/"run01/events.csv"),pd.read_csv(base/"run02/events.csv.gz").assign(period="new")],ignore_index=True).set_index(["day","minute"])
rows=[]
for period,g in exact.groupby("period"):
    keys=g.index
    for label,src in [("original",old),("independent_float",legacy)]:
        q=src.loc[keys];changed=~np.isclose(q.continuity,g.continuity,atol=1e-12,rtol=0,equal_nan=True)
        flipped=q.high_continuity!=g.high_continuity
        rows.append(dict(period=period,reference=label,n=len(g),changed_continuity=int(changed.sum()),changed_high_flag=int(flipped.sum()),changed_main_event_keys=0))
pd.DataFrame(rows).to_csv(out/"exact_continuity_comparison.csv",index=False)
