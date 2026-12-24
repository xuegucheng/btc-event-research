"""Predeclared known product-closed days sensitivity; not a newly optimized signal."""
from independent import matched, stats
from pathlib import Path
import sys,pandas as pd,numpy as np
out=Path(sys.argv[1]); a=pd.read_csv(out/"independent_events.csv.gz")
a=a[a.period=="new"].copy()
closed={"2026-01-17","2026-01-18","2026-01-19","2026-01-24","2026-01-25"}
assert closed<=set(a.day)
rows=[]
for label,g in [("original_proxy",a),("known_closures_excluded",a[~a.day.isin(closed)])]:
    for delay in (0,3,1):
        r,_,_=matched(g,delay);rows.append(dict(scenario=label,**r))
pd.DataFrame(rows).to_csv(out/"known_closures.csv",index=False,float_format="%.12g")
r=[]
for day,g in a[a.day.isin(closed)].groupby("day"):
    r.append(dict(day=day,candidate_count=len(g),**stats(np.sign(g.V[g.against])*g.r1[g.against])))
pd.DataFrame(r).to_csv(out/"closed_day_events.csv",index=False)
