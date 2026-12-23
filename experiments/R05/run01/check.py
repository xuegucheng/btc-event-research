from fetch import HERE,ROOT,MONTHS
import pandas as pd
import numpy as np
import hashlib
for r in pd.read_csv(HERE/"manifest.csv").itertuples():
    if r.sha256!="404":
        assert hashlib.sha256((ROOT/f"BTCUSDT-1m-{r.stamp}.zip").read_bytes()).hexdigest()==r.sha256
p=pd.concat(pd.read_csv(ROOT/f"BTCUSDT-1m-{m}.zip",usecols=[0,1]) for m in MONTHS[-5:])
p.index=pd.to_datetime(p.open_time,unit="ms")
p=p.open.sort_index()
assert p.index.equals(pd.date_range("2026-07-01","2026-12-01",freq="min",inclusive="left"))
b=pd.read_csv(HERE/"events.csv",parse_dates=["utc"])
a=b[b.period=="holdout"].set_index("utc")
ids=[]
i=5
while i+15<len(p):
    if p.iloc[i]/p.iloc[i-5]-1<=-0.0023471560562991376:
        ids.append(i)
        i+=15
    else:
        i+=5
ids=np.array(ids)
assert a.index.equals(p.index[ids])
for d in [1,5]:
    np.testing.assert_array_equal(np.sign(p.values[ids+d+10]-p.values[ids+d]),a["w"+str(d)])
print(pd.crosstab(a.w1,a.w5))
s=pd.read_csv(HERE/"summary.csv")
m=pd.read_csv(HERE/"monthly.csv")
for r in s.itertuples():
    rows=m[(m.period==r.period)&(m.wait==r.wait)]
    for k in ["n","win","loss","tie"]:
        assert getattr(r,k)==rows[k].sum()
g=pd.read_csv(HERE/"grid.csv")
assert g.groupby("period").size().eq(480).all()
print(g[(g.group=="large")&(g.wait==5)&(g.horizon==10)][["period","n","rate"]])
print(g[(g.group=="all")&(g.side==1)&(g.shock==5)&(g.wait==2)&(g.horizon==5)][["period","n","rate"]])
