"""Independent checks of the holdout using exact minute endpoints."""
from pathlib import Path
import pandas as pd
import numpy as np

here=Path(__file__).resolve().parent
events=pd.read_csv(here/"events.csv",parse_dates=["utc"]).set_index("utc")
prices=pd.concat(pd.read_csv(f,usecols=[0,1]) for f in Path("data/r02/index").glob("*2026*.zip"))
prices.index=pd.to_datetime(prices.open_time,unit="ms")
assert prices.index.is_unique and len(prices)==181*1440
summary=pd.read_csv(here/"summary.csv")
for r in summary[summary.year==2026].itertuples():
    a=events[(events.index.year==2026)&(events.side==r.side)].copy()
    start=a.index+np.timedelta64(r.delay,"m")
    a["win"]=np.sign(prices.open.loc[start+np.timedelta64(10,"m")].values-prices.open.loc[start].values)*r.side
    assert not (a.win==0).any()
    test=a[a.weak]
    assert len(test)==r.n and (test.win>0).sum()==r.win
    ref=a[~a.weak].groupby("cell").win.apply(lambda y:(y>0).mean())
    np.testing.assert_allclose(test.cell.map(ref).mean(),r.control,atol=1e-6)
    print(r.side,r.delay,len(test),len(a)-len(test))
