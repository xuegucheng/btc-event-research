"""Offline C1 parameter grid. Run discovery before testing."""
import sys
from pathlib import Path
from itertools import product
import hashlib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"run01"))
import backtest as bt

PARAMS = list(product((15,30,60,120,240),(1.5,2,2.5,3,3.5,4),
                      ("both","up","down"),("all","first","repeat")))
BASE = (60,2,"both","all")
BE = 5/9


def key(v):
    return "%03d-%02d-%s-%s"%(v[0],v[1]*10,v[2],v[3])


def replay(minutes, result):
    # Confirmation at t+2, expiry at t+13. All t are multiples of five.
    out = []
    day = free = -1
    balance = 10000
    for i,t in enumerate(minutes.tolist()):
        if t<free:
            continue
        if day!=t//1440:
            day = t//1440
            losses = trades = 0
        if losses>=3 or trades>=8 or balance<10:
            continue
        out.append(i)
        free = t+11
        trades += 1
        losses = losses+1 if result[i]<0 else 0
        balance += 8 if result[i]>0 else -10 if result[i]<0 else 0
    return np.asarray(out,dtype=int)


def extra_prices():
    manifest = pd.read_csv(bt.ROOT/"experiments/R06/run01/manifest.csv")
    series = []
    for r in manifest.itertuples():
        if not r.stamp.startswith(("2023","2026-12")) or r.sha256=="404":
            continue
        path = bt.ROOT/"data/r06"/f"index-{r.stamp}.zip"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
        a = pd.read_csv(path,compression="zip",usecols=[0,1])
        series.append(pd.Series(a.iloc[:,1].values,index=pd.to_datetime(a.iloc[:,0],unit="ms")))
    p = pd.concat(series)
    return p[~p.index.duplicated()].sort_index()


def run_period(raw,period,params,extra=False):
    p = raw.price
    days = len(p)//1440
    grid = p.index[::5]
    idx = np.arange(0,len(p),5)
    if extra:
        eligible = (p.rolling(68).count().shift(-2).iloc[::5].to_numpy()==68)&(idx+15<len(p))
    else:
        eligible = grid.isin(bt.signals(raw).index)
    move = np.sign(p.shift(-13)-p.shift(-3)).iloc[::5].to_numpy()
    daily = np.zeros((days,len(params),3),dtype=int)
    rows,logs = [],[]
    prior = None
    for col,v in enumerate(params):
        n,k,direction,kind = v
        if prior!=n:
            ref = p.shift(5).rolling(n)
            gap = (ref.mean()-p).iloc[::5].to_numpy()
            sd = ref.std().iloc[::5].to_numpy()
            good = np.isfinite(gap)&(sd>0)
            prev_ok = np.r_[False,good[:-1]]
            prior = n
        valid = good&eligible
        side = np.where(good&(np.abs(gap)>=sd*k),np.sign(gap),0).astype(int)
        if kind!="all":
            same = side==np.r_[0,side[:-1]]
            valid = valid&prev_ok
            valid_signal = valid&(same if kind=="repeat" else ~same)
        else:
            valid_signal = valid
        want = side!=0 if direction=="both" else side==(1 if direction=="up" else -1)
        candidates = np.flatnonzero(valid_signal&want)
        y = side[candidates]*move[candidates]
        assert np.isfinite(y).all()
        chosen = candidates[replay(idx[candidates],y)]
        outcome = (side[chosen]*move[chosen]).astype(int)
        code = key(v)
        g = pd.DataFrame(dict(period=period,code=code,minute=idx[chosen],side=side[chosen],
                              result=outcome,pnl=np.select([outcome>0,outcome<0],[8,-10],default=0),
                              underlying=move[chosen].astype(int)))
        logs.append(g[["period","code","minute","side","result"]])
        np.add.at(daily[:,col,:],idx[chosen]//1440,np.column_stack([outcome>0,outcome!=0,g.pnl]))
        rows.append(dict(period=period,code=code,window=n,k=k,direction=direction,kind=kind,
                         days=days,eligible=int(valid.sum()),candidates=len(candidates),
                         coverage=len(g)/valid.sum(),daily=len(g)/days,**bt.metrics(g)))
    log = pd.concat(logs,ignore_index=True)
    if not extra:
        old = pd.read_csv(HERE.parent/"run02/ledger.csv.gz",parse_dates=["t"])
        old = old[(old.strategy=="C1")&(old.period==period)&(old.action=="trade")]
        base = log[log.code==key(BASE)]
        np.testing.assert_array_equal(grid[base.minute//5],old.t)
        np.testing.assert_array_equal(base.result,old.result)
        np.testing.assert_array_equal(base.side,old.side)
    month = p.index[::1440].month
    monthly = []
    for m in np.unique(month):
        values = daily[month==m].sum(axis=0)
        for v,(w,c,net) in zip(params,values):
            monthly.append(dict(period=period,month=f"{grid[0].year}-{m:02}",code=key(v),
                                win=w,loss=c-w,pnl=net,rate=w/c if c else np.nan))
    return pd.DataFrame(rows),pd.DataFrame(monthly),log,daily


def save(items,tag):
    for col,name in enumerate(("summary","monthly","ledger")):
        df = pd.concat([item[col] for item in items])
        if name=="ledger":
            df.to_csv(HERE/f"{tag}_{name}.csv.gz",index=False,compression={"method":"gzip","mtime":0})
        else:
            df.to_csv(HERE/f"{tag}_{name}.csv",index=False)


def discover(raw):
    parts = [run_period(raw.loc[str(yr)],label,PARAMS) for yr,label in [(2024,"train"),(2025,"validation")]]
    save(parts,"dev")
    a,b = [p[0].set_index("code") for p in parts]
    scores = pd.DataFrame(dict(floor_rate=np.minimum(a.rate,b.rate),count=a.win+a.loss+b.win+b.loss,
                               minimum=np.minimum(a.win+a.loss,b.win+b.loss)))
    ranked = scores[scores.minimum>=200].reset_index().sort_values(["floor_rate","count","code"],
                                                                   ascending=[False,False,True])
    ranked.to_csv(HERE/"ranking.csv",index=False)
    print(ranked.head(3))


if __name__=="__main__":
    bt.HERE = HERE
    raw,_ = bt.data()
    assert (HERE/"inputs.csv").read_bytes()==(HERE.parent/"run01/inputs.csv").read_bytes()
    discover(raw)
