"""Offline R08. All signal times use UTC minutes."""
from pathlib import Path
import hashlib
import zipfile
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CUT = .0023471560562991376
PERIODS = {"train": ("2024-01-01","2025-01-01"),
           "validation": ("2025-01-01","2026-01-01"),
           "test": ("2026-01-01","2026-12-01")}


def data():
    grid = pd.date_range("2024-01-01","2026-12-01",freq="min",inclusive="left")
    out = pd.DataFrame(index=grid,columns=["price","flow"],dtype=float)
    records = []
    for label, kind in (("R06","index"),("R04","perp")):
        manifest = pd.read_csv(ROOT/f"experiments/{label}/run01/manifest.csv")
        for r in manifest.itertuples():
            if r.kind!=kind or not "2024"<=r.stamp<"2026-12" or r.sha256=="404":
                continue
            path = ROOT/"data"/label.lower()/f"{kind}-{r.stamp}.zip"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
            records.append([str(path.relative_to(ROOT).as_posix()),r.sha256])
            with zipfile.ZipFile(path) as z:
                skip = int(z.open(z.namelist()[0]).read(1)==b"o")
            cols = [0,1] if kind=="index" else [0,5,9]
            x = pd.read_csv(path,header=None,skiprows=skip,usecols=cols)
            x.index = pd.to_datetime(x[0],unit="ms")
            assert x.index.is_unique and x.index.floor("min").equals(x.index)
            if kind=="index":
                assert (x[1]>0).all()
                out.loc[x.index,"price"] = out.loc[x.index,"price"].fillna(x[1])
            else:
                assert x[9].between(0,x[5]).all()
                out.loc[x.index,"flow"] = (2*x[9]-x[5]).where(x[5]>0)
    source = ROOT/"experiments/R02/run01/events.csv"
    records.append([source.relative_to(ROOT).as_posix(),hashlib.sha256(source.read_bytes()).hexdigest()])
    pd.DataFrame(records,columns=["path","sha256"]).to_csv(HERE/"inputs.csv",index=False)
    oi = pd.read_csv(source,parse_dates=["utc"])
    return out, oi.loc[(oi.side==1)&oi.weak,"utc"]


def signals(raw):
    p = raw.price
    f = raw.flow
    a = pd.DataFrame(index=raw.index[::5])
    for n in (-65,-5,0,1,2,3,5,13,15):
        a[f"p{n}"] = p.shift(-n)
    a["rv"] = p.pct_change(fill_method=None).pow(2).rolling(60).sum().shift(5).pow(.5)
    a["mean"] = p.shift(5).rolling(60).mean()
    a["sd"] = p.shift(5).rolling(60).std()
    a["before"] = f.rolling(5).sum().shift(1).round(8)
    a["after"] = f.rolling(2).sum().shift(-1).round(8)
    a = a[(p.rolling(68).count().shift(-2).reindex(a.index)==68)].dropna().copy()
    a["shock"] = a.p0/a["p-5"]-1
    a["trend"] = a["p-5"]/a["p-65"]-1
    a["strength"] = a.trend.abs()/a.rv.where(a.rv>0)
    a["pullback"] = -a.shock/a.trend.where(a.trend!=0)
    a["A"] = ((a.shock<=-CUT)&(a.before<0)&(a.after>a.before/5)&
              (a.p2>a.p0)&(a.p2>=a.p1)).astype(int)
    side = np.sign(a.trend)
    confirm = a.p2-a.p0
    a["B"] = np.where((a.strength>=1.5)&a.pullback.between(.2,.6)&
                       (side*confirm>0)&(side*a.after>0),side,0).astype(int)
    gap = a["mean"]-a.p0
    side = np.sign(gap)
    a["C"] = np.where((a.strength<=.5)&(a.sd>0)&(gap.abs()>=2*a.sd)&
                       (side*confirm>0)&(side*(a["mean"]-a.p2)>0)&
                       (side*a.after>0),side,0).astype(int)
    return a


def execute(a, name, offset):
    cand = a.loc[a[name]!=0].copy()
    cand["side"] = cand[name]
    cand["entry"] = cand[f"p{offset}"]
    cand["exit"] = cand[f"p{offset+10}"]
    cand["underlying"] = np.sign(cand.exit-cand.entry).astype(int)
    cand["result"] = cand.side*cand.underlying
    cand["pnl"] = cand.result.map({1:8,0:0,-1:-10})
    free, balance, day = -1, 10000, None
    reasons = []
    for t, pnl in cand.pnl.items():
        minute = t.value//60_000_000_000
        today = (minute+2)//1440
        if today!=day:
            day, n, losses = today, 0, 0
        if minute+2 < free:
            reason = "overlap"
        elif n>=8:
            reason = "cap"
        elif losses>=3:
            reason = "stop"
        elif balance<10:
            reason = "funds"
        else:
            reason = "trade"
            free = minute+offset+10
            balance += pnl
            n += 1
            losses = losses+1 if pnl<0 else 0
        reasons.append(reason)
    cand["action"] = reasons
    cand["strategy"] = name
    cand["offset"] = offset
    cand["equity"] = 10000+cand.pnl.where(cand.action=="trade",0).cumsum()
    return cand


def metrics(b):
    y = b.pnl.to_numpy()
    n = len(y)
    win,loss = int((y>0).sum()),int((y<0).sum())
    equity = np.r_[10000,10000+y.cumsum()]
    high = np.maximum.accumulate(equity)
    streak = worst = 0
    for v in y:
        streak = streak+1 if v<0 else 0
        worst = max(worst,streak)
    return dict(n=n,win=win,loss=loss,tie=n-win-loss,rate=win/(win+loss) if win+loss else np.nan,
                pnl=y.sum(),avg=y.mean() if n else np.nan,streak=worst,
                dd=(high-equity).max(),dd_pct=(1-equity/high).max(),
                long=int((b.side==1).sum()),always_up=int((b.underlying==1).sum()))


def interval(b,start,days):
    daily = np.zeros((days,2))
    ix = (b.index.normalize()-start).days.to_numpy()
    np.add.at(daily[:,0],ix,b.pnl)
    np.add.at(daily[:,1],ix,1)
    rng = np.random.default_rng(8101)
    draws = rng.multinomial(days,np.full(days,1/days),10000)@daily
    valid = draws[draws[:,1]>0]
    lo,hi = np.quantile(valid[:,0]/valid[:,1],[.025/3,1-.025/3]) if len(valid) else (np.nan,np.nan)
    return dict(valid=len(valid),lo=lo,hi=hi)


def run():
    data_all, oi = data()
    rows, months, logs = [], [], []
    for label,(lo,hi) in PERIODS.items():
        raw = data_all[(data_all.index>=lo)&(data_all.index<hi)]
        a = signals(raw)
        print(label,raw.isna().sum().to_dict(),len(a))
        a["A_OI"] = a.A*a.index.isin(oi)
        for name in ("A","B","C","A_OI"):
            end = min(hi,"2026-07-01") if name=="A_OI" else hi
            times = pd.date_range(lo,end,freq="D",inclusive="left")
            subset = a[a.index<pd.Timestamp(end)-pd.offsets.Minute(15)]
            for offset in (3,5):
                log = execute(subset,name,offset)
                log["period"] = label
                logs.append(log)
                b = log[log.action=="trade"]
                info = dict(period=label,strategy=name,offset=offset)
                rows.append(dict(**info,days=len(times),eligible=len(subset),candidates=len(log),
                                 overlap=(log.action=="overlap").sum(),stop=(log.action=="stop").sum(),
                                 cap=(log.action=="cap").sum(),daily=len(b)/len(times),
                                 coverage=len(b)/len(subset),**metrics(b),**interval(b,times[0],len(times))))
                for m in times.to_period("M").unique():
                    g = b[b.index.to_period("M")==m]
                    months.append(dict(**info,month=str(m),**metrics(g)))
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",
                           compression={"method":"gzip","mtime":0})
    for name,items in (("summary",rows),("monthly",months)):
        pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)


if __name__=="__main__":
    run()
