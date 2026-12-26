"""R16 portfolio and timing replay."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R15/run01"))
from study15 import source, boot, DATES, bt, np, pd

WINDOWS = [(100,300)]+[(n,m) for n in (75,100,125) for m in (225,300,375) if (n,m)!=(100,300)]


def data():
    f,s,_ = source()
    h = pd.read_csv(EX/"R12/run01/pool.csv.gz",index_col="t",parse_dates=True)
    a = h.loc[f.index,["p"+str(i) for i in range(3,17)]].copy()
    a["C1"] = 1
    a["X"] = f.bin_direct==5
    a["Y"] = f.bin_joint==5
    a["I"] = a.X & a.Y
    a["U"] = a.X | a.Y
    a["pressure"] = f.bin_pressure==5
    cs = np.r_[0,((h.p6>h.p3)&(h.p13>h.p3)).cumsum()]
    end = (h.index+np.timedelta64(13,"m")).searchsorted(a.index+np.timedelta64(2,"m"))
    assert end.min()>=500
    for n,m in WINDOWS:
        a[f"w{n}_{m}"] = (cs[end]-cs[end-n])*m >= (cs[end-n]-cs[end-n-m])*n
    assert (a.w100_300 & a.pressure).equals(s.D)
    return a


def account(g,d=3):
    z = g.dropna(subset=[f"p{d}",f"p{d+10}"])
    log = bt.execute(z,"C1",d)
    return log,log[log.action=="trade"]


def interval(p):
    return np.isfinite(p).sum(),*np.nanquantile(p,[.025/48,1-.025/48])


def paths(g,period,name):
    base = np.sign(g.p13-g.p3)
    for d in (3,4,5,6):
        pairs = [(d,d+10)]+([] if d==3 else [(d,13),(3,d+10)])
        for i,j in pairs:
            y = np.sign(g[f"p{j}"]-g[f"p{i}"])
            ok = y.notna() & base.notna()
            yield dict(period=period,rule=name,entry=i,exit=j,n=ok.sum(),
                       win=(ok&(y>0)).sum(),rate=(y[ok&(y!=0)]>0).mean(),
                       lost=(ok&(base>0)&(y<=0)).sum(),gained=(ok&(base<=0)&(y>0)).sum())


def main():
    a = data()
    a.to_csv(HERE/"signals.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    old = pd.read_csv(EX/"R15/run01/summary.csv")
    rng = np.random.default_rng(16101)
    rows,monthly,logs,detail,diffs,repriced = [],[],[],[],[],[]
    for period,(start,end) in DATES.items():
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        f = a[(a.index>=start)&(a.index<end)]
        estimates,original = {},{}
        for n,m,d in [(i,j,3) for i,j in WINDOWS]+[(100,300,i) for i in (4,5,6)]:
            mask = f.pressure&f[f"w{n}_{m}"]
            for k in "XYIU":
                key = dict(period=period,rule=k,recent=n,prior=m,delay=d)
                g = f[mask&f[k]]
                log,b = account(g,d)
                logs.append(log[["entry","exit","result","action","equity"]].assign(**key))
                met = bt.metrics(b)
                profit = []
                for month in days.to_period("M").unique():
                    h = b[b.index.to_period("M")==month]
                    monthly.append(dict(**key,month=str(month),**bt.metrics(h)))
                    profit.append(h.pnl.sum())
                p = boot(b,monday,weights)
                valid,lo,hi = interval(p)
                rows.append(dict(**key,**met,valid=valid,lo=lo,hi=hi,missing=len(g)-len(log),
                    candidates=len(log),raw=(log.result[log.result!=0]>0).mean(),coverage=len(log)/len(f),
                    per_day=len(b)/(days.weekday<5).sum(),green=sum(x>0 for x in profit),
                    without_best=sum(profit)-max(profit)))
                if (n,m)!=(100,300):
                    continue
                if d==3:
                    original[k] = b
                    if k in "XY":
                        ref = old[(old.period==period)&(old.parent==dict(X="A",Y="C")[k])&(old.rule=="D")].iloc[0]
                        assert len(log)==ref.candidates
                        assert all(met[j]==ref[j] for j in ["win","loss","n","dd","pnl"])
                    detail.extend(paths(g,period,k))
                    if k in "XY":
                        detail.extend(paths(g[~g.I],period,k+"_only"))
                held = original[k]
                # Diagnostic only. Keeping the old trades may violate the new holding constraint.
                y = np.sign(held[f"p{d+10}"]-held[f"p{d}"])
                money = y.map({1:8,-1:-10,0:0}).sum()
                repriced.append(dict(**key,original_n=len(y),repriced_win=(y>0).sum(),
                    repriced_pnl=money,price_delta=money-held.pnl.sum(),
                    risk_delta=met["pnl"]-money,retained=b.index.isin(held.index).sum(),
                    replay_n=len(b),replay_pnl=met["pnl"]))
                estimates[k,d] = p,met["rate"]
                for other in (["X","Y"] if d==3 and k in "IU" else [k] if d!=3 else []):
                    q,rate = estimates[other,3]
                    paired,dlo,dhi = interval(p-q)
                    diffs.append(dict(**key,base=other,delta=met["rate"]-rate,paired=paired,dlo=dlo,dhi=dhi))
    verdict = []
    for (k,n,m,d),g in pd.DataFrame(rows).groupby(["rule","recent","prior","delay"]):
        _,v,t = g.itertuples()
        enough = min(v.win+v.loss,t.win+t.loss)>=200
        stable = enough and g.rate.min()>5/9 and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
        verdict.append(dict(rule=k,recent=n,prior=m,delay=d,enough=enough,stable=stable))
    for name,table in dict(summary=rows,monthly=monthly,paths=detail,diffs=diffs,verdict=verdict,repriced=repriced).items():
        pd.DataFrame(table).to_csv(HERE/(name+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
