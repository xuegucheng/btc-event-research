"""Fixed rolling states and frozen R13 portfolios."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R13/run01"))
from replay import execute, interval, boot, DATES, bt, np, pd

MODELS = {"A":"direct","C":"joint"}


def states(h,when):
    y = ((h.p6>h.p3)&(h.p13>h.p3)).astype(int)
    cs = np.r_[0,y.cumsum()]
    i = np.arange(400,len(cs))
    gap = 3*(cs[i]-cs[i-100])-(cs[i-100]-cs[i-400])
    trend = cs[i]-2*cs[i-50]+cs[i-100]
    change = np.where(gap>=15,1,np.where(gap<=-15,0,-1))
    change[0] = int(gap[0]>=0)
    last = np.maximum.accumulate(np.where(change>=0,np.arange(len(i)),0))
    j = (h.index+np.timedelta64(13,"m")).searchsorted(when,side="left")-400
    assert j.min()>=0
    return pd.DataFrame(dict(n=i[j],gap300=gap[j],trend50=trend[j],A=gap[j]>=0,
                              B=trend[j]>0,C=change[last[j]]==1),index=when)


def source():
    h = pd.read_csv(EX/"R12/run01/pool.csv.gz",index_col="t",parse_dates=True)
    f = pd.read_csv(EX/"R13/run01/predictions.csv.gz",index_col="t",parse_dates=True)
    assert h.index.is_monotonic_increasing and h.index.is_unique
    assert h.loc["2024-07-01":].index.equals(f.index)
    assert h[["p3","p6","p13"]].notna().all().all()
    for k in ("p3","p6","p13"):
        np.testing.assert_allclose(h.loc[f.index,k],f[k],rtol=0,atol=1e-8)
    s = states(h,f.index+np.timedelta64(2,"m"))
    s.index = f.index
    s["dual"] = f.bin_pressure==5
    s["D"] = s.A & s.dual
    s["base"] = True
    return f,s,states(h,pd.date_range("2024-07-01","2026-11-01",freq="MS"))


def main():
    f,s,ms = source()
    old = pd.read_csv(EX/"R14/run01/summary.csv")
    rng = np.random.default_rng(15101)
    rows,months,logs = [],[],[]
    for period,(start,end) in DATES.items():
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for parent,k in MODELS.items():
            orig = f[(f.index>=start)&(f.index<end)&(f["bin_"+k]==5)]
            for rule in ["base","dual","A","B","C","D"]:
                key = dict(period=period,parent=parent,rule=rule)
                take = s.loc[orig.index,rule]
                log = execute(orig[take],3)
                logs.append(log[["entry","exit","result","action","equity"]].assign(**key))
                b = log[log.action=="trade"]
                m = bt.metrics(b)
                if rule in ["base","dual"]:
                    ref = old[(old.period==period)&(old.parent==parent)&(old.gate==rule)].iloc[0]
                    assert all(m[j]==ref[j] for j in ["n","win","loss","pnl","dd"])
                p = boot(b,monday,weights)
                if rule=="base":
                    base,rate,acct = p,m["rate"],b
                profit = []
                for date in ms.index[(ms.index>=start)&(ms.index<end)]:
                    stop = date+pd.offsets.MonthBegin()
                    z = b[(b.index>=date)&(b.index<stop)]
                    original = acct[(acct.index>=date)&(acct.index<stop)]
                    months.append(dict(**key,month=str(date.date()),base_pnl=original.pnl.sum(),
                        warn=not ms.at[date,rule] if rule in "ABC" else None,**bt.metrics(z)))
                    profit.append(z.pnl.sum())
                valid,lo,hi = interval(p)
                paired,dlo,dhi = interval(p-base)
                rows.append(dict(**key,**m,candidates=len(log),coverage=len(log)/len(orig),
                    raw=log.direct.mean(),excluded_rate=orig[~take].direct.mean(),
                    per_day=len(b)/(days.weekday<5).sum(),green=sum(x>0 for x in profit),
                    without_best=sum(profit)-max(profit),valid=valid,lo=lo,hi=hi,
                    paired=paired,delta=m["rate"]-rate,dlo=dlo,dhi=dhi))
    pd.DataFrame(rows).to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(months).to_csv(HERE/"monthly.csv",index=False)
    ms.to_csv(HERE/"month_start.csv",index_label="start")
    for name,df in [("ledger",pd.concat(logs)),("state",s)]:
        df.to_csv(HERE/(name+".csv.gz"),index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
