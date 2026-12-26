"""R14. Evaluate only frozen, walk-forward R13 predictions."""
from pathlib import Path
import sys
import hashlib

HERE = Path(__file__).resolve().parent
R13 = HERE.parents[1]/"R13/run01"
sys.path.insert(0,str(R13))
from replay import execute, interval, boot, DATES, bt, np, pd

MODELS = {"A":"direct","C":"joint"}
GATES = ["bias","recent","dual","rebound"]


def previous(a,when,k):
    stop = (a.index+np.timedelta64(13,"m")).searchsorted(when,side="left")
    sums = np.r_[0,a[k].to_numpy().cumsum()]
    prev = sums[np.maximum(stop-100,0)]
    return stop,np.where(stop>=100,(sums[stop]-prev)/100,np.nan),prev


def state(f,when):
    s = pd.DataFrame(index=when)
    n,s["up"],_ = previous(f,when,"direct")
    s["pool_n"] = n
    _,s["held"],earlier = previous(f,when,"joint")
    s["long"] = earlier/np.where(n>=200,n-100,np.nan)
    s["recent"] = s.up<=5/9
    # Compare counts to avoid floating-point differences at equal rates.
    s["rebound"] = (n>=200)&((s.held*100).round()*(n-100)<earlier*100)
    for parent,k in MODELS.items():
        a = f[f["bin_"+k]==5]
        s["n"+parent],s["actual"+parent],_ = previous(a,when,k)
        _,s["pred"+parent],_ = previous(a,when,"prob_"+k)
        s["bias"+parent] = s["pred"+parent]-s["actual"+parent]>.05
    return s


def replay():
    path = R13/"predictions.csv.gz"
    f = pd.read_csv(path,parse_dates=["t"],index_col="t",float_precision="round_trip")
    assert f.index.is_unique and f.index.is_monotonic_increasing
    old = pd.read_csv(R13/"summary.csv")
    check = pd.read_csv(R13.parents[1]/"R12/run01/pool.csv.gz",index_col="t",parse_dates=True)
    assert check.loc["2024-07-01":].index.equals(f.index)
    for k in ["p3","p6","p13"]:
        np.testing.assert_allclose(f[k],check.loc[f.index,k],rtol=0,atol=1e-8)
    assert (f.direct==(f.p13>f.p3)).all()
    assert (f.joint==((f.p6>f.p3)&(f.p13>f.p3))).all()
    s = state(f,f.index+np.timedelta64(2,"m"))
    s.index = f.index
    s["dual"] = f.bin_pressure!=5
    month = state(f,pd.date_range("2024-07-01","2026-11-01",freq="MS"))
    month.to_csv(HERE/"month_start.csv",index_label="start")
    s.to_csv(HERE/"state.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    rng = np.random.default_rng(14101)
    rows,months,logs,alerts = [],[],[],[]
    for label,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for parent,k in dict(**MODELS,pressure="pressure").items():
            orig = a[a["bin_"+k]==5]
            st = s.loc[orig.index]
            for gate in ["base"]+([] if parent=="pressure" else GATES):
                key = dict(period=label,parent=parent,gate=gate)
                col = "bias"+parent if gate=="bias" else gate
                paused = st[col] if gate!="base" else pd.Series(False,index=st.index)
                ready = {"recent":st.pool_n>=100,"rebound":st.pool_n>=200}
                if parent in MODELS:
                    ready["bias"] = st["n"+parent]>=100
                log = execute(orig[~paused],3)
                b = log[log.action=="trade"]
                logs.append(log[["entry","exit","result","action","equity"]].assign(**key))
                m = bt.metrics(b)
                p = boot(b,monday,weights)
                if gate=="base":
                    ref = old[(old.period==label)&(old.rule==parent)].iloc[0]
                    assert all(m[j]==ref[j] for j in ["n","win","loss","pnl","dd"])
                    base,rate,account = p,m["rate"],b
                skipped = account[paused.loc[account.index]]
                displaced = account[~account.index.isin(b.index.union(skipped.index))]
                extra = b[~b.index.isin(account.index)]
                delta = m["pnl"]-account.pnl.sum()
                assert delta==extra.pnl.sum()-skipped.pnl.sum()-displaced.pnl.sum()
                profit = []
                for date in month.index[(month.index>=start)&(month.index<end)]:
                    stop = date+pd.offsets.MonthBegin()
                    h = b[(b.index>=date)&(b.index<stop)]
                    months.append(dict(**key,month=str(date.date()),**bt.metrics(h)))
                    profit.append(h.pnl.sum())
                    if gate in ready:
                        ref = account[(account.index>=date)&(account.index<stop)]
                        alerts.append(dict(**key,month=str(date.date()),warn=month.at[date,col],
                            base_pnl=ref.pnl.sum(),live_pnl=h.pnl.sum()))
                valid,lo,hi = interval(p)
                paired,dlo,dhi = interval(p-base)
                rows.append(dict(**key,**m,candidates=len(log),coverage=len(log)/len(orig),
                    cold=int((~ready[gate]).sum()) if gate in ready else 0,
                    per_day=len(b)/(days.weekday<5).sum(),raw=log.direct.mean(),
                    paused=paused.sum(),paused_rate=orig[paused].direct.mean(),
                    skipped=len(skipped),skipped_win=(skipped.result>0).sum(),
                    skipped_loss=(skipped.result<0).sum(),skipped_pnl=skipped.pnl.sum(),
                    displaced=len(displaced),displaced_pnl=displaced.pnl.sum(),
                    extra=len(extra),extra_pnl=extra.pnl.sum(),net_change=delta,
                    green=sum(x>0 for x in profit),without_best=sum(profit)-max(profit),
                    valid=valid,lo=lo,hi=hi,paired=paired,delta=m["rate"]-rate,dlo=dlo,dhi=dhi))
    df = pd.DataFrame(rows)
    verdict = []
    for (parent,gate),g in df[df.gate!="base"].groupby(["parent","gate"]):
        _,v,t = g.itertuples()
        enough = min(v.win+v.loss,t.win+t.loss)>=200
        stable = enough and g.rate.min()>5/9 and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
        better = v.delta>0 and t.paired>=19000 and t.dlo>0
        verdict.append(dict(parent=parent,gate=gate,enough=enough,stable=stable,better=better))
    for k,data in dict(summary=rows,monthly=months,alerts=alerts,verdict=verdict).items():
        pd.DataFrame(data).to_csv(HERE/(k+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    print(len(f),hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    replay()
