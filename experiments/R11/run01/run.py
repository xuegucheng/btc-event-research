"""Replay the registered weekday long strategies on cached markets."""
from support import HERE, R10, bt, pd, np, inputs, candidates, classify

BASE = dict(all_up="all_up", active="all_up", r10="active", A="active",
            B="active", C="active", support="active", D="r10",
            DA="r10", DB="r10", DC="r10")
TESTS = ["A","B","C","D","DA","DB","DC"]


def boot(b, monday, weights):
    counts = np.zeros((weights.shape[1],2))
    weeks = (b.index-monday).days.to_numpy()//7
    np.add.at(counts, weeks, np.column_stack([b.result>0,b.result!=0]))
    win,n = (weights@counts).T
    return win/np.where(n>0,n,np.nan)


def bounds(x):
    return np.isfinite(x).sum(), *np.nanquantile(x,[.025/7,1-.025/7])


def raw(b):
    return (b.result[b.result!=0]>0).mean()


def main():
    results, monthly, logs, signals = [], [], [], []
    old = pd.read_csv(R10/"direction.csv")
    rng = np.random.default_rng(11101)
    for period,(start,end) in bt.PERIODS.items():
        a = classify(candidates(inputs(period)))
        signals.append(a[list(BASE)+" score sell5 rv cell early late impact5 impact_before impact_after low5 low2 volume5 volume2 p0 p2 p3 p5 p13 p15".split()].assign(period=period))
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-pd.Timedelta(days=int(days[0].weekday()))
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for delay in (3,5):
            ledger, rates, dist = {}, {}, {}
            for rule,base in BASE.items():
                key = dict(period=period,delay=delay,rule=rule)
                log = ledger[rule] = bt.execute(a[a[rule]],"C1",delay)
                logs.append(log[["entry","exit","result","action","equity"]].assign(**key))
                b = log[log.action=="trade"]
                m = bt.metrics(b)
                if rule in ("active","r10"):
                    ref = old[(old.period==period)&(old.side==1)&(old.delay==delay)&
                              (old.rule==("D" if rule=="r10" else rule))].iloc[0]
                    assert all(m[k]==ref[k] for k in ["n","win","loss","pnl","dd"])
                rates[rule] = m["rate"]
                dist[rule] = boot(b,monday,weights)
                valid,lo,hi = bounds(dist[rule])
                paired,dlo,dhi = bounds(dist[rule]-dist[base])
                profit = []
                for month in days.to_period("M").unique():
                    g = b[b.index.to_period("M")==month]
                    monthly.append(dict(**key,month=str(month),**bt.metrics(g)))
                    profit.append(g.pnl.sum())
                pool = ledger[base]
                dropped = pool[~pool.index.isin(log.index)]
                results.append(dict(**key,**m,base=base,valid=valid,lo=lo,hi=hi,
                    paired=paired,delta=rates[rule]-rates[base],dlo=dlo,dhi=dhi,
                    green=sum(v>0 for v in profit),without_best=sum(profit)-max(profit),
                    per_day=len(b)/(days.weekday<5).sum(),coverage=len(log)/len(a),
                    candidates=len(log),raw=raw(log),excluded=len(dropped),excluded_rate=raw(dropped)))
        print(period,len(a),flush=True)
    df = pd.DataFrame(results)
    verdict = []
    for delay in (3,5):
        for rule in TESTS:
            g = df[(df.rule==rule)&(df.delay==delay)].set_index("period")
            v,t = g.loc["validation"],g.loc["test"]
            enough = min(v.win+v.loss,t.win+t.loss)>=200
            stable = enough and min(v.pnl,t.pnl,t.without_best)>0 and t.green>=6 and t.lo>5/9 and t.valid>=19000
            better = v.delta>0 and t.dlo>0 and t.paired>=19000
            verdict.append(dict(rule=rule,delay=delay,enough=enough,stable=stable,better=better))
    df.to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(verdict).to_csv(HERE/"verdict.csv",index=False)
    pd.DataFrame(monthly).to_csv(HERE/"monthly.csv",index=False)
    for name,frames in [("ledger",logs),("signals",signals)]:
        pd.concat(frames).to_csv(HERE/(name+".csv.gz"),index_label="t",
                                 compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
