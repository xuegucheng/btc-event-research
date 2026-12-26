"""R08-02. Replay offline, with paired daily uncertainty on nested filters."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"run01"
sys.path.insert(0,str(BASE))
import backtest as bt

PAIRS = [("A2","A1","sell"),("A3","A2","fade"),("A4","A1","bounce"),
         ("A5","A3","bounce"),("A5","A7","fade"),("A6","A5","range"),
         ("A5","A8","drop"),("C2","C1","range"),("C3","C1","return"),
         ("C4","C1","flow"),("C5","C6","flow"),("C5","C7","return"),
         ("C5","C8","range"),("C5","C9","extreme")]


def variants(a):
    d = a.shock <= -bt.CUT
    s = a.before < 0
    f = a.after > a.before/5
    p = (a.p2>a.p0)&(a.p2>=a.p1)
    r = a.strength<=.5
    gap = a["mean"]-a.p0
    side = np.sign(gap).where(a.sd>0,0).astype(int)
    e = gap.abs()>=2*a.sd
    v = side*a.after>0
    q = (side*(a.p2-a.p0)>0)&(side*(a["mean"]-a.p2)>0)
    for i,mask in enumerate([d,d&s,d&s&f,d&p,d&s&f&p,d&s&f&p&r,d&s&p,s&f&p],1):
        a[f"A{i}"] = mask.astype(int)
    for i,mask in enumerate([e,e&r,e&q,e&v,e&r&q&v,e&r&q,e&r&v,e&q&v,r&q&v],1):
        a[f"C{i}"] = side*mask
    assert a.A5.equals(a.A) and a.C5.equals(a.C)
    return a


def counts(x,days):
    out = np.zeros((len(days),2))
    np.add.at(out,(x.index.normalize()-days[0]).days.to_numpy(),
              np.column_stack([x.result>0,x.result!=0]).astype(int))
    return out


def rates(x):
    with np.errstate(divide="ignore",invalid="ignore"):
        return x[...,0]/x[...,1]


def compare(left,right,feature,tables,draws,days):
    a,b = tables[left],tables[right]
    total_a,total_b = a.sum(0),b.sum(0)
    diff = rates(draws[left])-rates(draws[right])
    diff = diff[np.isfinite(diff)]
    alpha = .025/len(PAIRS)
    lo,hi,low95,high95 = np.quantile(diff,[alpha,1-alpha,.025,.975])
    leave = []
    for month in days.month.unique():
        keep = days.month!=month
        leave.append(rates(a[keep].sum(0))-rates(b[keep].sum(0)))
    return dict(left=left,right=right,feature=feature,kept=total_a[1],base=total_b[1],
                rate=rates(total_a),baseline=rates(total_b),delta=rates(total_a)-rates(total_b),
                valid=len(diff),lo=lo,hi=hi,low95=low95,high95=high95,
                omit_min=min(leave),omit_max=max(leave))


def main():
    # Isolate the input manifest writer from the frozen first round.
    bt.HERE = HERE
    data,_ = bt.data()
    assert (HERE/"inputs.csv").read_bytes()==(BASE/"inputs.csv").read_bytes()
    prior = pd.read_csv(BASE/"ledger.csv.gz",parse_dates=["t"],index_col="t")
    summary, monthly, contrasts, logs = [],[],[],[]
    names = sorted({k for pair in PAIRS for k in pair[:2]})
    for period,(start,end) in bt.PERIODS.items():
        days = pd.date_range(start,end,freq="D",inclusive="left")
        a = variants(bt.signals(data[(data.index>=start)&(data.index<end)]))
        tables = {"signals":{}, "account":{}}
        ledger = {}
        for name in names:
            x = bt.execute(a,name,3)
            x["period"] = period
            ledger[name] = x
            if name in ("A5","C5"):
                ref = prior[(prior.period==period)&(prior.strategy==name[0])&(prior.offset==3)]
                assert x.index.equals(ref.index)
                for col in ("side","action","pnl","equity"):
                    np.testing.assert_array_equal(x[col],ref[col])
            logs.append(x[["period","strategy","side","result","action","equity"]])
            for mode,group in (("signals",x),("account",x[x.action=="trade"])):
                tables[mode][name] = counts(group,days)
                info = dict(period=period,mode=mode,strategy=name)
                stats = bt.metrics(group)
                if mode=="signals":
                    for k in ("pnl","dd","dd_pct","streak","avg"):
                        del stats[k]
                summary.append(dict(**info,days=len(days),daily=len(group)/len(days),
                                    coverage=len(group)/len(a),**stats))
                for m in days.month.unique():
                    g = group[group.index.month==m]
                    stat = bt.metrics(g)
                    monthly.append(dict(**info,month=f"{start[:4]}-{m:02}",n=len(g),
                                        win=stat["win"],loss=stat["loss"],rate=stat["rate"],
                                        pnl=stat["pnl"] if mode=="account" else np.nan))
        weights = np.random.default_rng(8201).multinomial(len(days),np.full(len(days),1/len(days)),20000).astype(float)
        for mode,table in tables.items():
            draws = {name:weights@z for name,z in table.items()}
            for left,right,feature in PAIRS:
                row = compare(left,right,feature,table,draws,days)
                if mode=="signals":
                    x,y = ledger[left],ledger[right]
                    assert x.result.equals(y.loc[x.index,"result"])
                    rejected = table[right].sum(0)-table[left].sum(0)
                    row.update(rejected=rejected[1],reject_rate=rates(rejected))
                contrasts.append(dict(period=period,mode=mode,**row))
    for name,rows in [("summary",summary),("monthly",monthly),("contrasts",contrasts)]:
        pd.DataFrame(rows).to_csv(HERE/f"{name}.csv",index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",
                           compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
