"""Signed taker imbalances at decision time, before any account replay."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R25/run01"))
import events25 as prev
from events25 import markets,bt,pd,np,DATES,MAIN
from audit24 import tail

PRIMARY = ["buy","turn_buy","ease","widen"]
RULES = ["extra"]+PRIMARY+["both_buy","softer","persist","buy_lowrisk","toprisk","lowrisk",
                          "tighter","gap0","gap1","gap2","gap3"]


def read():
    return pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")


def main():
    m = markets()
    f = prev.read().loc["2025-01-01":]
    a = f[f.original].copy()
    t = m.index.get_indexer(a.index)
    assert t.min()>=5
    for market in ["spot","perp"]:
        for label,lo,hi in [("pre",-5,0),("now",0,2),("one",0,1),("two",1,2)]:
            ix = t[:,None]+np.arange(lo,hi)
            v = m[market+"_v"].to_numpy()[ix].sum(1).round(8)
            q = m[market+"_q"].to_numpy()[ix].sum(1)
            assert np.isfinite(v).all() and (q>0).all()
            a[market+"_"+label] = v/q
            if market=="perp" and label=="now":
                np.testing.assert_allclose(-v,a.late)
    assert (a.perp_now<0).all() and (a.perp_pre<0).all()
    a["extra"] = a.risk_90&~a.strict
    a["reject"] = ~a.risk_90&~a.strict
    a["spread"] = a.spot_now-a.perp_now
    a["buy"] = a.extra&(a.spot_now>0)
    a["turn_buy"] = a.buy&(a.spot_pre<=0)
    a["ease"] = a.buy&(a.perp_now>a.perp_pre)
    a["widen"] = a.buy&(a.spread>a.spot_pre-a.perp_pre)
    a["both_buy"] = a.buy&(a.spot_one>0)&(a.spot_two>0)
    a["softer"] = a.extra&(a.spot_now<0)&(a.spread>0)
    a["persist"] = a.buy&~a.ease
    a["toprisk"] = a.extra&(a.q2==5)
    a["lowrisk"] = a.extra&~a.toprisk
    a["buy_lowrisk"] = a.buy&a.lowrisk
    a["tighter"] = a.extra&a.risk_80
    for i in range(4):
        a["gap"+str(i)] = a.extra&(np.searchsorted([0,.1,.2],a.spread)==i)
    old = pd.read_csv(EX/"R25/run01/locked.csv",index_col="t",parse_dates=True)
    a["fixed"] = a.index.isin(old.index)
    fixed = a[a.fixed&a.extra]
    assert fixed.index.equals(old[old.risk_90&~old.strict].index)
    assert (len(fixed),fixed.stress.sum())==(165,87)
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    fixed.to_csv(HERE/"fixed165.csv",index_label="t")
    rows = []
    for year,h in a[a.fixed&~a.strict].groupby(a[a.fixed&~a.strict].index.year):
        for k in RULES+["reject"]:
            base = h if k in ["reject","extra"] else h[h.extra]
            g = base[base[k]]
            n,w = len(g),int(g.stress.sum())
            rows.append(dict(year=year,rule=k,n=n,win=w,loss=n-w,pnl=18*w-10*n,
                             rate=w/n if n else np.nan,down=g.down2.sum(),
                             p=tail(len(base),int(base.stress.sum()),n,w) if n else np.nan))
    pd.DataFrame(rows).to_csv(HERE/"fixed.csv",index=False)
    print(a.groupby(a.index.year)[["strict","extra","reject","buy","turn_buy","ease","widen"]].sum())


if __name__=="__main__":
    main()
