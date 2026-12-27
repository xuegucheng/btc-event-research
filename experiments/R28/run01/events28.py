"""Decision-time inputs. Index lows use completed candles only."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R27/run01"))
import events27 as ref
from events27 import markets,bt,pd,np,DATES
from support import inputs
PRIMARY = ["dip5","hold","hold5","no_dual"]
RULES = PRIMARY+["fixed","dip2","dip10","fallback","sell","floor","both","hold2","hold10","no_dual5"]
POOLS = ["old","relax","added","wide","new"]


def read():
    return pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")


def main():
    m = markets()
    f = ref.old.prev.read().loc["2025-01-01":]
    a = f.loc[f.impact,["strict","risk_90","stratum","p2","p5","p15"]].copy()
    t = m.index.get_indexer(a.index)
    for k in ["spot","perp"]:
        ix = t[:,None]+np.arange(2)
        a[k+"_now"] = m[k+"_v"].to_numpy()[ix].sum(1).round(8)/m[k+"_q"].to_numpy()[ix].sum(1)
    assert (a.perp_now<0).all()
    a["wide"] = ~a.strict&(a.spot_now<=a.perp_now)
    a["old"] = a.wide&a.risk_90
    a["relax"] = ~a.strict&a.risk_90&(a.spot_now<0)
    a["added"] = a.relax&~a.old
    a["new"] = a.wide&~a.old
    a = a[a.strict|a.wide|a.relax].copy()
    lows = []
    for period,(lo,hi) in DATES.items():
        if period=="warm":
            continue
        x = inputs(period)
        lows.append(x.low)
    low = pd.concat(lows)
    t = m.index.get_indexer(a.index)
    for j in range(2,19):
        v = m.price.reindex(a.index+np.timedelta64(j,"m")).values
        if f"p{j}" in a:
            np.testing.assert_array_equal(v,a[f"p{j}"])
        a[f"p{j}"] = v
    for j in range(1,4):
        a[f"low{j}"] = low.reindex(a.index+np.timedelta64(1+j,"m")).values
        for k in ["spot","perp"]:
            ix = t+j+1
            a[k+str(j)] = m[k+"_v"].to_numpy()[ix]/m[k+"_q"].to_numpy()[ix]
        a[f"rise{j}"] = m.perp.to_numpy()[t+j+1]>m.perp.to_numpy()[t+j]
    valid = a.notna().all(axis=1)&((a.index+np.timedelta64(18,"m")).year==a.index.year)
    print("missing",a[~valid].index)
    a = a[valid].copy()
    for rule in RULES+["dual"]:
        a[rule] = -1
    for j in range(1,4):
        dip = 10000*(1-a[f"p{j+2}"]/a.p2)
        a[f"pull{j}"] = dip
        flags = {"dual":(a[f"spot{j}"]>=a.spot_now/2)&(a[f"perp{j}"]>0)&a[f"rise{j}"]}
        for cutoff in [2,5,10]:
            flags[f"dip{cutoff}"] = dip>=cutoff
        if j>=2:
            floor = a[f"low{j}"]>=a[[f"low{i}" for i in range(1,j)]].min(axis=1)
            sell = (a[f"spot{j}"]<0)&(a[f"spot{j-1}"]<0)
            flags.update(floor=floor,sell=sell,hold=floor&sell,
                         both=floor&sell&(a[f"perp{j}"]<0)&(a[f"perp{j-1}"]<0))
            for cutoff in [2,5,10]:
                flags[f"hold{cutoff}"] = floor&sell&(dip>=cutoff)
        for k,flag in flags.items():
            a.loc[(a[k]<0)&flag,k] = j
    a["fixed"] = 3
    a["fallback"] = np.where(a.dip5<0,3,a.dip5)
    a["no_dual"] = np.where(a.dual<0,3,-1)
    a["no_dual5"] = np.where((a.dual<0)&(a.pull3>=5),3,-1)
    old = ref.read()
    assert a[a.old].index.equals(old[old.gap0].index)
    np.testing.assert_array_equal(a.loc[a.old,"dual"],old.loc[old.gap0,"dual"])
    assert a[a.strict].index.equals(old[old.strict].index)
    assert (a.old&(a.dual<0)).sum()==29
    a["low_bp"] = 10000*(1-a[["low1","low2","low3"]].min(axis=1)/a.p2)
    a["exit_bp"] = 10000*np.log(a.p15/a.p12)
    a["later_sell"] = (a.spot3<0).astype(int)
    a["instant"] = (a.p12*.9998>a.p2).astype(int)
    a["fixed_win"] = (a.p15*.9998>a.p5).astype(int)
    a["late_win"] = (a.p18*.9998>a.p8).astype(int)
    desc = []
    for name in POOLS:
        x = a[a[name]]
        for (year,unconfirmed),g in x.groupby([x.index.year,x.dual<0]):
            desc.append(dict(pool=name,year=year,unconfirmed=unconfirmed,n=len(g),
                        low=g.low_bp.mean(),dip=g.pull3.mean(),exit_bp=g.exit_bp.mean(),
                        sell=g.later_sell.mean(),hold=(g.hold>=0).mean(),instant=g.instant.sum(),
                        fixed=g.fixed_win.sum(),late=g.late_win.sum()))
    pd.DataFrame(desc).to_csv(HERE/"path.csv",index=False)
    print(a.groupby(a.index.year)[POOLS+["strict"]].sum())
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
