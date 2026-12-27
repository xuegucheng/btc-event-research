"""R26 signals and one-minute closed bars during the observation window."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R26/run01"))
import events26 as old
from events26 import markets,bt,pd,np,DATES
PRIMARY = ["dual","lead","repair","dual_repair"]
RULES = PRIMARY+["fade","turn","relative","fallback"]


def read():
    return pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")


def main():
    a = old.read()
    a = a.loc[a.strict|a.gap0,["strict","gap0","spot_now","perp_now","p2","p5","p15"]].copy()
    m = markets()
    t = m.index.get_indexer(a.index)
    assert t.min()>=0 and t.max()+18<len(m)
    assert ((a.index+np.timedelta64(18,"m")).year==a.index.year).all()
    for j in range(2,19):
        v = m.price.to_numpy()[t+j]
        if f"p{j}" in a:
            np.testing.assert_array_equal(v,a[f"p{j}"])
        a[f"p{j}"] = v
    for k in ["spot","perp"]:
        for j in range(4):
            ix = t+1+j
            a[f"{k}{j}"] = m[k].to_numpy()[ix]
            if j:
                a[f"{k}_flow{j}"] = m[k+"_v"].to_numpy()[ix]/m[k+"_q"].to_numpy()[ix]
    assert a.notna().all().all()
    for k in RULES:
        a[k] = -1
    seen = np.zeros(len(a),bool)
    for j in range(1,4):
        spot,perp = a[f"spot{j}"],a[f"perp{j}"]
        fade = a[f"spot_flow{j}"]>=a.spot_now/2
        buy = a[f"perp_flow{j}"]>0
        turn = buy&(perp>a[f"perp{j-1}"])
        seen |= turn.to_numpy()
        stronger = perp/spot>a.perp0/a.spot0
        repair = stronger&(perp>a.perp0)
        tests = dict(fade=fade,turn=turn,dual=fade&turn,lead=seen&fade&buy,
                     repair=repair,relative=stronger&(spot<a.spot0),dual_repair=fade&turn&repair)
        for k,flag in tests.items():
            a.loc[a.gap0&flag&(a[k]<0),k] = j
    a["fallback"] = np.where(a.gap0&(a.dual<0),3,a.dual)
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    paths,attr = [],[]
    for year,g in a[a.gap0].groupby(a[a.gap0].index.year):
        def success(i,j):
            return (g[f"p{j+12}"]*.9998>g[f"p{i+2}"]).astype(int)
        for j in range(4):
            v = success(j,j)
            paths.append(dict(year=year,wait=j,n=len(g),wins=v.sum(),rate=v.mean(),
                entry_bp=(1e4*np.log(g[f"p{j+2}"]/g.p2)).mean(),
                expiry_bp=(1e4*np.log(g[f"p{j+12}"]/g.p12)).mean(),
                net_bp=(1e4*np.log(.9998*g[f"p{j+12}"]/g[f"p{j+2}"])).mean(),
                spot=g[f"spot_flow{j}" if j else "spot_now"].mean(),
                perp=g[f"perp_flow{j}" if j else "perp_now"].mean(),
                basis_bp=(1e4*(g[f"perp{j}"]/g[f"spot{j}"]-g.perp0/g.spot0)).mean()))
            if j==3:
                continue
            x,y,z,w = success(j,j),success(3,j),success(j,3),success(3,3)
            attr.append(dict(year=year,from_wait=j,start=x.sum(),entry_only=y.sum(),
                expiry_only=z.sum(),end=w.sum(),entry=((y-x+w-z)/2).sum(),
                expiry=((z-x+w-y)/2).sum(),gained=(w>x).sum(),lost=(w<x).sum()))
    pd.DataFrame(paths).to_csv(HERE/"path.csv",index=False)
    pd.DataFrame(attr).to_csv(HERE/"attribution.csv",index=False)


if __name__=="__main__":
    main()
