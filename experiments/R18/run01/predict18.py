"""Walk-forward forecasts using only the R13 feature matrix."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R13/run01"))
from forecast import pd,np,fit,data,DATES,bt

MODELS = ["multi","late","strict","average"]
MAIN = [(d,bp) for d in (3,4,5) for bp in (0,2)]


def labels(a):
    wins = np.column_stack([a[f"p{d+10}"]*(1-bp/10000)>a[f"p{d}"] for d,bp in MAIN])
    a["multi"] = wins[:,::2].all(1).astype(float)
    a["late"] = wins[:,-1].astype(float)
    a["strict"] = wins.all(1).astype(float)
    a["average"] = wins.mean(1)


def read():
    return pd.read_csv(HERE/"scores.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")


def picks(f,parent,rule):
    if rule=="base":
        return f[parent]
    eligible = f[parent] if parent!="F" else f.C1.eq(1)
    if rule=="high":
        return eligible & f.vol.eq(3)
    return eligible & f["bin_"+rule].eq(5)


def main():
    a = data()
    h = pd.read_csv(EX/"R12/run01/pool.csv.gz",parse_dates=True,index_col="t")
    assert h.index.equals(a.index)
    assert h.C1.eq(1).all()
    a["C1"] = 1
    price = [f"p{d}" for d in (3,4,5,6,13,14,15,16)]
    for k in price:
        if k in a:
            np.testing.assert_array_equal(a[k],h[k])
        a[k] = h[k]
    assert a[price].notna().all().all()
    labels(a)
    snaps,params = [],[]
    for month in pd.date_range("2024-07-01","2026-11-01",freq="MS"):
        tr = a[a.index+np.timedelta64(16,"m")<month]
        te = a[(a.index>=month)&(a.index<month+pd.offsets.MonthBegin())]
        f = te[price+MODELS+["C1"]].copy()
        for k in MODELS:
            v,p,base,n = fit(tr,te,k)
            cuts = np.quantile(v,[.2,.4,.6,.8])
            f["prob_"+k] = p
            f["bin_"+k] = np.searchsorted(cuts,p,side="right")+1
            f["base_"+k] = base
            params.append(dict(month=month,model=k,n=n,last=tr.index[-1],q80=cuts[3],base=base))
        snaps.append(f)
    z = pd.concat(snaps)
    old = pd.read_csv(EX/"R17/run01/scores.csv.gz",index_col="t",parse_dates=True)
    assert z.index.equals(old.index)
    for k in ["vol","F","Y","U","bin_bp5"]:
        z[k] = old[k]
    z.to_csv(HERE/"scores.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    pd.DataFrame(params).to_csv(HERE/"fits.csv",index=False)
    print(len(z),z.isna().sum().sum())


if __name__=="__main__":
    main()
