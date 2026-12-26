"""Monthly training on the original R13 feature set."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R13/run01"))
from forecast import pd,np,bt,fit,data,DATES,frozen

TARGETS = ["bp1","bp2","bp5","norm"]


def main():
    a = data()
    for period,(start,end) in bt.PERIODS.items():
        price = frozen.read(period).price
        ix = a.index[(a.index>=start)&(a.index<end)]
        mean = price.rolling(60).mean().shift(5).reindex(ix)
        p2 = price.shift(-2).reindex(ix)
        a.loc[ix,"room"] = (mean/p2-1)*10000
    a["dist"] = a.z-a.recovery
    assert a.room.notna().all()
    assert ((a.room>0)==(a.dist>0)).all()
    ret = a.p13/a.p3-1
    for n in (1,2,5):
        a["bp"+str(n)] = (ret>n/10000).astype(float)
    a["norm"] = (ret>a.rv/(2*np.sqrt(6))).astype(float)
    snaps,params = [],[]
    for month in pd.date_range("2024-07-01","2026-11-01",freq="MS"):
        tr = a[a.index+np.timedelta64(16,"m")<month]
        te = a[(a.index>=month)&(a.index<month+pd.offsets.MonthBegin())]
        f = te[TARGETS+["room","dist","rv","recovery","direct","p3","p13"]].copy()
        cutoff = tr.room.median()
        edges = tr.rv.quantile([1/3,2/3]).to_numpy()
        f["large"] = f.room>=cutoff
        f["flat"] = f.recovery<=0
        f["vol"] = np.searchsorted(edges,f.rv)+1
        for k in TARGETS:
            v,p,base,n = fit(tr,te,k)
            cuts = np.quantile(v,[.2,.4,.6,.8])
            f["prob_"+k] = p
            f["bin_"+k] = np.searchsorted(cuts,p,side="right")+1
            f["base_"+k] = base
            params.append(dict(month=month,model=k,n=n,last=tr.index[-1],room=cutoff,
                               rv1=edges[0],rv2=edges[1],q80=cuts[3],base=base))
        snaps.append(f)
    z = pd.concat(snaps)
    s = pd.read_csv(EX/"R16/run01/signals.csv.gz",index_col="t",parse_dates=True)
    assert z.index.equals(s.index)
    for j in [3,13]:
        np.testing.assert_array_equal(z[f"p{j}"],s[f"p{j}"])
    z["F"] = s.X
    for k in "YU":
        z[k] = s[k]&s.w100_300&s.pressure
    for d in (4,5,6,14,15,16):
        z[f"p{d}"] = s[f"p{d}"]
    z.to_csv(HERE/"scores.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    pd.DataFrame(params).to_csv(HERE/"fits.csv",index=False)
    print(len(z),z.isna().sum().sum(),flush=True)


if __name__=="__main__":
    main()
