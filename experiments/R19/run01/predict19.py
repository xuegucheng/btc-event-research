"""R19 uses closed-minute BTCUSDT spot and futures features."""
from pathlib import Path
import sys,hashlib
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R18/run01"))
import predict18 as old
import forecast as fc
from forecast import pd,np,bt,DATES,frozen
MAIN = old.MAIN
EXTRA = ["basis_z","repair","direction","declines","concentration","spot5","relative5"]
RULES = ["turn","buyers","discount","narrow","avoid","burst","both"]


def markets():
    frames = []
    for k,manifest in pd.read_csv(EX/"R10/run01/markets.csv").groupby("kind"):
        parts = []
        for r in manifest.itertuples():
            path = EX.parent/f"data/r04/{k}-{r.stamp}.zip"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r.sha256
            x = pd.read_csv(path,header=None,skiprows=int(k=="perp"),usecols=[0,4,5,9])
            x.index = pd.to_datetime(x[0],unit="us" if k=="spot" and r.stamp>="2025" else "ms")
            assert x.index.equals(x.index.floor("min")) and (x[4]>0).all()
            parts.append(pd.DataFrame({k:x[4].where(x[5]>0),k+"_q":x[5].where(x[5]>0),
                          k+"_v":(2*x[9]-x[5]).round(8).where(x[5]>0)}))
        frames.append(pd.concat(parts,verify_integrity=True).sort_index())
    m = pd.concat(frames,axis=1)
    cache = pd.concat([frozen.read(p) for p in bt.PERIODS])
    assert m.index.equals(cache.index)
    for col in ["spot_q","spot_v","perp_q","perp_v"]:
        np.testing.assert_array_equal(m[col],cache[col])
    m["price"] = cache.price
    print("aligned",len(m),m.index.min(),m.index.max(),flush=True)
    return m


def build(m,h):
    t = m.index.get_indexer(h.index)
    assert t.min()>=66
    a = h[["C1"]+[f"p{j}" for j in range(3,17)]].copy()
    def values(k,offset):
        return m[k].to_numpy()[t+offset]
    def close(k,j):
        return values(k,j-1)
    # Columns are closes as of t-65 through t-5, strictly before the shock.
    ix = t[:,None]+np.arange(-66,-5)
    spot = m.spot.to_numpy()[ix]
    perp = m.perp.to_numpy()[ix]
    basis = 10000*(perp[:,1:]/spot[:,1:]-1)
    a["mean"] = basis.mean(1)
    a["sd"] = basis.std(1,ddof=1)
    for j in (0,2):
        a[f"basis{j}"] = 10000*(close("perp",j)/close("spot",j)-1)
    a["basis_z"] = (a.basis0-a["mean"])/a.sd.where(a.sd>0)
    a["repair"] = a.basis2-a.basis0
    rv = np.sqrt(np.sum((spot[:,1:]/spot[:,:-1]-1)**2,axis=1))
    a["direction"] = (spot[:,-1]/spot[:,0]-1)/np.where(rv>0,rv,np.nan)
    a["declines"] = (np.diff(spot[:,::15],axis=1)<0).sum(1)
    for k in ("spot","perp"):
        a[k+"5"] = close(k,0)/close(k,-5)-1
        a[k+"2"] = close(k,2)/close(k,0)-1
    a["relative5"] = a.perp5-a.spot5
    sell = np.maximum(0,-m.perp_v.to_numpy()[t[:,None]+np.arange(-5,0)])
    a["concentration"] = sell.max(1)/sell.sum(1)
    a["turn"] = (values("price",1)<values("price",0))&(values("price",2)>values("price",1))
    def pressure(k,start,end):
        ids = t[:,None]+np.arange(start,end)
        return -m[k+"_v"].to_numpy()[ids].sum(1).round(8)/m[k+"_q"].to_numpy()[ids].sum(1)
    a["spot_recent"] = pressure("spot",0,2)
    a["perp_recent"] = pressure("perp",0,2)
    a["perp_pre"] = pressure("perp",-5,0)
    np.testing.assert_allclose(a.spot_recent,h.spot_recent,atol=1e-10)
    assert (a.perp_pre>0).all() and (a.perp_recent>0).all()
    a["buyers"] = (a.spot_recent<0)&(a.perp_recent<a.perp_pre)
    a["valid"] = a[EXTRA+["spot2","perp2"]].notna().all(axis=1)
    a["discount"] = (a.basis_z<=-1)&(a.perp5<0)
    a["narrow"] = a.discount&(a.repair>0)
    a["trend_down"] = (a.direction<=-1)&(a.declines>=3)
    cut = a.loc[(a.index<"2024-07-01")&a.valid,"concentration"].median()
    a["concentrated"] = a.concentration>=cut
    a["avoid"] = ~a.trend_down
    a["burst"] = a.avoid&a.concentrated
    a["both"] = a.burst&a.discount
    a["state"] = np.select([a.burst,a.avoid,a.concentrated],["burst","mixed","trend_burst"],default="persistent")
    # Diagnostic outcomes, never included in EXTRA.
    a["spot_next"] = close("spot",13)/close("spot",3)-1
    a["y"] = (a.p13>a.p3).astype(int)
    a["stress"] = (a.p15*.9998>a.p5).astype(int)
    print("cut",cut,"invalid",(~a.valid).sum(),flush=True)
    return a


def main():
    h = pd.read_csv(EX/"R12/run01/pool.csv.gz",index_col="t",parse_dates=True)
    a = build(markets(),h)
    f = old.read()
    x = fc.data()
    assert x.index.equals(a.index)
    assert a.loc["2024-07-01":].index.equals(f.index)
    np.testing.assert_array_equal(f.p3,a.loc[f.index,"p3"])
    for k in EXTRA+["y","stress"]:
        x[k] = a[k]
    a["pool"] = True
    for k,v in dict(Y=f.Y,multi=f.Y&(f.bin_multi==5),late=f.Y&(f.bin_late==5),
                    direct=f.F,delay=f.bin_late==5).items():
        a[k] = v.reindex(a.index,fill_value=False)
    x = x[a.valid]
    fits = []
    original = fc.FEATURES
    try:
        for month in pd.date_range("2024-07-01","2026-11-01",freq="MS"):
            tr = x[x.index+np.timedelta64(16,"m")<month]
            te = x[(x.index>=month)&(x.index<month+pd.offsets.MonthBegin())]
            for k,target in [("direct","y"),("delay","stress")]:
                fc.FEATURES = original
                v0,p0,_,_ = fc.fit(tr,te,target)
                a.loc[te.index,k] = p0>=np.quantile(v0,.8)
                a.loc[te.index,"original_"+k] = p0
                fc.FEATURES = original+EXTRA
                v,p,base,n = fc.fit(tr,te,target)
                cuts = np.quantile(v,[.2,.4,.6,.8])
                a.loc[te.index,"prob_"+k] = p
                a.loc[te.index,"base_"+k] = base
                a.loc[te.index,"bin_"+k] = np.searchsorted(cuts,p,side="right")+1
                fits.append(dict(month=month,model=k,last=tr.index[-1],n=n,q80=cuts[3],base=base))
    finally:
        fc.FEATURES = original
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    pd.DataFrame(fits).to_csv(HERE/"fits.csv",index=False)


if __name__=="__main__":
    main()
