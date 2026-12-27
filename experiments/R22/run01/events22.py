"""R22 decision data and segregated outcome diagnostics."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R21/run01"))
from events21 import pool, markets, r19, bt, pd, np, DATES, MAIN

GROUPS = ["all","joint","Y"]
RULES = ["base","high","fast","slow","none","partial","half","full","recover","hold","confirm"]


def read():
    return pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")


def path(m,a):
    t = m.index.get_indexer(a.index)
    assert t.min()>=65
    p = m.perp.to_numpy()[t[:,None]+np.arange(-6,2)]
    assert np.isfinite(p).all()
    d = np.maximum(0,1-p[:,1:6]/p[:,:5])
    j = d.argmax(1)
    row = np.arange(len(a))
    low = p[row,j+1]
    gap = p[row,j]-low
    scale = np.where(gap>0,gap,np.nan)
    out = pd.DataFrame(index=a.index)
    out["peak"] = j-5
    out["share"] = d.max(1)/np.where(d.sum(1)>0,d.sum(1),np.nan)
    out["before"],out["after"] = p[row,j],low
    out["close1"],out["close2"] = p[:,6],p[:,7]
    out["r1"],out["r2"] = (p[:,6]-low)/scale,(p[:,7]-low)/scale
    out["spot_nonfall"] = m.spot.to_numpy()[t+1]>=m.spot.to_numpy()[t-1]
    idx = m.price.to_numpy()[t[:,None]+np.arange(-65,-4)]
    out["rv"] = np.sqrt(np.sum((idx[:,1:]/idx[:,:-1]-1)**2,axis=1))
    assert (out.rv>0).all()
    out["speed"] = d.max(1)*np.sqrt(60)/out.rv
    return out


def main():
    m = markets()
    train = pool("train").loc[:"2024-06-30"]
    train = train[r19.build(m,train).valid]
    w = path(m,train)
    np.testing.assert_allclose(w.rv,train.rv,atol=1e-10)
    speed = w.loc[w.share.notna(),"speed"].median()
    z = train.z.quantile([1/3,2/3]).values
    rv = w.rv.quantile([1/3,2/3]).values
    pd.DataFrame([[len(w),speed,*z,*rv]],columns="n speed z1 z2 rv1 rv2".split()).to_csv(HERE/"cuts.csv",index=False)
    f = pd.read_csv(EX/"R21/run01/events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")
    a = f[f.valid].copy()
    a = a.join(path(m,a))
    np.testing.assert_allclose(a.share,a.drop_share,equal_nan=True)
    a["stratum"] = ((a.index.month*3+a.index.hour//8)*3+np.searchsorted(z,a.z))*3+np.searchsorted(rv,a.rv)
    a["all"] = a.avoid
    a["joint"] = a.avoid&(a.old_joint==1)
    a["Y"] = a.avoid&a.old
    a["base"] = True
    a["high"] = a.price_bin==5
    a["fast"] = a.high&(a.speed>speed)
    a["slow"] = a.high&~a.fast
    a["none"] = a.high&(a.r2<=0)
    a["partial"] = a.high&(a.r2>0)&(a.r2<.5)
    a["half"] = a.high&(a.r2>=.5)&(a.r2<1)
    a["full"] = a.high&(a.r2>=1)
    a["recover"] = a.half|a.full
    a["hold"] = a.recover&(a.r1>=.5)
    a["confirm"] = a.hold&a.spot_nonfall
    # Only for ex-post diagnosis. Index is sampled at minute opens.
    t = m.index.get_indexer(a.index)
    prices = m.price.to_numpy()
    later = prices[t[:,None]+np.arange(5,16)]
    assert np.isfinite(later).all()
    a["floor"] = prices[t+a.peak.to_numpy()+1]
    a["below_at_entry"] = later[:,0]<a.floor
    a["below"] = later.min(1)<a.floor
    print(len(a),a.high.sum(),speed)
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
