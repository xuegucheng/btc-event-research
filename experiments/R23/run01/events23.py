"""Closed-minute impact features and monthly out-of-time net return forecasts."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R22/run01"))
import events22 as old
from events22 import pool,markets,r19,bt,pd,np,DATES
from events21 import fc

FEATURES = fc.FEATURES + ["share","r2","early","late","i0","i1","weak"]
GROUPS = ["all","concentrated","Y_high"]
RULES = ["base","before_rally","eligible","strong","weak","fall","flat","volume","space",
         "eligible_space","weak_basic","combo","hold"]
MAIN = [(d,b) for d in (2,3,4,5) for b in (0,2)]


def read():
    return pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")


def fit(tr,te,cols):
    x = tr[cols].astype(float)
    med = x.median()
    x = x.fillna(med)
    mu,sd = x.mean(),x.std().replace(0,1)
    def design(df):
        return ((df[cols].astype(float).fillna(med)-mu)/sd).clip(-5,5).to_numpy()
    u,v = design(tr),design(te)
    y = tr.net.clip(*tr.net.quantile([.01,.99])).to_numpy()
    avg = u.mean(0)
    u -= avg
    beta = np.linalg.solve(u.T@u+20*np.eye(len(cols)),u.T@(y-y.mean()))
    return u@beta+y.mean(),(v-avg)@beta+y.mean()


def main():
    m = markets()
    h = pd.concat([pool(p) for p in bt.PERIODS])
    h = h[r19.build(m,h).valid].copy()
    path = old.path(m,h)
    h["share"],h["r2"] = path.share,path.r2
    t = m.index.get_indexer(h.index)
    p = m.perp.to_numpy()
    h["i0"] = 1e4*(1-p[t-1]/p[t-3])/h.early.where(h.early>0)
    h["i1"] = 1e4*(1-p[t+1]/p[t-1])/h.late.where(h.late>0)
    assert (h.late>0).all()
    h["before_rally"] = h.r2<.5
    h["eligible"] = h.before_rally&(h.i0>0)
    h["weak"] = h.eligible&(h.i1<=h.i0/2)
    h["strong"] = h.eligible&~h.weak
    h["fall"] = h.weak&(h.i1>0)
    h["flat"] = h.weak&(h.i1<=0)
    h["volume"] = h.weak&(h.late>=h.early)
    for d in (3,5):
        v = m.perp_v.to_numpy()[t[:,None]+np.arange(d,d+3)].sum(1).round(8)
        h[f"end{d}"] = np.where(np.isfinite(v),(v>=0).astype(float),np.nan)
    np.testing.assert_array_equal(h.end3,h.pressure)
    h["net"] = 1e4*np.log(h.p15*.9998/h.p5)
    a = old.read()
    assert a.index.equals(h.loc["2024-07-01":].index)
    np.testing.assert_allclose(a.r2,h.loc[a.index,"r2"],equal_nan=True)
    fields = ["early","late","i0","i1","before_rally","eligible","weak","strong","fall","flat","volume",
              "p2","p12","end3","end5","net"]
    a = a.join(h[fields])
    a["concentrated"] = a["all"]&a.high
    a["Y_high"] = a.Y&a.high
    fits = []
    for month,te in h.loc["2024-07-01":].groupby(pd.Grouper(freq="MS")):
        tr = h[h.index+np.timedelta64(16,"m")<month]
        for tag,cols in [("basic",fc.FEATURES),("space",FEATURES)]:
            ins,pred = fit(tr,te,cols)
            cuts = np.quantile(ins,[.2,.4,.6,.8])
            a.loc[te.index,tag+"_pred"] = pred
            a.loc[te.index,tag+"_bin"] = np.searchsorted(cuts,pred,side="right")+1
            fits.append([month,tr.index.max(),len(tr),len(te),tag,*cuts])
    for tag in ["basic","space"]:
        a[tag] = (a[tag+"_bin"]==5)&(a[tag+"_pred"]>0)
    a["eligible_space"] = a.eligible&a.space
    a["weak_basic"] = a.weak&a.basic
    a["combo"] = a.weak&a.space
    pd.DataFrame(fits,columns="month last n scored model q20 q40 q60 q80".split()).to_csv(HERE/"fits.csv",index=False)
    print(a[["end3","end5","space_pred"]].count(),a.combo.sum())
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
