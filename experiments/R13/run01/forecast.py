"""Monthly expanding-window forecasts. No outcomes in the feature list."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R11/run01"))
from support import inputs, candidates, bt, frozen, pd, np

FEATURES = [k for k in frozen.FIELDS if k!="C1"]+[
    "trend","rv","shock","log_sell","B","C","sin","cos"]
TARGETS = ["direct","buyers","joint","early_up","hold","pressure"]
DATES = {"warm":("2024-07-01","2025-01-01"),"validation":bt.PERIODS["validation"],
         "test":bt.PERIODS["test"]}


def data():
    old = pd.read_csv(EX/"R12/run01/pool.csv.gz",index_col="t",parse_dates=True)
    parts = []
    for period in bt.PERIODS:
        x = inputs(period)
        a = candidates(x)
        a = a[a.active].copy()
        assert a.index.equals(old[old.period==period].index)
        a["DB"] = a.r10 & a.B
        assert a.DB.equals(old.loc[a.index,"DB"])
        a["log_sell"] = np.log1p(a.sell5)
        angle = (a.index.hour*60+a.index.minute)*np.pi/720
        a["sin"],a["cos"] = np.sin(angle),np.cos(angle)
        for j in (6,16):
            a["p"+str(j)] = x.price.shift(-j).reindex(a.index)
        g = frozen.outcomes(a,x)
        a["pressure"] = g.ended
        a["buyers"] = ((g.spot_future<0)&(g.perp_future<0)).where(
            g.spot_future.notna()&g.perp_future.notna()).astype(float)
        a["direct"] = (a.p13>a.p3).astype(float)
        a["early_up"] = (a.p6>a.p3).astype(float)
        a["joint"] = a.direct*a.early_up
        a["hold"] = a.direct.where(a.early_up==1)
        a["slow"] = (a.p16>a.p6).astype(float)
        cols = FEATURES+TARGETS+["p3","p6","p13","p16","r10","DB","slow"]
        sub = a[cols].dropna(subset=["p3","p6","p13","p16"])
        print(period,len(a),len(sub),sub.buyers.isna().sum(),flush=True)
        parts.append(sub)
    return pd.concat(parts)


def sigmoid(z):
    return 1/(1+np.exp(-z))


def fit(train,test,k):
    f = train.dropna(subset=[k])
    x = f[FEATURES].astype(float)
    med = x.median()
    x = x.fillna(med)
    mu,sd = x.mean(),x.std().replace(0,1)
    def design(h):
        z = ((h[FEATURES].astype(float).fillna(med)-mu)/sd).clip(-5,5)
        return np.column_stack([np.ones(len(z)),z])
    u,y = design(f),f[k].to_numpy()
    beta = np.zeros(u.shape[1])
    penalty = np.diag([0]+[20]*len(FEATURES))
    for _ in range(50):
        p = sigmoid(u@beta)
        step = np.linalg.solve((u.T*(p*(1-p)))@u+penalty,u.T@(y-p)-penalty@beta)
        beta += step
        if abs(step).max()<1e-10:
            break
    assert abs(step).max()<1e-9
    return sigmoid(design(train)@beta),sigmoid(design(test)@beta),y.mean(),len(f)


def predict(a):
    frames,params = [],[]
    for month in pd.date_range("2024-07-01","2026-11-01",freq="MS"):
        tr = a[a.index+np.timedelta64(16,"m")<month]
        te = a[(a.index>=month)&(a.index<month+pd.offsets.MonthBegin())]
        out = te[TARGETS+["p3","p6","p13","p16","r10","DB","slow"]].copy()
        preds = {}
        for k in TARGETS+["product"]:
            if k=="product":
                v,p = [u*w for u,w in zip(preds["early_up"],preds["hold"])]
                base,n = tr.joint.mean(),len(tr)
            else:
                v,p,base,n = fit(tr,te,k)
            preds[k] = v,p
            cuts = np.quantile(v,[.2,.4,.6,.8])
            out["prob_"+k] = p
            out["bin_"+k] = np.searchsorted(cuts,p,side="right")+1
            out["base_"+k] = base
            params.append(dict(month=month,model=k,last=tr.index[-1],n=n,base=base,
                               q20=cuts[0],q40=cuts[1],q60=cuts[2],q80=cuts[3]))
        frames.append(out)
    f = pd.concat(frames)
    # The same historical events must have settled at both offsets before t+2.
    y = a.slow-a.direct
    times = y.index+np.timedelta64(16,"m")
    decision = f.index+np.timedelta64(2,"m")
    sums = np.r_[0,y.cumsum()]
    left = times.searchsorted(decision-np.timedelta64(60,"D"))
    right = times.searchsorted(decision,side="right")
    f["history_n"] = right-left
    f["slow_edge"] = sums[right]-sums[left]
    f["delay"] = np.where(f.slow_edge>0,6,3)
    f.to_csv(HERE/"predictions.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    pd.DataFrame(params).to_csv(HERE/"fits.csv",index=False)
    a[["direct","slow"]].to_csv(HERE/"history.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    predict(data())
