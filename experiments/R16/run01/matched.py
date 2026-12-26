"""Matched time controls, with R15 vectorized risk engine."""
from study16 import HERE, DATES, np, pd, account
from study15 import execute

N = 10000


def simulate(src,keep,rng):
    size = len(src)
    ok = np.zeros((N,size),bool)
    bins = src.index.month*10+src.index.hour//4
    for code in np.unique(bins):
        idx = np.flatnonzero(bins==code)
        count = keep.iloc[idx].sum()
        if count:
            ranks = np.argpartition(rng.random((N,len(idx))),count-1,axis=1)[:,:count]
            ok[np.arange(N)[:,None],idx[ranks]] = True
        assert (ok[:,idx].sum(1)==count).all()
    assert (ok.sum(1)==keep.sum()).all()
    y = src.result.to_numpy()
    first = ok[0].copy()
    free = np.full(N,-100)
    used,loss = np.zeros(N,int),np.zeros(N,int)
    day = None
    for i,t in enumerate(src.index):
        if day!=t.date():
            day = t.date()
            used.fill(0)
            loss.fill(0)
        minute = int(t.value//60_000_000_000)
        take = ok[:,i]
        take &= (minute+2>=free)&(used<8)&(loss<3)
        free[take] = minute+13
        used += take
        if y[i]<0:
            loss += take
        else:
            loss[take] = 0
    # R13's general engine reads the late prices even with offset fixed at 3.
    check = execute(src[first].assign(p3=src.entry,p13=src.exit,p6=np.nan,p16=np.nan),3)
    assert check[check.action=="trade"].index.equals(src.index[ok[0]])
    wins = ok[:,y==1].sum(1)
    losses = ok[:,y==-1].sum(1)
    eq = np.zeros((N,size+1),np.int32)
    np.cumsum(ok*np.where(y==1,8,y*10).astype(np.int16),axis=1,out=eq[:,1:])
    dd = (np.maximum.accumulate(eq,axis=1)-eq).max(1)
    assert (eq[:,-1]==8*wins-10*losses).all()
    return dict(n=ok.sum(1),rate=wins/(wins+losses),pnl=eq[:,-1],dd=dd)



def main():
    f = pd.read_csv(HERE/"signals.csv.gz",index_col="t",parse_dates=True)
    rng = np.random.default_rng(16102)
    rows = []
    for period,(start,end) in DATES.items():
        for k in "XYIU":
            a = f[f[k]&(f.index>=start)&(f.index<end)]
            keep = a.w100_300 & a.pressure
            log,_ = account(a)
            assert len(log)==len(keep)
            _,b = account(a[keep])
            z = simulate(log[["entry","exit","result"]],keep,rng)
            row = dict(period=period,rule=k,pool=len(a),kept=keep.sum(),trades=len(b),
                       observed=b.pnl.sum(),p=(1+(z["pnl"]>=b.pnl.sum()).sum())/(1+N))
            for name,v in z.items():
                for stat,val in zip(["low","mid","high"],np.quantile(v,[.025,.5,.975])):
                    row[name+"_"+stat] = val
            rows.append(row)
    res = pd.DataFrame(rows)
    res["beats"] = False
    for k,g in res.groupby("rule"):
        _,v,t = g.itertuples()
        res.loc[g.index[-1],"beats"] = v.observed>v.pnl_mid and t.p<.05/4
    res.to_csv(HERE/"matched.csv",index=False)


if __name__=="__main__":
    main()
