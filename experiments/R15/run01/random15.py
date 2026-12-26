"""Exact-count trade thinning and candidate thinning with risk replay."""
from study15 import HERE,pd,np,execute

N = 10000


def simulate(src,count,risk,rng):
    # One column per time-ordered opportunity. Uniform random ranks, no replacement.
    size = len(src)
    assert 0<count<=size
    ok = np.zeros((N,size),bool)
    for start in range(0,N,500):
        ids = np.argpartition(
            rng.random((500,size)),count-1,axis=1)[:,:count]
        ok[start+np.arange(500)[:,None],ids] = True
    assert (ok.sum(1)==count).all()
    y = src.result.to_numpy()
    if risk:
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
    rng = np.random.default_rng(15102)
    logs = pd.read_csv(HERE/"ledger.csv.gz",index_col="t",parse_dates=True)
    df = pd.read_csv(HERE/"summary.csv")
    rows = []
    for r in df.itertuples():
        if r.rule=="base":
            continue
        for ref in (["base","dual","A"] if r.rule=="D" else ["base"]):
            f = logs[(logs.period==r.period)&(logs.parent==r.parent)&(logs.rule==ref)]
            for risk in [False,True]:
                src = f if risk else f[f.action=="trade"]
                z = simulate(src,r.candidates if risk else r.n,risk,rng)
                row = dict(period=r.period,parent=r.parent,rule=r.rule,ref=ref,
                           mode="signals" if risk else "trades",rounds=N,
                           observed=r.pnl,observed_dd=r.dd,
                           p=(1+(z["pnl"]>=r.pnl).sum())/(1+N),
                           dd_le=(z["dd"]<=r.dd).mean())
                for k,v in z.items():
                    for stat,val in zip(["low","mid","high"],np.quantile(v,[.025,.5,.975])):
                        row[k+"_"+stat] = val
                rows.append(row)
    rand = pd.DataFrame(rows)
    rand.to_csv(HERE/"random.csv",index=False)
    verdict = []
    for (parent,rule),g in df[df.rule.isin(list("ABCD"))].groupby(["parent","rule"]):
        _,v,t = g.itertuples()
        q = rand[(rand.parent==parent)&(rand.rule==rule)&(rand.ref=="base")&
                 (rand["mode"]=="trades")].set_index("period")
        enough = min(v.win+v.loss,t.win+t.loss)>=200
        stable = enough and g.rate.min()>5/9 and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
        better = v.delta>0 and t.paired>=19000 and t.dlo>0
        beats_random = v.pnl>q.at["validation","pnl_mid"] and q.at["test","p"]<.05/8
        verdict.append(dict(parent=parent,rule=rule,enough=enough,stable=stable,
                            better=better,beats_random=beats_random))
    pd.DataFrame(verdict).to_csv(HERE/"verdict.csv",index=False)


if __name__=="__main__":
    main()
