"""Matched candidate sampling and chronological risk replay."""
from predict18 import HERE, DATES, MAIN, MODELS, picks, read, bt, pd, np

N = 10000


def sample(a,pick,rng):
    bins = a.index.month*10+a.vol.to_numpy()
    ok = np.zeros((len(a),N),bool)
    for code in np.unique(bins):
        ids = np.flatnonzero(bins==code)
        n = pick.iloc[ids].sum()
        if n:
            ranks = np.argpartition(rng.random((N,len(ids))),n-1,axis=1)[:,:n]
            ok[ids[ranks],np.arange(N)[:,None]] = True
        assert (ok[ids].sum(0)==n).all()
    assert (ok.sum(0)==pick.sum()).all()
    return ok


def replay(a,ok,d,bp):
    f = a.copy()
    f[f"p{d+10}"] *= 1-bp/10000
    r = np.sign(f[f"p{d+10}"]-f[f"p{d}"]).to_numpy()
    size = ok.shape[1]
    free = np.full(size,-100)
    used,loss,wins,neg,n = np.zeros((5,size),np.int32)
    day = None
    for t,keep,y in zip(a.index,ok,r):
        if t.date()!=day:
            day = t.date()
            used.fill(0)
            loss.fill(0)
        minute = t.value//60_000_000_000
        take = keep & (minute+2>=free)&(used<8)&(loss<3)
        np.copyto(free,minute+d+10,where=take)
        used += take
        n += take
        if y<0:
            loss += take
            neg += take
        else:
            np.copyto(loss,0,where=take)
            if y>0:
                wins += take
    money = 8*wins-10*neg
    for j in [0,-1]:
        log = bt.execute(f[ok[:,j]],"C1",d)
        acct = log[log.action=="trade"]
        assert (len(acct),acct.pnl.sum())==(n[j],money[j])
    return n,wins/(wins+neg),money


def main():
    f = read()
    rng = np.random.default_rng(18102)
    rows = []
    for label,(start,end) in DATES.items():
        pool = f[(f.index>=start)&(f.index<end)]
        for parent in "FYU":
            a = pool if parent=="F" else pool[pool[parent]]
            for rule in MODELS:
                pick = picks(a,parent,rule)
                ok = sample(a,pick,rng)
                subset = ok.any(1)|pick.to_numpy()
                samples = np.column_stack([ok[subset],pick.to_numpy()[subset]])
                for d,bp in MAIN:
                    n,rate,pnl = replay(a[subset],samples,d,bp)
                    rows.append(dict(period=label,parent=parent,rule=rule,delay=d,bp=bp,
                        candidates=pick.sum(),n=n[-1],pnl=pnl[-1],rate=rate[-1],
                        rand_n=np.median(n[:-1]),rand_rate=np.median(rate[:-1]),
                        rand_pnl=np.median(pnl[:-1]),p=(1+(pnl[:-1]>=pnl[-1]).sum())/(N+1)))
            print(label,parent,flush=True)
    pd.DataFrame(rows).to_csv(HERE/"matched.csv",index=False)


if __name__=="__main__":
    main()
