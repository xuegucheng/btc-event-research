"""Independent audit on locked R23 timestamps, risk labels and calibration."""
from math import comb
from events24 import HERE,EX,pd,np,GROUPS,MODELS,RULES,DATES,read,pick


def tail(n,k,m,x):
    return sum(comb(k,i)*comb(n-k,m-i) for i in range(x,min(k,m)+1))/comb(n,m)


def main():
    a = read()
    ledger = pd.read_csv(EX/"R23/run01/ledger.csv.gz",index_col="t",parse_dates=True)
    ledger = ledger[(ledger.group=="all")&(ledger.rule=="combo")&(ledger.action=="trade")
                    &(ledger.delay==5)&(ledger.bp==2)]
    b = a.loc[ledger.index].copy()
    assert b.original.all() and (ledger.result!=0).all()
    np.testing.assert_array_equal(b.stress,ledger.result>0)
    fixed,bins,vol,classes = [],[],[],[]
    for rule in RULES:
        b["keep_"+rule] = pick(b,"original",rule)
    b.to_csv(HERE/"locked.csv",index_label="t")
    for period,(start,end) in DATES.items():
        h = b[(b.index>=start)&(b.index<end)]
        n,w,k = len(h),int(h.stress.sum()),int((h.class4=="micro").sum())
        for rule in RULES:
            kept = h[h["keep_"+rule]]
            m,j = len(kept),int(kept.stress.sum())
            blocked = k-int((kept.class4=="micro").sum())
            fixed.append(dict(period=period,rule=rule,n=n,winners=w,flips=k,kept=m,win=j,
                missed=w-j,blocked=blocked,other_loss_removed=n-m-(w-j)-blocked,
                rate=j/m if m else np.nan,pnl=18*j-10*m,p_keep=tail(n,w,m,j),
                p_block=tail(n,k,n-m,blocked)))
        for name in GROUPS:
            f = a[(a.index>=start)&(a.index<end)&a[name]]
            for band,g in f.groupby("vol_band"):
                vol.append(dict(period=period,group=name,band=band,n=len(g),mean=g.net.mean(),
                    median=g.net.median(),rate=g.stress.mean(),micro=(g.class4=="micro").mean(),
                    conditional=(g.class4=="micro").sum()/(g.p15>g.p5).sum()))
            for cls in ["win","micro","flatdown","down"]:
                p = f[("four" if cls=="win" else cls)+"_score"]
                classes.append(dict(period=period,group=name,label=cls,n=len(f),pred=p.mean(),
                    actual=(f.class4==cls).mean(),loss=-np.log(p[f.class4==cls].clip(1e-12)).sum()/len(f)))
            for tag in MODELS:
                z = f[f.p15>f.p5] if tag=="safe" else f
                bp = {"up":0,"c3":3,"c5":5}.get(tag,2)
                for i,g in [(0,z),*z.groupby(tag+"_bucket")]:
                    p = g[tag+"_score"].clip(1e-12,1-1e-12)
                    y = (g.p15*(1-bp/10000)>g.p5).astype(float)
                    bins.append(dict(period=period,group=name,model=tag,bin=i,n=len(g),
                        pred=g[tag+"_score"].mean(),actual=g.net.mean() if tag=="mean" else y.mean(),
                        stress=g.stress.mean(),micro=(g.class4=="micro").mean(),
                        logloss=-(y*np.log(p)+(1-y)*np.log1p(-p)).mean() if tag!="mean" else np.nan))
    for name,rows in [("fixed",fixed),("bins",bins),("vol",vol),("classes",classes)]:
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False)


if __name__=="__main__":
    main()
