"""Paired UTC day resampling and turnover of identical late entries."""
from events23 import HERE,read,DATES,pd,np


def main():
    a = read()
    log = pd.read_csv(HERE/"ledger.csv.gz",index_col="t",parse_dates=True)
    log = log[(log.group=="all")&(log.rule=="combo")&(log.action=="trade")&(log.delay==5)]
    rng = np.random.default_rng(23103)
    rows,flips = [],[]
    for period,(start,end) in DATES.items():
        f = a[(a.index>=start)&(a.index<end)&a["all"]]
        days = pd.date_range(start,end,inclusive="left")
        w = rng.multinomial(len(days),np.full(len(days),1/len(days)),10000)
        def stat(v):
            d = v.groupby(v.index.normalize()).agg(["sum","count"]).reindex(days,fill_value=0)
            num,den = (w@d.to_numpy()).T
            return v.mean(),num/np.where(den>0,den,np.nan)
        def save(label,point,samples):
            lo,hi = np.nanquantile(samples,[.025,.975])
            rows.append(dict(period=period,metric=label,point=point,lo=lo,hi=hi))
        for k in ["end3","end5","stress"]:
            x,b = stat(f.loc[f.weak,k])
            y,c = stat(f.loc[f.strong,k])
            save(k+"_weak_minus_strong",x-y,b-c)
        u = log[log.period==period]
        b = u[u.bp==2]
        g = f.loc[b.index]
        save("traded_rate",*stat((b.result>0).astype(float)))
        save("traded_avg",*stat(b.result.map({1:8,-1:-10,0:0})))
        v = 10000*(g.p15/g.p5-1)
        assert ((v>0)==(u[u.bp==0].loc[b.index,"result"]>0)).all()
        flips.append(dict(period=period,same_trades=b.index.equals(u[u.bp==0].index),
                        wins=(v>0).sum(),lost=((v>0)&(b.result<0)).sum(),pnl=b.result.map({1:8,-1:-10,0:0}).sum()))
    pd.DataFrame(rows).to_csv(HERE/"daily.csv",index=False)
    pd.DataFrame(flips).to_csv(HERE/"bias.csv",index=False)


if __name__=="__main__":
    main()
