from grid import HERE, PARAMS, BASE, BE, bt, pd, np, key, run_period, save, extra_prices


def infer(daily):
    w,c = daily[:,:,0], daily[:,:,1]
    rate = w.sum(0)/c.sum(0)
    residual = w-c*rate
    scale = np.sqrt((residual**2).sum(0))
    se = scale/c.sum(0)
    normal = residual/np.where(scale>0,scale,1)
    weight = np.random.default_rng(8301).multinomial(len(c),np.full(len(c),1/len(c)),20000).astype(float)
    critical = np.quantile(np.abs(weight@normal).max(axis=1),.95)
    with np.errstate(invalid="ignore"):
        boot = (weight@w)/(weight@c)
    low,high = np.nanquantile(boot,[.025,.975],axis=0)
    print("critical value",critical)
    return dict(lo=np.where(scale>0,rate-critical*se,np.nan),hi=np.where(scale>0,rate+critical*se,np.nan),
                low95=low,high95=high,valid=np.isfinite(boot).sum(0))


def main():
    pick = pd.read_csv(HERE/"ranking.csv").code.iloc[0]
    assert pick=="120-35-up-repeat"
    bt.HERE=HERE
    raw,_=bt.data()
    assert (HERE/"inputs.csv").read_bytes()==(HERE.parent/"run01/inputs.csv").read_bytes()
    test = run_period(raw.loc["2026"],"test",PARAMS)
    save([test],"test")
    s,m,_,daily = test
    summary = s.assign(**infer(daily))
    dev = pd.read_csv(HERE/"dev_summary.csv")
    for period in ("train","validation"):
        part = dev[dev.period==period].set_index("code")
        for field in ("rate","pnl","n","tie"):
            summary[period+"_"+field] = s.code.map(part[field])
    months = m.pivot(index="code",columns="month",values="pnl")
    summary["green"] = s.code.map((months>0).sum(axis=1))
    summary["worst"] = s.code.map(months.min(axis=1))
    summary["exclude_best"] = s.pnl-s.code.map(months.max(axis=1))
    summary["enough"] = ((s.n-s.tie>=200)&(summary.train_n-summary.train_tie>=200)&
                         (summary.validation_n-summary.validation_tie>=200))
    summary["positive"] = (s.pnl>0)&(summary.train_pnl>0)&(summary.validation_pnl>0)
    summary["stable"] = (summary.enough & summary.positive & (summary.green>=6)&
                         (summary.exclude_best>0)&(summary.lo>BE))
    summary.to_csv(HERE/"review.csv",index=False)
    print(summary.loc[summary.code==pick].T)
    print("profitable, three periods, stable",sum(s.pnl>0),sum(summary.positive),sum(summary.stable))
    prices = extra_prices()
    parts = []
    for label,start,end in [("history","2023-01-01","2024-01-01"),("dec","2026-12-01","2026-12-25")]:
        p = prices.reindex(pd.date_range(start,end,freq="min",inclusive="left"))
        assert p.notna().all()
        parts.append(run_period(pd.DataFrame(dict(price=p)),label,
                                [v for v in PARAMS if v==BASE or key(v)==pick],True))
    save(parts,"extra")


if __name__=="__main__":
    main()
