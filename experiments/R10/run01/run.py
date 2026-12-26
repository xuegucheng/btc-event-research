from signals import HERE,BASE,bt,np,pd,read,features,predict,outcomes

RULES=["original","pool","active","A","B","C","D"]


def stat(g):
    w,l=int((g.y>0).sum()),int((g.y<0).sum())
    return dict(n=len(g),win=w,loss=l,tie=len(g)-w-l,rate=w/(w+l) if w+l else np.nan,
                ended=g.ended.mean(),joint=((g.perp_future>0)&(g.spot_future>0)).mean())


def trace(g):
    p=g[[f"perp{i}" for i in range(13)]].to_numpy()
    s=g[[f"spot{i}" for i in range(13)]].to_numpy()
    persistence=(p>0).cumprod(axis=1)
    return [dict(minutes=i+1,n=len(g),avg=p[:,i].mean(),positive=(p[:,i]>0).mean(),
                 both=((p[:,i]>0)&(s[:,i]>0)).mean(),unbroken=persistence[:,i].mean(),
                 first_end=((persistence[:,:i].sum(1)==i)&(p[:,i]<=0)).mean())
            for i in range(13)]


def evaluation(g,limits):
    p=g.score.clip(1e-12,1-1e-12)
    y=g.ended
    pos=y.sum()
    neg=len(y)-pos
    def loss(q):
        return -(y*np.log(q)+(1-y)*np.log(1-q)).mean()
    return dict(n=len(g),forecast=p.mean(),actual=y.mean(),hit=stat(g)["rate"],
                auc=(p.rank()[y==1].sum()-pos*(pos+1)/2)/(pos*neg),
                logloss=loss(p),constant=loss(limits.base.iloc[0]))


def diagnostic(a,future,label,limits):
    all_events=a.join(future)
    pool=all_events[all_events.pool]
    kept=[]
    for t in pool.index:
        if not kept or t.value-kept[-1].value>=900_000_000_000:
            kept.append(t)
    g=pool.loc[kept].dropna(subset=[f"{k}{i}" for k in ("spot","perp") for i in range(13)])
    print(label,"pool, spaced, complete",len(pool),len(kept),len(g))
    for weekend,h in g.groupby("weekend"):
        for area,q in [("day",h),("asia",h[h.asia])]:
            info=dict(period=label,weekend=weekend,area=area)
            for side,part in [("both",q),("up",q[q.C1>0]),("down",q[q.C1<0])]:
                for row in trace(part):
                    paths.append(dict(**info,side=side,**row))
                masks={"pool":part.pool,"A":part.A,"not_A":~part.A,"active":part.active,
                       "C":part.C,"continued":part.three&~part.broken,
                       "ended":part.active&(part.ended==1),"persist":part.active&(part.ended==0),
                       "D":part.D}
                for k in (True,False):
                    for j in (True,False):
                        masks[f"perp{int(k)}_spot{int(j)}"]=((part.perp_recent>0)==k)&((part.spot_recent>0)==j)
                for name,mask in masks.items():
                    groups.append(dict(**info,side=side,group=name,**stat(part[mask])))
    model=all_events[~a.weekend&a.active].dropna(subset=["score","ended"])
    for name,part in [("all",model),("selected",model[model.D]),("other",model[~model.D])]:
        prediction.append(dict(period=label,group=name,**evaluation(part,limits)))
    for bin_id,part in model.groupby(np.searchsorted(limits.edge,model.score,side="right")):
        bins.append(dict(period=label,quintile=bin_id+1,**evaluation(part,limits)))
    study=g[~g.weekend&g.active]
    return study,model


def boot(a,b,col,start,weights):
    def rate(g):
        counts=np.zeros((weights.shape[1],2))
        day=(g.index.normalize()-start).days.to_numpy()
        week=(day+start.weekday())//7
        y=g[col].to_numpy()
        np.add.at(counts,week,np.column_stack((y>0,y!=0 if col!="ended" else np.isfinite(y))).astype(int))
        z=weights@counts
        with np.errstate(invalid="ignore"):
            return counts[:,0].sum()/counts[:,1].sum(),z[:,0]/z[:,1]
    r,dist=rate(a)
    if b is not None:
        control,d=rate(b)
        r-=control
        dist-=d
    q=.025/4
    lo,hi,low95,high95=np.nanquantile(dist,[q,1-q,.025,.975])
    return dict(estimate=r,lo=lo,hi=hi,low95=low95,high95=high95,valid=np.isfinite(dist).sum())


def run():
    prior=pd.read_csv(BASE/"run02/ledger.csv.gz",parse_dates=["t"],index_col="t")
    for label,(lo,hi) in bt.PERIODS.items():
        start,end=pd.Timestamp(lo),pd.Timestamp(hi)
        days=pd.date_range(start,end,inclusive="left")
        nw=(len(days)-1+start.weekday())//7+1
        weights=np.random.default_rng(10101).multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        x=read(label)
        a=features(x)
        limits=predict(a)
        a["original"]=True
        a["period"]=label
        w=a[~a.weekend]
        for rule in RULES:
            subset=w[w[rule]]
            for delay in [3,5]:
                log=bt.execute(subset,"C1",delay)
                log["rule"]=rule
                log["delay"]=delay
                b=log[log.action=="trade"]
                if rule=="original" and delay==3:
                    ref=prior[(prior.period==label)&(prior.strategy=="C1")&(prior.index.weekday<5)]
                    assert ref.index.equals(log.index)
                    assert ref.action.equals(log.action)
                    np.testing.assert_array_equal(ref.result,log.result)
                logs.append(log[["period","rule","delay","side","action","result","pnl","equity"]])
                net=b.pnl.groupby(b.index.month).sum().reindex(days.month.unique(),fill_value=0)
                info=dict(period=label,rule=rule,delay=delay)
                rows.append(dict(**info,signals=len(log),coverage=len(b)/len(w),
                                 daily=len(b)/sum(days.weekday<5),**bt.metrics(b),
                                 green=(net>0).sum(),without_best=net.sum()-net.max(),
                                 **boot(b,None,"result",start,weights)))
                for m in net.index:
                    part=b[b.index.month==m]
                    months.append(dict(**info,month=m,**bt.metrics(part)))
                for side,part in b.groupby("C1"):
                    sides.append(dict(**info,side=side,**bt.metrics(part)))
        # Future flow is only materialized after account decisions are final.
        future=outcomes(a,x)
        study,model=diagnostic(a,future,label,limits)
        for name,left,right,col in [("realized",study[study.ended==1],study[study.ended==0],"y"),
                                    ("forecast",model[model.D],model,"ended"),
                                    ("hit",model[model.D],model,"y")]:
            differences.append(dict(period=label,metric=name,**boot(left,right,col,start,weights)))
        scores.append(a[["period","C1","weekend","pool","active","three","broken","A","B","C","D",
                         "score","spot_pre","spot_recent","perp_pre","perp_recent"]].join(
                             future[["ended","y","spot_future","perp_future"]]))
    s=pd.DataFrame(rows)
    val=s[(s.period=="validation")&(s.delay==3)].set_index("rule")
    s["passed"]=(s.period=="test")&(s.delay==3)&s.rule.isin(list("ABCD"))&(s.win+s.loss>=200)&(s.pnl>0)&(s.green>=6)&(s.without_best>0)&(s.lo>5/9)&(s.valid>=19000)&s.rule.map((val.pnl>0)&(val.win+val.loss>=200))
    s.to_csv(HERE/"summary.csv",index=False)
    for name,items in [("monthly",months),("side",sides),("differences",differences),("path",paths),
                       ("groups",groups),("forecast",prediction),("calibration",bins)]:
        pd.DataFrame(items).to_csv(HERE/f"{name}.csv",index=False)
    for name,items in [("ledger",logs),("signals",scores)]:
        pd.concat(items).to_csv(HERE/f"{name}.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    paths,groups,prediction,bins,logs,rows,months,sides,differences,scores=([] for _ in range(10))
    run()
