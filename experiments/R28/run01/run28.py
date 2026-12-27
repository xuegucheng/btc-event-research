"""Chronological execution after observing completed lows and taker flow."""
from events28 import HERE,EX,read,POOLS,RULES,PRIMARY,bt,DATES,np,pd,sys
from run27 import boot,simulate


def account(a,wait,bp):
    z = a.loc[wait>=0,["strict"]].rename(columns={"strict":"core"}).copy()
    z["wait"] = wait[wait>=0]
    price = a.loc[z.index,[f"p{i}" for i in range(2,19)]].values
    ix = np.arange(len(z))
    z["entry"] = price[ix,z.wait.values]
    z["exit"] = price[ix,z.wait.values+10]*(1-bp/10000)
    z["result"] = np.sign(z.exit-z.entry).astype(int)
    z["underlying"],z["side"] = z.result,1
    z["pnl"] = z.result.map({1:8,-1:-10,0:0}).astype(int)
    actions = []
    day,free,balance = None,-1,10000
    for t,d,y in zip(z.index,z.wait,z.pnl):
        minute = t.value//60_000_000_000+2
        if minute//1440!=day:
            day,n,loss = minute//1440,0,0
        if minute<free:
            reason = "overlap"
        elif n>=8:
            reason = "cap"
        elif loss>=3:
            reason = "stop"
        elif balance<10:
            reason = "funds"
        else:
            reason = "trade"
            balance += y
            free = minute+d+10
            n += 1
            loss = loss+1 if y<0 else 0
        actions.append(reason)
    z["action"] = actions
    z["equity"] = 10000+z.pnl.where(z.action=="trade",0).cumsum()
    return z


def main():
    f = read()

    rng = np.random.default_rng(28101)
    daily_rng = np.random.default_rng(28103)
    rows,months,logs,changes = [],[],[],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        annual = f[(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),10000).astype(float)
        dw = daily_rng.multinomial(len(days),np.full(len(days),1/len(days)),10000)
        refs = {}
        def replay(group,rule,main_wait,lag,bp,offset):
            key = dict(pool=pool,period=period,group=group,rule=rule,main_wait=main_wait,lag=lag,bp=bp)
            wait = np.where(a.strict,main_wait,offset)
            log = account(a,wait,bp)
            logs.append(log.assign(**key))
            b = log[log.action=="trade"]
            met = bt.metrics(b)
            if group=="core":
                refs[main_wait,bp] = b
            ref = refs.get((main_wait,bp),b.iloc[:0])
            main = b[b.core==True]
            extra = b[b.core==False]
            for stamp in main.index.symmetric_difference(ref.index):
                changes.append(dict(**key,t=stamp,gained=stamp in main.index))
            monthly = b.pnl.groupby(b.index.to_period("M")).agg(n="size",pnl="sum",
                           win=lambda s:(s>0).sum(),loss=lambda s:(s<0).sum())
            monthly = monthly.reindex(days.to_period("M").unique(),fill_value=0)
            for date,count,net,w,l in monthly.itertuples():
                months.append(dict(**key,month=str(date),n=count,pnl=net,win=w,loss=l,tie=count-w-l,
                                   rate=w/(w+l) if w+l else np.nan))
            p = boot(b,monday,weights)
            mat = pd.DataFrame(dict(w=(b.result>0).astype(int),n=(b.result!=0).astype(int),p=b.pnl,m=1))
            w,n,y,m = (dw@mat.groupby(b.index.normalize()).sum().reindex(days,fill_value=0).values).T
            def ci(v):
                return np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
            lo,hi = ci(w[n>0]/n[n>0])
            al,ah = ci(y[m>0]/m[m>0])
            rows.append(dict(**key,**met,signals=len(log),extra_n=len(extra),extra_win=(extra.pnl>0).sum(),
                        extra_pnl=extra.pnl.sum(),missed=len(ref.index.difference(main.index)),
                        missed_win=len(ref[ref.pnl>0].index.difference(main.index)),
                        delta=met["pnl"]-ref.pnl.sum(),delta_n=len(b)-len(ref),coverage=len(log)/len(a),
                        per_weekday=len(b)/(days.weekday<5).sum(),green=(monthly.pnl>0).sum(),
                        without_best=met["pnl"]-monthly.pnl.max(),lo=lo,hi=hi,avg_lo=al,avg_hi=ah,
                        lower=np.nanquantile(p,.05/4) if np.isfinite(p).any() else np.nan))
        for pool in POOLS:
            a = annual[annual[pool]|annual.strict]
            for bp in [0,2]:
                replay("core","strict",3,-1,bp,-1)
                for k in RULES:
                    for lag in range(4):
                        offset = np.where(a[k]>=0,a[k]+lag,-1)
                        replay("supp",k,-1,lag,bp,offset)
                        replay("merged",k,3,lag,bp,offset)
            print(period,pool,flush=True)
    pd.DataFrame(rows).to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(months).to_csv(HERE/"monthly.csv",index=False)
    pd.DataFrame(changes).to_csv(HERE/"changes.csv",index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
