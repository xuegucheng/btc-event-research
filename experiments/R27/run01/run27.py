"""Variable fills, original decision-time reservation and chronological account limits."""
from events27 import HERE,EX,read,PRIMARY,RULES,DATES,np,pd,bt,sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot


def simulate(a,wait,bp,log=False):
    # Integer minutes from t+2 to fill, -1 for no order. All triggers end before next signal.
    wait = np.asarray(wait,dtype=int)
    if wait.ndim==1:
        wait = wait[:,None]
    price = a[[f"p{j}" for j in range(2,19)]].to_numpy()
    free = np.full(wait.shape[1],-1)
    used,loss,n,w,pnl = np.zeros((5,wait.shape[1]),int)
    day = None
    rows = []
    for i,t in enumerate(a.index):
        minute = t.value//60_000_000_000+2
        if minute//1440!=day:
            day = minute//1440
            used.fill(0)
            loss.fill(0)
        d = wait[i]
        entry = price[i,d.clip(min=0)]
        end = price[i,d.clip(min=0)+10]*(1-bp/10000)
        r = np.sign(end-entry).astype(int)
        reason = np.select([d<0,minute<free,used>=8,loss>=3,pnl< -9990],[1,2,3,4,5],default=0)
        take = reason==0
        free[take] = minute+d[take]+10
        used += take
        loss[take] = np.where(r[take]<0,loss[take]+1,0)
        y = np.where(r>0,8,np.where(r<0,-10,0))
        pnl += take*y
        n += take
        w += take&(r>0)
        if log and d[0]>=0:
            rows.append([t,a.strict.iloc[i],d[0],entry[0],end[0],r[0],y[0],
                         ["trade","skip","overlap","cap","stop","funds"][reason[0]],10000+pnl[0]])
    if not log:
        return n,w,pnl
    z = pd.DataFrame(rows,columns="t core wait entry exit result pnl action equity".split()).set_index("t")
    z.index = pd.DatetimeIndex(z.index)
    z["side"],z["underlying"] = 1,z.result
    return z


def main():
    f = read()
    reference = pd.read_csv(EX/"R26/run01/summary.csv")
    rng = np.random.default_rng(27101)
    daily_rng = np.random.default_rng(27103)
    rows,months,logs,changes = [],[],[],[]
    for period,(start,end) in DATES.items():
        if period=="warm":
            continue
        a = f[(f.index>=start)&(f.index<end)]
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),10000).astype(float)
        dw = daily_rng.multinomial(len(days),np.full(len(days),1/len(days)),10000)
        refs = {}
        def replay(group,rule,main_wait,lag,bp,offset):
            key = dict(period=period,group=group,rule=rule,main_wait=main_wait,lag=lag,bp=bp)
            wait = np.where(a.strict,main_wait,offset)
            log = simulate(a,wait,bp,True)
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
            if rule in ["fixed","strict"] and (group!="merged" or main_wait==lag):
                d = lag if rule=="fixed" else main_wait
                tag = "strict" if rule=="strict" else "gap0"
                r = reference.query("period==@period and group==@group and rule==@tag and delay==@d+2 and bp==@bp").iloc[0]
                assert all(met[k]==r[k] for k in ["n","win","loss","pnl","dd"])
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
        for bp in [0,2]:
            for d in range(4):
                replay("core","strict",d,-1,bp,-1)
                replay("supp","fixed",-1,d,bp,d)
            for d in range(4):
                for j in range(4):
                    replay("merged","fixed",d,j,bp,j)
            for k in RULES:
                for lag in range(4):
                    offset = np.where(a[k]>=0,a[k]+lag,-1)
                    replay("supp",k,-1,lag,bp,offset)
                    replay("merged",k,3,lag,bp,offset)
    pd.DataFrame(rows).to_csv(HERE/"summary.csv",index=False)
    pd.DataFrame(months).to_csv(HERE/"monthly.csv",index=False)
    pd.DataFrame(changes).to_csv(HERE/"changes.csv",index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
