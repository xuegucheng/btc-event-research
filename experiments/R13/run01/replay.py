from forecast import HERE, EX, DATES, TARGETS, pd, np, bt
import sys
sys.path.insert(0,str(EX/"R11/run01"))
from run import boot

TESTS = ["A","absolute","B","C","two","both","DA","DC"]


def strategies(a):
    direct,joint = a.bin_direct==5,a.bin_joint==5
    return dict(pressure=(a.bin_pressure==5,3),pool=(a.r10.notna(),3),
                r10=(a.r10,3),DB=(a.DB,3),A=(direct,3),absolute=(a.prob_direct>5/9,3),
                B=(a.bin_buyers==5,3),C=(joint,3),two=(a.bin_product==5,3),
                both=(direct&joint,3),DA=(direct,a.delay),DC=(joint,a.delay),
                slowA=(direct,6),slowC=(joint,6))


def execute(a,offset):
    a = a.copy()
    a["offset"] = offset
    a["entry"] = a.p3.where(a.offset==3,a.p6)
    a["exit"] = a.p13.where(a.offset==3,a.p16)
    a["result"] = a["underlying"] = np.sign(a.exit-a.entry).astype(int)
    a["side"] = 1
    a["pnl"] = a.result.map({1:8,-1:-10,0:0})
    day,free,actions = None,pd.Timestamp.min,[]
    for t,d,pnl in a[["offset","pnl"]].itertuples():
        if t.date()!=day:
            day,n,loss = t.date(),0,0
        if t+np.timedelta64(2,"m")<free:
            act = "overlap"
        elif n>=8:
            act = "cap"
        elif loss>=3:
            act = "stop"
        else:
            act = "trade"
            free = t+np.timedelta64(int(d)+10,"m")
            n += 1
            loss = loss+1 if pnl<0 else 0
        actions.append(act)
    a["action"] = actions
    a["equity"] = 10000+a.pnl.where(a.action=="trade",0).cumsum()
    return a


def interval(p):
    return np.isfinite(p).sum(),*np.nanquantile(p,[.025/8,1-.025/8])


def calibration(a,label):
    for k in TARGETS+["product"]:
        target = "joint" if k=="product" else k
        h = a.dropna(subset=[target])
        for band in range(6):
            f = h if not band else h[h["bin_"+k]==band]
            p,y,b = f["prob_"+k],f[target],f["base_"+k]
            def loss(q):
                return -(y*np.log(q)+(1-y)*np.log(1-q)).mean()
            yield dict(period=label,model=k,band=band,n=len(f),forecast=p.mean(),
                       actual=y.mean(),up=f.direct.mean(),logloss=loss(p),constant=loss(b))


def main():
    f = pd.read_csv(HERE/"predictions.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")
    old = pd.read_csv(EX/"R12/run01/summary.csv")
    rows,months,logs,bins = [],[],[],[]
    rng = np.random.default_rng(13101)
    for label,(start,end) in DATES.items():
        a = f[(f.index>=start)&(f.index<end)]
        bins.extend(calibration(a,label))
        days = pd.date_range(start,end,inclusive="left")
        monday = days[0]-np.timedelta64(int(days[0].weekday()),"D")
        nw = (days[-1]-monday).days//7+1
        weights = rng.multinomial(nw,np.full(nw,1/nw),20000).astype(float)
        for rule,(mask,d) in strategies(a).items():
            key = dict(period=label,rule=rule)
            log = execute(a[mask],d)
            logs.append(log[["offset","entry","exit","result","action","equity"]].assign(**key))
            b = log[log.action=="trade"]
            m = bt.metrics(b)
            if label!="warm" and rule in ["r10","DB"]:
                ref = old[(old.period==label)&(old.rule==rule)].iloc[0]
                assert all(m[k]==ref[k] for k in ["win","loss","pnl","dd"])
            profit = []
            for month in days.to_period("M").unique():
                h = b[b.index.to_period("M")==month]
                months.append(dict(**key,month=str(month),**bt.metrics(h)))
                profit.append(h.pnl.sum())
            p = boot(b,monday,weights)
            if rule=="pressure":
                base,rate = p,m["rate"]
            valid,lo,hi = interval(p)
            paired,dlo,dhi = interval(p-base)
            rows.append(dict(**key,**m,valid=valid,lo=lo,hi=hi,paired=paired,
                    delta=m["rate"]-rate,dlo=dlo,dhi=dhi,raw=(log.result>0).mean(),
                    coverage=len(log)/len(a),candidates=len(log),late=(b.offset==6).sum(),
                    per_day=len(b)/(days.weekday<5).sum(),green=sum(x>0 for x in profit),
                    without_best=sum(profit)-max(profit)))
    df = pd.DataFrame(rows)
    verdict = []
    for rule in TESTS:
        h = df[df.rule==rule]
        _,v,t = h.itertuples()
        enough = min(v.win+v.loss,t.win+t.loss)>=200
        stable = enough and h.rate.min()>5/9 and min(v.without_best,t.without_best)>0 and t.green>=6 and t.valid>=19000 and t.lo>5/9
        better = v.delta>0 and t.dlo>0 and t.paired>=19000
        verdict.append(dict(rule=rule,enough=enough,stable=stable,better=better))
    for k,data in dict(summary=rows,monthly=months,calibration=bins,verdict=verdict).items():
        pd.DataFrame(data).to_csv(HERE/(k+".csv"),index=False)
    pd.concat(logs).to_csv(HERE/"ledger.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
