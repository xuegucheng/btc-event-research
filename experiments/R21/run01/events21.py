"""Expanded universe; R10/R11 feature definitions with a lower z floor."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R20/run01"))
from events20 import markets, DATES, MAIN, bt, np, pd, read
import predict19 as r19
import forecast as fc
from support import inputs, frozen
sys.path.insert(0,str(EX/"R15/run01"))
from study15 import states


def features(x):
    a=bt.signals(x)
    a=a[(a.sd>0)&((a.p0-a["mean"]).abs()>=1.5*a.sd)].copy()
    a["C1"]=np.sign(a["mean"]-a.p0).astype(int)
    a["weekend"]=a.index.weekday>=5
    a["asia"]=a.index.hour<8
    a["z"]=(a.p0-a["mean"]).abs()/a.sd
    a["recovery"]=a.C1*(a.p2-a.p0)/a.sd
    i=x.index.get_indexer(a.index)[:,None]+np.arange(-5,2)
    for k in ("spot","perp"):
        v=-a.C1.to_numpy()[:,None]*x[k+"_v"].to_numpy()[i]
        q=x[k+"_q"].to_numpy()[i]
        a[k+"_pre"]=v[:,:5].sum(1).round(8)/q[:,:5].sum(1)
        a[k+"_recent"]=v[:,5:].sum(1).round(8)/q[:,5:].sum(1)
        a[k+"_last"]=v[:,-1]/q[:,-1]
        a[k+"_activity"]=np.log(q[:,5:].mean(1)/q[:,:5].mean(1))
        a[k+"_fraction"]=(v>0).mean(1)
        if k=="perp":
            a["three"]=(v[:,2:5]>0).all(1)
            a["broken"]=(v[:,5:]<=0).any(1)
    a["pool"]=(a.perp_pre>0)&a[["spot_pre","spot_recent","perp_recent"]].notna().all(axis=1)
    a["active"]=a.pool&(a.perp_recent>0)
    a["A"]=a.pool&(a.perp_recent<a.perp_pre/2)
    a["B"]=a.active&(a.spot_recent<=0)
    a["C"]=a.pool&a.three&a.broken
    return a


def candidates(x):
    a=features(x)
    a=a[(a.C1==1)&~a.weekend].copy()
    a["all_up"]=True
    t=x.index.get_indexer(a.index)
    ids=t[:,None]+np.arange(-5,2)
    q=x.perp_q.to_numpy()[ids]
    sell=-x.perp_v.to_numpy()[ids]
    lows=x.low.to_numpy()[ids]
    a["sell5"]=sell[:,:5].sum(1).round(8)
    a["early"]=sell[:,3:5].sum(1).round(8)
    a["late"]=sell[:,5:].sum(1).round(8)
    a["impact5"]=-1e6*a.shock/a.sell5.where(a.sell5>0)
    a["impact_before"]=1e6*(1-a.p0/x.price.to_numpy()[t-2])/a.early.where(a.early>0)
    a["impact_after"]=1e6*(1-a.p2/a.p0)/a.late.where(a.late>0)
    a["low5"]=lows[:,:5].min(1)
    a["low2"]=lows[:,5:].min(1)
    a["volume5"]=q[:,:5].sum(1).round(8)
    a["volume2"]=q[:,5:].sum(1).round(8)
    a["B"]=a.active&(a.impact_before>0)&(a.impact_after<=a.impact_before/2)
    a["C"]=a.active&(5*a.volume2>2*a.volume5)&(a.low2>=a.low5)
    return a


def pool(period):
    x = inputs(period)
    a = candidates(x)
    a = a[a.active].copy()
    a["orig"] = a["mean"]-a.p0>=2*a.sd
    a["log_sell"] = np.log1p(a.sell5)
    angle = (a.index.hour*60+a.index.minute)*np.pi/720
    a["sin"],a["cos"] = np.sin(angle),np.cos(angle)
    for j in range(3,17):
        a[f"p{j}"] = x.price.shift(-j).reindex(a.index)
    a["pressure"] = frozen.outcomes(a,x).ended
    a["joint"] = ((a.p6>a.p3)&(a.p13>a.p3)).astype(float)
    b = a.dropna(subset=[f"p{j}" for j in range(3,17)])
    print(period,len(a),len(b),b.orig.sum(),flush=True)
    return b


def main():
    h = pd.concat([pool(period) for period in bt.PERIODS])
    m = markets()
    a = r19.build(m,h)
    a["orig"],a["z"] = h.orig,h.z
    t = m.index.get_indexer(a.index)[:,None]
    v = -m.perp_v.to_numpy()[t+np.arange(-5,2)]
    p = m.perp.to_numpy()[t+np.arange(-6,0)]
    d = np.maximum(0,1-p[:,1:]/p[:,:-1])
    a["drop_share"] = d.max(1)/np.where(d.sum(1)>0,d.sum(1),np.nan)
    warm = (a.index<"2024-07-01")&a.valid
    cuts = []
    for name,k in [("sell","concentration"),("price","drop_share")]:
        edges = a.loc[warm,k].quantile([.2,.4,.6,.8]).values
        threshold = a.loc[warm&a.orig,k].median()
        cuts.append([name,threshold,*edges])
        a[name] = a[k]>=threshold
        a[name+"_bin"] = np.where(a[k].isna(),0,np.searchsorted(edges,a[k])+1)
    pd.DataFrame(cuts,columns="name threshold q20 q40 q60 q80".split()).to_csv(HERE/"cuts.csv",index=False)
    a["burst"] = a.avoid&a.sell
    a["drop"] = a.avoid&a.price
    a["fade"] = a.burst&(5*v[:,5:].sum(1).round(8)<=v[:,:5].sum(1).round(8))
    a["spot_ok"] = a.burst&(a.spot2>=0)
    a = a.loc["2024-07-01":,["C1","orig","z","valid","avoid","sell","price","burst","drop",
        "fade","spot_ok","sell_bin","price_bin","concentration","drop_share","stress","p3","p4","p5","p13","p14","p15"]].copy()
    fits = []
    for tag,hist in [("old",h[h.orig]),("wide",h)]:
        a[tag+"_state"] = states(hist,a.index+np.timedelta64(2,"m")).A.values
        for month,te in h.loc["2024-07-01":].groupby(pd.Grouper(freq="MS")):
            tr = hist[hist.index+np.timedelta64(16,"m")<month]
            for k in ["pressure","joint"]:
                v,p,base,n = fc.fit(tr,te,k)
                cut = np.quantile(v,.8)
                a.loc[te.index,tag+"_"+k] = (p>=cut).astype(int)
                fits.append([tag,month,tr.index.max(),k,n,cut,len(te)])
        a[tag] = a[[tag+"_"+k for k in ["state","pressure","joint"]]].eq(1).all(axis=1)
    old = read().loc["2024-07-01":]
    assert a[a.orig&a.valid].index.equals(old.index)
    for k in ["Y","burst","drop","fade","spot_ok","stress"]:
        np.testing.assert_array_equal(a.loc[old.index,"old" if k=="Y" else k],old[k])
    print(a.groupby([a.index.year,"orig"]).valid.agg(["size","sum"]),flush=True)
    pd.DataFrame(fits,columns="mode month last target n cut scored".split()).to_csv(HERE/"fits.csv",index=False)
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
