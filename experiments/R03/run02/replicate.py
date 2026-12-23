"""Frozen R03-01 features and thresholds with additional unseen calendar dates."""
import hashlib
import numpy as np
import pandas as pd
from collect import FIRST, HERE, ROOT, DATES, NEW
from run import compare, stats

def prices(days):
    meta=pd.read_csv(HERE.parents[1]/"R05/run01/manifest.csv").set_index("stamp")
    months=sorted(set(d[:7] for d in days))
    # The R05 daily supplement fills the missing day in Binance's June archive.
    if "2026-06-29" in days:
        months.append("2026-06-29")
    pieces=[]
    for stamp in months:
        raw=ROOT.parent/"r05"/f"BTCUSDT-1m-{stamp}.zip"
        assert hashlib.sha256(raw.read_bytes()).hexdigest()==meta.loc[stamp,"sha256"]
        p=pd.read_csv(raw,usecols=[0,1])
        p.index=pd.to_datetime(p.open_time,unit="ms")
        pieces.append(p.open)
    price=pd.concat(pieces).sort_index()
    assert price.index.is_unique
    return price

def make_days(days):
    price=prices(days)
    a=pd.concat([pd.read_parquet(ROOT/(d+".parquet")) for d in days],ignore_index=True)
    assert sorted(a.day.unique())==days and a.groupby("day").size().eq(1440).all()
    is_new=a.day.isin(NEW)
    print("New records",int(a.loc[is_new,"n"].sum()))
    a=a[(a.n>=30)&(a.active>=20)&(a.minute+14<1440)].copy()
    signal=pd.to_datetime(a.day)+pd.to_timedelta(a.minute+1,unit="min")
    for d in (0,1,3):
        entry=signal+pd.to_timedelta(d,unit="min")
        a["r"+str(d)]=np.sign(price.reindex(entry+np.timedelta64(10,"m")).values-price.reindex(entry).values)
    # Volatility through the signal's minute start, with no overnight carry.
    vol=np.log(price).diff().rolling(60).std()
    a["vol"]=vol.reindex(signal-np.timedelta64(1,"m")).values
    a.loc[a.minute<60,"vol"]=np.nan
    a=a.dropna(subset=["r0","r1","r3"])
    print("New eligible minutes",a.day.isin(NEW).sum())
    train=a.day.isin(DATES[:12])
    floor=a.loc[train,"V"].abs().median()
    assert floor==0.3899018210172387
    volcut=a.loc[train,"vol"].median()
    a=a[(a.V.abs()>=floor)&(a.C!=0)].copy()
    a["against"]=a.V*a.C<0
    fit=a[a.day.isin(DATES[:12])]
    cuts=fit.V.abs().quantile([1/3,2/3]).values
    a["cell"]=np.searchsorted(cuts,a.V.abs())+3*(a.volume>fit.volume.median()).astype(int)+6*(a.n>fit.n.median()).astype(int)+12*(a.V>0).astype(int)
    print("Frozen volume thresholds",floor,cuts,fit.volume.median(),fit.n.median(),"diagnostic vol",volcut)
    for col in ["concentration","continuity","response"]:
        threshold=fit[col].median()
        a["high_"+col]=a[col]>=threshold
    keep=[]
    for day,g in a.groupby("day"):
        free=0
        for idx,t in g.minute.items():
            if t>=free:
                keep.append(idx)
                free=t+13
    a=a.loc[keep].copy()
    assert a.groupby("day").minute.diff().dropna().ge(13).all()
    a["high_vol"]=a.vol>volcut
    return a

def verify_first(a):
    old=pd.read_csv(FIRST/"events.csv")
    replay=a[a.day.isin(DATES)].reset_index(drop=True)
    cols=[c for c in old.columns if c not in ["period","matched_test"]]
    pd.testing.assert_frame_equal(replay[cols],old[cols],check_dtype=False,atol=1e-12,rtol=1e-12)
    for period,g in old.groupby("period"):
        row,_=compare(replay.loc[g.index],1)
        expected=pd.read_csv(FIRST/"summary.csv")
        r=expected[(expected.period==period)&(expected.delay==1)].iloc[0]
        for key,x in row.items():
            assert abs(x-r[key])<1e-7,(period,key)
    print("Original events and all main statistics reproduced:",len(old))

def diagnose(g):
    y=np.sign(g.V)*g.r1
    windows={"all":g,"H1":g[g.day<"2026-07"],"H2":g[g.day>="2026-07"]}
    table=[]
    for label,b in windows.items():
        groups={"direction":b.V>0,"volume":(b.cell//3)%2==1,"count":(b.cell//6)%2==1,
                "session":b.minute//480,
                "volatility":b.high_vol.where(b.vol.notna()),
                "concentration":b.high_concentration.where(b.concentration.notna()),
                "continuity":b.high_continuity,"response":b.high_response}
        for key,bins in groups.items():
            for level,h in b.groupby(bins):
                table.append(dict(period=label,feature=key,level=level,**stats(y.loc[h.index])))
    return pd.DataFrame(table)

def main():
    manifest=pd.read_csv(HERE/"manifest.csv")
    assert manifest.day.tolist()==NEW
    a=make_days(sorted(DATES+NEW))
    verify_first(a)
    g=a[a.day.isin(NEW)].copy()
    assert g.day.nunique()==286 and set(g.day).isdisjoint(DATES)
    summary=[]
    for delay in (0,3,1):
        row,test=compare(g,delay)
        summary.append(row)
    g["matched"]=test
    t=g[test]
    g["result"]=np.sign(g.V)*g.r1
    periods=[]
    for name,bins in [("month",g.day.str[:7]),("half",np.where(g.day<"2026-07","H1","H2"))]:
        for label,h in g.groupby(bins):
            reference=h[~h.against & (h.result!=0)].groupby("cell").result.apply(lambda y:(y>0).mean())
            sub=h[h.matched]
            matched=sub[sub.result!=0].cell.map(reference)
            periods.append(dict(period=label,**stats(sub.result),control=matched.mean(),
                                comparable=matched.notna().sum(),common_rate=(sub.loc[matched.dropna().index,"result"]>0).mean()))
    for name,rows in [("summary",summary),("periods",periods),("diagnostics",diagnose(t))]:
        pd.DataFrame(rows).to_csv(HERE/(name+".csv"),index=False,float_format="%.8f")
    g.to_csv(HERE/"events.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print("All volume",stats(g.result),"days with discord",t.day.nunique())

if __name__=="__main__":
    main()
