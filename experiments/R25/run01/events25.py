"""Causal down-risk predictions and rolling thresholds on past positive cases."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R24/run01"))
import events24 as prev
from events24 import markets,pool,r19,bt,pd,np,DATES,old,FEATURES,MAIN,logistic
TARGETS = [70,80,90]
SCORES = ["risk","gap","up","cover","indirect","risk5","risk10"]
FILTERS = [s+"_"+str(t) for s in SCORES for t in TARGETS]
PRIMARY = FILTERS[:6]
RULES = ["original","strict"]+FILTERS+["rescue_risk","rescue_gap"]
ABLATE = ["impact","impact_strict","space_strict","only_strict"]
def read():
    return pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")



def models(tr,te):
    x = tr[FEATURES].astype(float)
    med = x.median()
    x = x.fillna(med)
    mu,sd = x.mean(),x.std().replace(0,1)
    def design(df):
        z = ((df[FEATURES].astype(float).fillna(med)-mu)/sd).clip(-5,5)
        return np.column_stack([np.ones(len(z)),z])
    u,v = design(tr),design(te)
    for bp in (2,5,10):
        y = (tr.p15*(1+bp/10000)<tr.p5).values
        ins,p = logistic(u,v,y,np.ones(len(tr),bool))
        yield bp,ins,p,y.mean()


def main():
    m = markets()
    h = pd.concat([pool(p) for p in bt.PERIODS])
    h = h[r19.build(m,h).valid].copy()
    path = old.path(m,h)
    h["share"],h["r2"] = path.share,path.r2
    t = m.index.get_indexer(h.index)
    p = m.perp.to_numpy()
    h["i0"] = 1e4*(1-p[t-1]/p[t-3])/h.early.where(h.early>0)
    h["i1"] = 1e4*(1-p[t+1]/p[t-1])/h.late.where(h.late>0)
    assert (h.late>0).all()
    h["before_rally"] = h.r2<.5
    h["eligible"] = h.before_rally&(h.i0>0)
    h["weak"] = h.eligible&(h.i1<=h.i0/2)
    h["net"] = 1e4*np.log(h.p15*.9998/h.p5)
    a = prev.read()
    assert a.index.equals(h.loc["2024-07-01":].index)
    np.testing.assert_array_equal(a.weak,h.loc[a.index,"weak"])
    a["strict"] = a.original&(a.c2_score>5/9)
    a["impact_strict"] = a.impact&(a.c2_score>5/9)
    a["space_strict"] = a["all"]&a.space&(a.c2_score>5/9)
    a["only_strict"] = a["all"]&(a.c2_score>5/9)
    a["up"] = a.up_score
    a["cover"] = a.c2_score
    a["indirect"] = 1-a.down_score
    fits,cuts = [],[]
    for month,te in h.loc["2024-07-01":].groupby(pd.Grouper(freq="MS")):
        tr = h[h.index+np.timedelta64(16,"m")<month]
        for bp,ins,p,base in models(tr,te):
            edges = np.quantile(ins,[.2,.4,.6,.8])
            a.loc[te.index,f"pr{bp}"] = p
            a.loc[te.index,f"q{bp}"] = np.searchsorted(edges,p,side="right")+1
            a.loc[te.index,f"prior{bp}"] = base
            fits.append([month,tr.index.max(),len(tr),len(te),bp,*edges])
    for bp in [2,5,10]:
        a["risk" if bp==2 else f"risk{bp}"] = 1-a[f"pr{bp}"]
        a[f"down{bp}"] = a.p15*(1+bp/10000)<a.p5
    np.testing.assert_array_equal(a.down2,a.class4=="down")
    a["gap"] = a.cover-a.pr2
    for rule in FILTERS:
        a[rule] = False
    for month,te in a.groupby(pd.Grouper(freq="MS")):
        hist = a[(a.index+np.timedelta64(16,"m")<month)&a.original&(a.stress==1)]
        for s in SCORES:
            levels = hist[s].quantile([.3,.2,.1]).values
            for target,cut in zip(TARGETS,levels):
                if len(hist)>=10:
                    a.loc[te.index,s+"_"+str(target)] = te.original&(te[s]>=cut)
                cuts.append([month,s,target,len(hist),hist.index.max(),cut])
    for s in SCORES[:2]:
        a["rescue_"+s] = a.strict|a[s+"_80"]
    pd.DataFrame(fits,columns="month last n scored bp q20 q40 q60 q80".split()).to_csv(HERE/"fits.csv",index=False)
    pd.DataFrame(cuts,columns="month score target winners last cutoff".split()).to_csv(HERE/"cuts.csv",index=False)
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})
    print(a.groupby(a.index.year)[["original","strict","risk_80","gap_80"]].sum())


if __name__=="__main__":
    main()
