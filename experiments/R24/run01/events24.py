"""Monthly probability forecasts. Outcomes label only completed training examples."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R23/run01"))
import events23 as prev
from events23 import markets,pool,r19,bt,pd,np,DATES,old,FEATURES,MAIN
GROUPS = ["all","impact","original"]
MODELS = ["up","c2","c3","c5","four","safe","novol","mean"]
RULES = ["base"]+MODELS+["absolute"]
PRIMARY = ["c2","four"]


def read():
    return pd.read_csv(HERE/"events.csv.gz",index_col="t",parse_dates=True,float_precision="round_trip")


def sigmoid(x):
    return 1/(1+np.exp(-x.clip(-40,40)))


def logistic(u,v,y,mask):
    x = u[mask]
    y = y[mask].astype(float)
    beta = np.zeros(x.shape[1])
    penalty = np.diag([0]+[20]*(len(beta)-1))
    for _ in range(60):
        p = sigmoid(x@beta)
        delta = np.linalg.solve((x.T*(p*(1-p)))@x+penalty,x.T@(y-p)-penalty@beta)
        beta += delta
        if abs(delta).max()<1e-9:
            break
    assert abs(delta).max()<1e-8
    return sigmoid(u@beta),sigmoid(v@beta)


def models(tr,te):
    x = tr[FEATURES].astype(float)
    med = x.median()
    x = x.fillna(med)
    mu,sd = x.mean(),x.std().replace(0,1)
    def design(df):
        z = ((df[FEATURES].astype(float).fillna(med)-mu)/sd).clip(-5,5)
        return np.column_stack([np.ones(len(z)),z])
    u,v = design(tr),design(te)
    up = (tr.p15>tr.p5).values
    all_rows = np.ones(len(tr),bool)
    scores = {}
    for b in (0,2,3,5):
        y = (tr.p15*(1-b/10000)>tr.p5).values
        scores["c"+str(b) if b else "up"] = logistic(u,v,y,all_rows)
        if b==2:
            scores["safe"] = logistic(u,v,y,up)
            keep = [True]+[k not in ["rv","strength"] for k in FEATURES]
            scores["novol"] = logistic(u[:,keep],v[:,keep],y,all_rows)
    down = logistic(u,v,(tr.p15*1.0002<tr.p5).values,~up)
    scores["four"] = tuple(i*j for i,j in zip(scores["up"],scores["safe"]))
    scores["mean"] = prev.fit(tr,te,FEATURES)
    return scores,down[1]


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
    a["impact"] = a["all"]&a.weak
    a["original"] = a["all"]&a.combo
    a["class4"] = np.select([a.p15*.9998>a.p5,a.p15>a.p5,a.p15*1.0002>=a.p5],
                            ["win","micro","flatdown"],default="down")
    cuts = pd.read_csv(EX/"R22/run01/cuts.csv",float_precision="round_trip").iloc[0]
    a["vol_band"] = np.searchsorted([cuts.rv1,cuts.rv2],a.rv)+1
    fits = []
    for month,te in h.loc["2024-07-01":].groupby(pd.Grouper(freq="MS")):
        tr = h[h.index+np.timedelta64(16,"m")<month]
        scores,down = models(tr,te)
        for k,(ins,pred) in scores.items():
            edges = np.quantile(ins,[.2,.4,.6,.8])
            a.loc[te.index,k+"_score"] = pred
            a.loc[te.index,k+"_bucket"] = np.searchsorted(edges,pred,side="right")+1
            fits.append([month,tr.index.max(),len(tr),len(te),k,*edges])
        a.loc[te.index,"down_score"] = (1-scores["up"][1])*down
    a["micro_score"] = a.up_score-a.four_score
    a["flatdown_score"] = 1-a.up_score-a.down_score
    assert (a[["micro_score","four_score","flatdown_score","down_score"]]>=0).all().all()
    np.testing.assert_allclose(a.mean_score,a.space_pred,atol=1e-9)
    np.testing.assert_array_equal(a.stress,a.class4=="win")
    pd.DataFrame(fits,columns="month last n scored model q20 q40 q60 q80".split()).to_csv(HERE/"fits.csv",index=False)
    print(a.groupby([a.index.year,"class4"]).size())
    a.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


def pick(a,group,rule):
    if rule=="base":
        return a[group]
    if rule=="absolute":
        return a[group]&(a.c2_score>5/9)
    return a[group]&(a[rule+"_bucket"]>=(2 if group=="original" else 5))


if __name__=="__main__":
    main()
