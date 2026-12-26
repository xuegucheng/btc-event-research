"""Reproduce the R11 sample and separate outcome columns from decision inputs."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
R11 = HERE.parents[1]/"R11/run01"
sys.path.insert(0,str(R11))
from support import inputs, candidates, classify, frozen, bt, np, pd, R10

SCALE = ["score","z","recovery"]
MED = ["score","ratio","rv","volume","sell5"]


def prepare():
    old = pd.read_csv(R11/"signals.csv.gz",index_col="t",parse_dates=True)
    frames = []
    for period in bt.PERIODS:
        x = inputs(period)
        a = classify(candidates(x))
        for k in ("active","r10","B","DB"):
            assert a[k].equals(old.loc[a.index,k])
        a = a[a.active].copy()
        a["volume"] = x.perp_q.rolling(60).sum().shift(5).reindex(a.index)
        a["ratio"] = a.impact_after/a.impact_before.where(a.impact_before>0)
        a["ended"] = frozen.outcomes(a,x).ended
        for j in range(3,17):
            a["p"+str(j)] = x.price.shift(-j).reindex(a.index)
        cols = ["C1","r10","B","DB","z","recovery","trend","spot_recent",
                "impact_before","impact_after","ended"]+MED+["p"+str(j) for j in range(3,17)]
        frames.append(a[cols].assign(period=period))
        print(period,a[a.DB][cols].isna().sum().loc[lambda s:s>0].to_dict(),flush=True)
    data = pd.concat(frames)
    tr = data[data.period=="train"]
    cuts = tr[tr.DB][MED].median()
    std = tr[tr.r10][SCALE].std()
    pd.concat([cuts.rename("median"),std.rename("sd")],axis=1).to_csv(HERE/"thresholds.csv")
    data.to_csv(HERE/"pool.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    prepare()
