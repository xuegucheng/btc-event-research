"""Frozen R19 universe with closed-minute pressure and price diagnostics."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
EX = HERE.parents[1]
sys.path.insert(0,str(EX/"R19/run01"))
from predict19 import markets,DATES,MAIN,bt,np,pd

RULES = ["drop","joint","sync","fade","quiet","perp_up","firm","spot_ok","repair_up","all_ok"]


def read():
    return pd.read_csv(HERE/"events.csv.gz",parse_dates=["t"],index_col="t",float_precision="round_trip")


def main():
    m = markets()
    f = pd.read_csv(EX/"R19/run01/events.csv.gz",parse_dates=["t"],index_col="t",float_precision="round_trip")
    f = f[f.valid].copy()
    t = m.index.get_indexer(f.index)
    assert t.min()>=66
    prices = m.perp.to_numpy()[t[:,None]+np.arange(-6,0)]
    v = -m.perp_v.to_numpy()[t[:,None]+np.arange(-5,2)]
    assert np.isfinite(prices).all() and np.isfinite(v).all()
    drop = np.maximum(0,1-prices[:,1:]/prices[:,:-1])
    positive = np.maximum(0,v[:,:5])
    np.testing.assert_allclose(f.concentration,positive.max(1)/positive.sum(1))
    for j in range(7):
        f[f"sell{j}"] = v[:,j]
        if j<5:
            f[f"drop{j}"] = drop[:,j]
    f["drop_share"] = drop.max(1)/np.where(drop.sum(1)>0,drop.sum(1),np.nan)
    warm = f.index<"2024-07-01"
    cut = f.loc[warm,"drop_share"].median()
    f["price_conc"] = f.drop_share>=cut
    f["sell_peak"] = v[:,:5].argmax(1)
    f["price_peak"] = drop.argmax(1)
    f["drop"] = f.avoid&f.price_conc
    f["joint"] = f.burst&f.price_conc
    f["sync"] = f.joint&(f.sell_peak==f.price_peak)
    after = np.arange(7)>f.sell_peak.to_numpy()[:,None]
    peak = positive.max(1)
    f["second"] = np.where(after,v,0).max(1)>=peak/2
    f["quiet"] = f.burst&~f.second
    f["fade"] = f.burst&(5*v[:,5:].sum(1).round(8)<=v[:,:5].sum(1).round(8))
    f["perp_up"] = f.narrow&(f.perp2>0)
    f["firm"] = f.perp_up&(f.spot2>=0)
    f["spot_ok"] = f.burst&(f.spot2>=0)
    f["repair_up"] = f.spot_ok&(f.perp2>0)&(f.repair>0)
    f["all_ok"] = f.sync&f.quiet&f.repair_up
    f["path"] = np.select([f.firm,f.perp_up,f.narrow],["firm","spot_fell","no_rise"],default="other")
    f["cell"] = np.char.add(np.where(f.concentrated,"high_","low_"),np.where(f.price_conc,"high","low"))
    h = pd.read_csv(EX/"R12/run01/pool.csv.gz",parse_dates=["t"],index_col="t")
    f["z"] = h.z
    edges = f.loc[warm,"z"].quantile([1/3,2/3]).to_numpy()
    f["depth"] = np.searchsorted(edges,f.z)+1
    f["vol"] = pd.read_csv(EX/"R17/run01/scores.csv.gz",parse_dates=["t"],index_col="t").vol
    # Post-entry diagnostic only, never used to select signals.
    f["ended"] = h.ended
    f["base"] = True
    assert f.loc[~warm,["z","vol","ended"]].notna().all().all()
    pd.DataFrame([dict(drop_cut=cut,z1=edges[0],z2=edges[1],warm=warm.sum())]).to_csv(HERE/"cuts.csv",index=False)
    print(cut,edges,len(f),f.drop_share.isna().sum())
    f.to_csv(HERE/"events.csv.gz",index_label="t",compression={"method":"gzip","mtime":0})


if __name__=="__main__":
    main()
