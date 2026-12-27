"""Ex-post ranking diagnostics only. No order generation or tradable thresholds."""
from events25 import HERE,read,SCORES,np,pd


def main():
    f = read()
    ids = pd.read_csv(HERE/"locked.csv",index_col="t",parse_dates=True).index
    rows = []
    for year,g in f.loc[ids].groupby(ids.year):
        for score in SCORES:
            w = g.loc[g.stress==1,score].values
            d = g.loc[g.down2,score].values
            diff = w[:,None]-d
            auc = (diff>0).mean()+.5*(diff==0).mean()
            # Expected rejects of a random ranking stopped just before the seventh winner.
            cut = np.sort(w)[6]
            assert (w<cut).sum()==6
            rows.append(dict(year=year,score=score,pair_accuracy=auc,winners=len(w),falls=len(d),
                            missed=6,blocked=(d<cut).sum(),random=7*len(d)/(len(w)+1)))
    pd.DataFrame(rows).to_csv(HERE/"ranking.csv",index=False)


if __name__=="__main__":
    main()
