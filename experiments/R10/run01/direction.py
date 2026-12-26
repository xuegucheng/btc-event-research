"""Exploratory directional replays. These were not part of the primary tests."""
from signals import HERE,bt,read,features,predict,pd


def main():
    records=[]
    for label in bt.PERIODS:
        a=features(read(label))
        predict(a)
        for side in [1,-1]:
            w=a[(~a.weekend)&(a.C1==side)]
            for name in ["active","D"]:
                sample=w[w[name]]
                for delay in (3,5):
                    log=bt.execute(sample,"C1",delay)
                    b=log[log.action=="trade"]
                    net=b.pnl.groupby(b.index.month).sum()
                    records.append(dict(period=label,side=side,rule=name,delay=delay,
                                        green=(net>0).sum(),without_best=net.sum()-net.max(),**bt.metrics(b)))
    pd.DataFrame(records).to_csv(HERE/"direction.csv",index=False)


if __name__=="__main__":
    main()
