"""Additional diagnostics, not used to select rules. Rebuild test signals from raw ZIPs."""
from pathlib import Path
import sys
import math
import statistics
import numpy as np
import pandas as pd
from compare import HERE, BASE, PAIRS
import audit


def reconstruct():
    p,f = audit.load()
    expected = {}
    for t in range(65,len(p)-15,5):
        r = p[t-5]/p[t-65]-1
        vol = math.sqrt(math.fsum((p[k]/p[k-1]-1)**2 for k in range(t-64,t-4)))
        quiet = vol>0 and abs(r)<=vol/2
        d = p[t]/p[t-5]-1<=-.0023471560562991376
        sell = -sum(f[t-5:t])
        recent = -sum(f[t:t+2])
        s = sell>0
        fade = s and recent*5<sell
        bounce = p[t+2]>p[t] and p[t+2]>=p[t+1]
        window = p[t-64:t-4]
        mean = statistics.fmean(window)
        sd = math.sqrt(math.fsum((v-mean)**2 for v in window)/59)
        side = int(mean>p[t])-int(mean<p[t])
        extreme = abs(p[t]-mean)>=2*sd
        inward = min(mean,p[t])<p[t+2]<max(mean,p[t])
        flow = recent*side<0
        outcome = int(p[t+13]>p[t+3])-int(p[t+13]<p[t+3])
        groups = {"A": (d,d and s,d and fade,d and bounce,d and fade and bounce,
                        d and fade and bounce and quiet,d and s and bounce,fade and bounce),
                  "C": (extreme,extreme and quiet,extreme and inward,extreme and flow,
                        extreme and inward and flow and quiet,extreme and quiet and inward,
                        extreme and quiet and flow,extreme and inward and flow,quiet and inward and flow)}
        for family,flags in groups.items():
            direction = 1 if family=="A" else side*int(sd>0)
            for i,yes in enumerate(flags,1):
                if yes and direction:
                    expected[family+str(i),t] = (direction,outcome*direction)
    return expected


def check():
    log = pd.read_csv(HERE/"ledger.csv.gz",parse_dates=["t"])
    log = log[log.period=="test"]
    actual = {(r.strategy,(r.t.value//10**9-audit.START)//60):(r.side,r.result)
              for r in log.itertuples()}
    assert len(log)==len(actual) and actual==reconstruct()
    print(len(log),"test signals verified")
    days = (log.t.dt.dayofyear-1).to_numpy()
    weeks = days//7
    n = weeks.max()+1
    weights = np.random.default_rng(8202).multinomial(n,np.full(n,1/n),20000)
    # Keep the final short calendar block intact.
    rates, slots = {}, {}
    for name in log.strategy.unique():
        m = log.strategy.eq(name).to_numpy()
        y = log.loc[m,"result"].to_numpy()
        w = weights@np.bincount(weeks[m],weights=y>0,minlength=n)
        count = weights@np.bincount(weeks[m],weights=y!=0,minlength=n)
        rates[name] = w/count
        slot = log.loc[m,"t"].dt.minute.to_numpy()%15
        slots[name] = np.array([(y[(slot==v)&(y!=0)]>0).mean() for v in (0,5,10)])
    rows = []
    for l,r,_ in PAIRS:
        alpha = .025/len(PAIRS)
        lo,hi = np.quantile(rates[l]-rates[r],[alpha,1-alpha])
        x,y,z = slots[l]-slots[r]
        rows.append(dict(left=l,right=r,week_lo=lo,week_hi=hi,slot0=x,slot5=y,slot10=z))
    pd.DataFrame(rows).to_csv(HERE/"checks.csv",index=False)


if __name__=="__main__":
    check()
