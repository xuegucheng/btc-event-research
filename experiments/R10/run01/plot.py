from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                     "font.size":10,"text.color":"#203446","xtick.color":"#46596e","ytick.color":"#46596e"})
x=pd.read_csv(HERE/"monthly.csv")
g=x[(x.period=="test")&(x.rule=="D")&(x.delay==3)]
ledger=pd.read_csv(HERE/"ledger.csv.gz",parse_dates=["t"])
b=ledger[(ledger.period=="test")&(ledger.rule=="D")&(ledger.action=="trade")]
fig,(ax,bar)=plt.subplots(2,1,figsize=(10,6),gridspec_kw={"height_ratios":[1.5,1]})
fig.subplots_adjust(left=.09,right=.93,top=.80,bottom=.14,hspace=.4)
fig.text(.04,.91,"提前预测压力衰竭，工作日模拟盈利集中在 4 个月",fontsize=17,weight="bold")
fig.text(.04,.85,"2026 年 1 至 11 月   /   独立账户各 10,000 起步   /   每笔赢 8、输 10   /   持有 10 分钟",color="#52677a")
for a in (ax,bar):
    a.spines[:].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis="y",color="#e4e9ed")
    a.tick_params(length=0,pad=5)
    a.axhline(0,color="#99a8b5",linewidth=1)
for d,color,name in [(3,"#007665","原定入场"),(5,"#7951a4","晚两分钟入场")]:
    v=b[b.delay==d]
    net=v.equity-10000
    ax.step(v.t+pd.offsets.Minute(d+10),net,color=color,where="post",label=name,lw=1.65)
    ax.text(pd.Timestamp("2026-12-02"),net.iloc[-1],f"{net.iloc[-1]:+}",color=color,va="center",weight="bold")
ax.set_xlim(pd.Timestamp("2026-01-01"),pd.Timestamp("2026-12-01"))
ax.set_xticks(pd.date_range("2026-01-01","2026-11-01",freq="MS"),[str(i)+"月" for i in range(1,12)])
ax.legend(ncol=2,frameon=False,loc="upper left")
ax.set_ylim(-135,225)
ax.set_ylabel("累计盈亏")
bar.bar(g.month,g.pnl,color=["#007665" if v>0 else "#bb532f" for v in g.pnl],width=.62)
bar.set_xticks(g.month,[str(i)+"月" for i in g.month])
bar.set_ylim(-85,105)
bar.set_ylabel("原定入场月盈亏")
for m,y in zip(g.month,g.pnl):
    bar.text(m,y+(8 if y>0 else -8),f"{y:+}",ha="center",va="center")
fig.text(.04,.035,"每条曲线独立执行日内连亏 3 笔停手、最多 8 笔和持仓不重叠。入场延迟会改变后续交易资格。",color="#52677a")
fig.savefig(HERE/"profit.png",dpi=115)
