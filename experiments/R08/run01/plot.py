from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                     "font.size":11,"text.color":"#233549","xtick.color":"#46596e","ytick.color":"#46596e"})
b = pd.read_csv(HERE/"ledger.csv.gz",parse_dates=["t"])
b = b[(b.period=="test") & (b.offset==3) & (b.action=="trade")]
fig, ax = plt.subplots(figsize=(11,5.2))
fig.subplots_adjust(left=.09,right=.81,top=.77,bottom=.19)
fig.text(.04,.89,"三套策略的模拟账户余额",fontsize=19,weight="bold")
fig.text(.04,.812,"2026 年 1 至 11 月    /    各自从 10,000 起步    /    每笔赢 8、输 10    /    持有 10 分钟",color="#50637a")
start,end = pd.Timestamp("2026-01-01"),pd.Timestamp("2026-12-01")
for key,label,color,dy in [("A","恐慌反转","#177969",4),("B","趋势回调","#b85522",-4),("C","震荡回归","#4a54b5",0)]:
    g = b[b.strategy==key]
    x = [start,*(g.t+pd.offsets.Minute(13)),end]
    y = [10000,*g.equity,g.equity.iloc[-1]]
    ax.step(x,y,where="post",lw=1.65,color=color)
    ax.annotate(f"{key}  {label}   {y[-1]:,}",(end,y[-1]),xytext=(7,dy),
                textcoords="offset points",va="center",color=color,weight="bold",fontsize=10)
ax.set_xlim(start,end)
ax.spines[:].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="y",color="#e3e9ee")
ax.axhline(10000,ls="--",color="#8693a2",lw=1)
ax.set_xticks(pd.date_range(start,end,freq="MS")[:-1],[f"{i}月" for i in range(1,12)])
ax.tick_params(length=0,pad=6)
ax.yaxis.set_major_formatter("{x:,.0f}")
fig.text(.04,.05,"按指数分钟开盘模拟，确认后等 1 分钟进场。各账户独立执行日内连亏 3 笔停手、每天最多 8 笔。",fontsize=10,color="#50637a")
fig.savefig(HERE/"equity.png",dpi=145)
