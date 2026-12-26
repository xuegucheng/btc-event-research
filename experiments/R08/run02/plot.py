from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                     "font.size":11,"text.color":"#203446","xtick.color":"#46596e","ytick.color":"#263c50"})
d = pd.read_csv(HERE/"contrasts.csv")
d = d[(d["mode"]=="signals") & (d.period=="test")].reset_index(drop=True)
labels = ["净卖出","卖压衰竭","价格企稳","价格企稳","卖压衰竭","震荡环境","急跌门槛",
          "震荡环境","价格回归","成交确认","成交确认","价格回归","震荡环境","极端偏离"]
fig,ax = plt.subplots(figsize=(11,8))
fig.subplots_adjust(left=.32,right=.90,top=.83,bottom=.145)
fig.text(.04,.935,"14 组对比中，没有一项能确认胜率提高",weight="bold",fontsize=18)
fig.text(.04,.88,"2026 年 1 至 11 月    /    圆点为加入条件后的候选胜率变化，横线为多重比较校正后的区间",color="#52677a")
ax.set_xlim(-10,7)
ax.set_ylim(13.6,-.65)
ax.axvline(0,color="#667585",lw=1.3)
ax.set_axisbelow(True)
ax.grid(axis="x",color="#e2e8ef")
ax.axhline(6.5,color="#aebecb",lw=.9)
ax.set_xticks([-9,-6,-3,0,3,6])
ax.set_xlabel("胜率变化（百分点）")
ax.set_yticks(range(len(d)),[f"{r.right} → {r.left}    加入{labels[i]}" for i,r in d.iterrows()])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=8)
for i,r in d.iterrows():
    color = "#077871" if r.delta>0 else "#ae4627"
    ax.plot([100*r.lo,100*r.hi],[i,i],color=color,lw=2,alpha=.62)
    ax.scatter(100*r.delta,i,color=color,s=37,zorder=3)
    ax.text(7.4,i,f"{100*r.delta:+.2f}",va="center",color=color)
fig.text(.04,.032,"每组固定同一入场时点。区间跨过 0 表示数据也允许没有变化。候选信号可重叠，账户另按风控重放。",fontsize=10,color="#52677a")
fig.savefig(HERE/"effects.png",dpi=120)
