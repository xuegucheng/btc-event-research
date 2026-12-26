from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                     "font.size":11,"text.color":"#203446","xtick.color":"#46596e","ytick.color":"#263c50"})
a = pd.read_csv(HERE/"review.csv")
g = a[(a.direction=="up")&(a.kind=="repeat")]
fig,axes = plt.subplots(3,1,figsize=(10,9))
fig.subplots_adjust(top=.84,bottom=.09,left=.15,right=.97,hspace=.55)
fig.text(.05,.947,"连续向下偏离后买涨，优势能否跨年延续？",fontsize=18,weight="bold")
fig.text(.05,.90,"格内为模拟胜率（%）   /   绿色高于保本线 55.56%，橙色低于保本线   /   黑框为预选版本",color="#50637a")
cmap=LinearSegmentedColormap.from_list("gain",["#efaf89","#f6f6f2","#66c6b7"])
for ax,(field,label) in zip(axes,[("train_rate","2024 年"),("validation_rate","2025 年"),("rate","2026 年 1 至 11 月")]):
    table = g.pivot(index="window",columns="k",values=field)*100
    ax.imshow(table,cmap=cmap,norm=TwoSlopeNorm(vmin=47,vcenter=500/9,vmax=64),aspect="auto")
    ax.set_xticks(range(6),[f"{k:g} σ" for k in table.columns])
    ax.set_yticks(range(5),[f"{n} 分钟" for n in table.index])
    ax.tick_params(length=0,pad=6)
    ax.spines[:].set_visible(False)
    ax.set_title(label,loc="left",weight="bold",pad=8)
    for i in range(5):
        for j in range(6):
            ax.text(j,i,f"{table.iloc[i,j]:.2f}",ha="center",va="center")
    ax.add_patch(Rectangle((3.51,2.52),.98,.96,fill=False,lw=2,ec="#1d3043"))
fig.text(.05,.02,"行表示均值周期，列表示偏离门槛。各版本独立执行相同风控，样本量不同。",fontsize=10,color="#50637a")
fig.savefig(HERE/"repeat.png",dpi=115)
