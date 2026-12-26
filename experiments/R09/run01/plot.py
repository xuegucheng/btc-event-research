from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"font.size":10,
                     "text.color":"#203446","xtick.color":"#445969","ytick.color":"#445969"})
t=pd.read_csv(HERE/"timing.csv")
s=pd.read_csv(HERE/"summary.csv")
fig,(a,b)=plt.subplots(1,2,figsize=(12,5.25),gridspec_kw={"width_ratios":[1,1.03]})
fig.subplots_adjust(left=.06,right=.965,wspace=.41,top=.745,bottom=.2)
fig.text(.036,.90,"周末的反弹优势没有在工作日重现",weight="bold",fontsize=18)
fig.text(.036,.82,"2026 年 1 至 11 月   |   BTC 指数分钟开盘模拟   |   橙色虚线为赢 8 输 10 的保本线 55.56%",color="#536b78")
for ax in (a,b):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
a.grid(axis="y",color="#e3eaed")
a.set_title("北京时间 08–16 时，入场后方向命中率",loc="left",weight="bold")
a.axhline(500/9,ls="--",lw=1.4,color="#ba571d")
for wk,name,c in [(True,"周末 987 次","#007e76"),(False,"工作日 2,571 次","#4354ad")]:
    q=t[(t.delay==3)&(t.weekend==wk)]
    a.plot(q.horizon,q.rate*100,color=c,lw=2,label=name,marker="o",ms=4)
    y=100*q[q.horizon==10].rate.iloc[0]
    a.text(10,y+(1 if wk else -1.5),f"{y:.2f}%",color=c,ha="center",weight="bold")
a.set_ylim(48,64)
a.set_yticks([50,55,60],["50%","55%","60%"])
a.set_xticks([1,3,5,7,10,12,15])
a.set_xlabel("入场后分钟数")
a.legend(frameon=False,loc="upper left",ncol=2,fontsize=9)
b.set_title("工作日独立账户，10 分钟结算胜率",loc="left",weight="bold")
q=s[s.period=="test"].set_index("rule")
keys=["ratio","width","similar","volume","fade","asia","both","risk","trend60"]
labels=["波动收缩","窄布林带","像周末","低成交量","MACD 衰减","亚洲时段","相似且亚洲","低波动","弱趋势"]
y=np.arange(len(keys))
v=q.loc[keys].rate*100
b.axvline(500/9,ls="--",lw=1.4,color="#ba571d")
b.hlines(y,46,v,color="#d4dfeb",linewidth=6)
b.scatter(v,y,c=["#007e76" if k=="similar" else "#4354ad" for k in keys],s=36)
for i,val in enumerate(v):
    b.text(val+.26,i,f"{val:.2f}%",va="center",fontsize=9)
b.set_yticks(y,labels)
b.set_xlim(46,56.4)
b.set_xticks([46,48,50,52,54,56],[f"{k}%" for k in [46,48,50,52,54,56]])
b.invert_yaxis()
fig.text(.036,.045,"左图按信号间隔至少 15 分钟去重，未限制每日笔数。右图逐版执行每天最多 8 笔、日内连续亏损 3 笔停手。",color="#536b78")
fig.savefig(HERE/"weekend.png",dpi=115)
