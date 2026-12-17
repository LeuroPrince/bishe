"""Report figures, from the paired M1 run only."""
from pathlib import Path
import os
import sys
import numpy as np
os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(Path(__file__).parent/"mpl-cache"))
import matplotlib.pyplot as plt

root = Path(sys.argv[1])
out = root/"analysis"
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"axes.unicode_minus":False,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9aafbe",
                     "axes.titlelocation":"left","axes.titlepad":12,"axes.titleweight":"bold",
                     "text.color":"#142f46","axes.labelcolor":"#34495e","legend.frameon":False})
blue, red, gray = "#006c86","#bd4d27","#788b99"
seeds=(7,8,9)
colors=(blue,red,"#7754a5")


def read(name):
    return np.genfromtxt(out/(name+".csv"),delimiter=",",names=True,dtype=None,encoding="utf8")


def canvas(title, note):
    fig, ax=plt.subplots(2,3,figsize=(13,7.5))
    fig.subplots_adjust(left=.065,right=.975,bottom=.15,top=.85,wspace=.32,hspace=.5)
    fig.text(.062,.94,title,fontsize=18,weight="bold")
    fig.text(.062,.036,note,color="#40596b")
    for a in ax.flat:
        a.set_axisbelow(True)
        a.grid(axis="y",color="#dce5ea",lw=.7)
    return fig, ax


s=read("summary").reshape(3,2)
assert list(s["run"].flat)==[f"s{i}_{b}" for i in seeds for b in ["short","long"]]
ranks=read("exploratory_ranks")
top=np.array([(ranks["rank_of_64"][ranks["run"]==r]==1).mean() for r in s["run"].flat]).reshape(3,2)
fig,ax=canvas("延长训练后，三组网络都更容易认出同类中的目标",
              "上排虚线标出第 25 轮，圆点标出验证误差最低的一轮。下排每条线连接同一初始化在两档预算下的结果。右下图为探索性分析。")
for a,i in zip(ax[0],seeds):
    epoch,tr,val=np.loadtxt(root/f"s{i}"/"training.csv",delimiter=",",skiprows=1).T
    k=val.argmin()
    a.plot(epoch,tr,color=blue,label="训练")
    a.plot(epoch,val,color=red,label="验证")
    a.axvline(25,color=gray,ls="--",lw=1)
    a.scatter(epoch[k],val[k],color=red,zorder=5)
    a.set(title=f"初始化 {i}    ·    最佳第 {k+1} 轮",xlabel="训练轮次",ylim=(.25,2),xlim=(0,305))
ax[0,0].legend()
ax[0,0].set_ylabel("末窗逐步均方误差")
for a,v,title,limits in zip(ax[1],[s["mse"],s["accuracy"]*100,top*100],
                              ["末窗平均输出误差","同类二选一正确率（%）","同类 64 选 1 正确率（%）"],
                              [(.7,1.07),(40,106),(0,102)]):
    for vals,i,c in zip(v,seeds,colors):
        a.plot([0,1],vals,"o-",color=c,lw=2,label=str(i))
        a.text(1.06,vals[1],"种子 "+str(i),color=c,va="center",fontsize=9)
    a.set(title=title,xlim=(-.27,1.35),ylim=limits,xticks=[0,1],xticklabels=["25 轮预算","延长训练"])
for a,baseline,tag in zip(ax[1],[s["prototype_baseline"][0,0],50,100/64],["类别原型","随机 50%","随机 1.56%"]):
    a.axhline(baseline,color=gray,ls="--")
    a.text(.43,baseline+.015*np.ptp(a.get_ylim()),tag,color=gray,va="bottom")
fig.savefig(out/"memory.png",dpi=150)
plt.close(fig)

win=read("windows")
cal=read("calibration")
cal=cal[(cal["source"]=="E1")&(cal["target"]=="E2")&(cal["stage"]=="trained")].reshape(3,2)
trained=win[win["stage"]=="trained"].reshape(3,2,4)
initial=win[win["stage"]=="initial"].reshape(3,2,4)
fig,ax=canvas("编码期细节读出下降仍在，类别读出的变化方向随训练预算改变",
              "上排线条为三次初始化的均值，阴影为最小值至最大值。下排展示各初始化在延长训练后从早编码迁移到晚编码的结果。")
for a,key,title in zip(ax[0],["residual","category","rsa_item"],["项目细节 R²","类别原型 R²","类内距离与残差距离的排序相关"]):
    for values,c,name in [(initial[key][:,0],gray,"初始"),(trained[key][:,0],blue,"25 轮"),(trained[key][:,1],red,"延长")]:
        a.plot(range(4),values.mean(0),"o-",color=c,lw=2,label=name,ms=4)
        a.fill_between(range(4),values.min(0),values.max(0),alpha=.1,color=c)
    a.set(title=title,xticks=range(4),xticklabels=["编码早","编码晚","延迟早","延迟晚"])
ax[0,0].legend(fontsize=9,loc="lower left")
for a,i,row in zip(ax[1],seeds,cal[:,1]):
    vals=[row[k] for k in ["raw","recentered","rescaled","refit"]]
    a.bar(range(4),vals,color=[gray,"#6aadbb",blue,red],width=.62)
    for j,v in enumerate(vals):
        a.text(j,v+(.05 if v>0 else -.06),f"{v:.3f}",ha="center",va="center",fontsize=9)
    a.axhline(0,color=gray,lw=.7)
    a.set(title=f"初始化 {i}    ·    跨窗细节 R²",xticks=range(4),xticklabels=["直接","校正均值","再调幅度","重拟合"],ylim=(-.4,.82))
fig.savefig(out/"representation.png",dpi=150)
plt.close(fig)
