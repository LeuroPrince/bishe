"""Make Chinese report figures from the archived analysis tables."""
import os
from pathlib import Path
import sys
import shutil
import time

os.environ.update(MPLBACKEND="Agg", MPLCONFIGDIR=str(Path(__file__).parent/"mpl-cache"))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

diag = Path(sys.argv[1]).resolve()
ana, root = diag.parent, diag.parent.parent
out = diag/time.strftime("figures_%Y%m%d_%H%M%S")
out.mkdir()
shutil.copy2(__file__, out)
print(out)
plt.rcParams.update({"font.family": "Microsoft YaHei", "font.size": 10, "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b4c2cb",
                     "axes.labelcolor": "#344b60", "text.color": "#19344a", "axes.titlecolor": "#19344a",
                     "xtick.color": "#344b60", "ytick.color": "#344b60", "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlepad": 12, "legend.frameon": False})
blue, red, grey = "#126a87", "#ba4829", "#718391"


def load(path):
    return np.genfromtxt(path, names=True, delimiter=",", dtype=None, encoding="utf8")


def panel(ax, title, x, y):
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.grid(axis="y", color="#dde5e9", lw=.7)
    ax.set_axisbelow(True)


def series(ax, x, values, color, label, style="-"):
    ax.fill_between(x, values.min(0), values.max(0), color=color, alpha=.12, lw=0)
    ax.plot(x, values.mean(0), style, color=color, lw=2, label=label)


def save(fig, title, note, name):
    fig.text(.06, .945, title, weight="bold", fontsize=17)
    fig.text(.06, .035, note, color="#40596b", fontsize=10)
    fig.savefig(out/name, dpi=155, facecolor="white")
    plt.close(fig)


summary, delays, curves = [load(ana/(k+".csv")) for k in ("summary","delay","probes")]
cal = load(diag/"calibration.csv")
for fixed, label, tag in [(True,"固定刺激 101，改变初始化","fixed"),(False,"原型复现，刺激与初始化共同变化","pilot")]:
    runs = summary["run"][np.char.startswith(summary["run"], "d101_") == fixed]
    hist = np.stack([np.loadtxt(root/run/"training.csv", skiprows=1, delimiter=",") for run in runs])
    ds = delays[np.isin(delays["run"], runs)].reshape(3,-1)
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.9))
    fig.subplots_adjust(left=.09, right=.965, top=.842, bottom=.135, hspace=.58, wspace=.26)
    a, b, c, e = axs.ravel()
    panel(a,"训练与验证误差仍在下降","训练轮次","末窗逐步均方误差")
    for i, color, name in [(1,blue,"训练"),(2,red,"验证")]:
        series(a, hist[0,:,0], hist[:,:,i], color, name)
    a.legend()
    a.set_xticks([1,5,10,15,20,25])
    panel(b,"同类二选一在训练指定时刻高于机会水平","撤除后时间（ms）","正确率（%）")
    series(b, ds["delay_ms"][0], ds["accuracy"]*100, blue, "同类二选一")
    b.axhline(50, ls="--", color=grey, lw=1)
    b.set(xticks=ds["delay_ms"][0], ylim=(45,85))
    b.text(205,47,"机会水平 50%", color=grey, fontsize=9)
    for ax, stage, title in [(c,"trained","训练后"),(e,"initial","初始化时")]:
        panel(ax,title+"的线性读出能力","刺激开始后时间（ms）","留出项目 R²")
        subset = curves[np.isin(curves["run"], runs) & (curves["stage"]==stage)].reshape(3,-1)
        for field, color, name in [("category",blue,"类别原型"),("residual",red,"条件残差")]:
            series(ax, subset["onset_ms"][0], subset[field], color, name)
        ax.axvline(800, ls="--", lw=1, color=grey)
        ax.text(830,.04,"撤除", fontsize=9, color=grey)
        ax.set(xticks=[0,400,800,1200,1600], ylim=(0,1.05))
        ax.legend(loc="lower left", fontsize=9)
    save(fig, "单模块记忆检查   /   "+label,
         "实线为三次运行均值，色带为最小至最大值。下排每 80 ms 单独拟合探针。网络只在撤除后最后 100 ms 接受重构训练。",tag+"_overview.png")

    fig, axs = plt.subplots(1, 3, figsize=(12,4.7))
    fig.subplots_adjust(left=.073, right=.975, top=.76, bottom=.21, wspace=.34)
    labels = ["编码早","编码晚","延迟早","延迟晚"]
    for ax,key,title in zip(axs, ["geometry","category","residual"],
                           ["活动距离排序相关","类别原型的跨窗 R²","条件残差的跨窗 R²"]):
        values = np.mean([np.load(ana/r/"matrices.npz")[key] for r in runs],0)
        is_geom = key=="geometry"
        if is_geom:
            im=ax.imshow(values,cmap="Blues",vmin=.85,vmax=1)
        else:
            bound = np.abs(values).max()
            im=ax.imshow(values,cmap="RdBu",norm=SymLogNorm(.5,vmin=-bound,vmax=bound))
        ax.set_title(title)
        ax.set(xticks=range(4),xticklabels=labels,yticks=range(4),yticklabels=labels)
        ax.tick_params(length=0,pad=5,labelsize=9)
        for (i,j),v in np.ndenumerate(values):
            rgb = im.cmap(im.norm(v))[:3]
            color = "white" if np.mean(rgb)<.52 else "#153149"
            ax.text(j,i,f"{v:.3f}" if abs(v)<10 else f"{v:.1f}",ha="center",va="center",color=color,fontsize=9)
    save(fig,"跨窗口比较   /   "+label,
         "行是来源窗，列是目标窗。左图为 Spearman 相关（0.85 至 1）。右两图按各图范围对称对数着色，红色代表差于均值预测。",tag+"_matrices.png")

    sel = cal[np.isin(cal["run"],runs) & (cal["stage"]=="trained") & (cal["source"]=="E1") & (cal["target"]=="E2")]
    fig, ax = plt.subplots(figsize=(9,5.2))
    fig.subplots_adjust(left=.12,right=.95,top=.79,bottom=.21)
    panel(ax,"早编码训练，晚编码测试   /   "+label,"","条件残差 R²")
    cols = np.stack([sel[k] for k in ("raw","recentered","rescaled","refit")])
    ax.bar(range(4),cols.mean(1),width=.6,color=[red,grey,blue,"#22405a"])
    ax.axhline(0,color="#5a6570",lw=.7)
    for i,m in enumerate(cols.mean(1)):
        ax.text(i,m+(.035 if m>0 else -.07),f"{m:.3f}",ha="center",weight="bold")
    ax.set(xticks=range(4),xticklabels=["原规则直接迁移","校正各类均值","再校正整体幅度","晚编码重新拟合"],ylim=(-.4,.8))
    save(fig,"探索性检查   /   校正均值和幅度后，早期规则仍能读出部分细节",
         "前 3 列固定早期回归权重。所有校正量均来自训练项目，类别标签仅用于分析。柱高为三次运行均值。",tag+"_calibration.png")
