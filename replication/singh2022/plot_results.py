from pathlib import Path
import csv, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
CSV = os.path.join(ROOT, "summary.csv")
OUT = os.path.join(ROOT, "fig_sim1.png")

rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
if not rows:
    raise SystemExit("summary.csv 为空，先运行 analyze_logs.py")

def col(k):
    return [float(r[k]) for r in rows]

def ms(v):
    if len(v) < 2:
        return v[0], 0.0
    return st.mean(v), st.stdev(v) / len(v) ** 0.5

pre_sh, post_sh = col("pre_sh"), col("post_sh")
pre_un, post_un = col("pre_un"), col("post_un")
d_sh = [b - a for a, b in zip(pre_sh, post_sh)]
d_un = [b - a for a, b in zip(pre_un, post_un)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})

ax = axes[0]
x = [0, 1, 3, 4]
data = [pre_sh, post_sh, pre_un, post_un]
means = [st.mean(d) for d in data]
sems = [ms(d)[1] for d in data]
colors = ["#9ecae1", "#3182bd", "#c7e9c0", "#31a354"]
ax.bar(x, means, yerr=sems, capsize=5, color=colors, edgecolor="k", linewidth=0.8, width=0.85)
for xi, d in zip(x, data):
    ax.scatter([xi] * len(d), d, s=16, color="k", alpha=0.45, zorder=3)
ax.set_xticks(x)
ax.set_xticklabels(["Shared\npre-sleep", "Shared\npost-sleep", "Unique\npre-sleep", "Unique\npost-sleep"])
ax.set_ylabel("Proportion correct")
ax.set_ylim(0, 1.05)
ax.set_title(f"Simulation 1: n={len(rows)} initializations")
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
labels = ["Δ shared", "Δ unique"]
means2 = [st.mean(d_sh), st.mean(d_un)]
sems2 = [ms(d_sh)[1], ms(d_un)[1]]
ax.bar([0, 1], means2, yerr=sems2, capsize=6,
       color=["#3182bd", "#31a354"], edgecolor="k", linewidth=0.8, width=0.6)
for i, d in enumerate([d_sh, d_un]):
    ax.scatter([i] * len(d), d, s=18, color="k", alpha=0.5, zorder=3)
ax.axhline(0, color="k", linewidth=0.8)
ax.set_xticks([0, 1])
ax.set_xticklabels(labels)
ax.set_ylabel("Change in proportion correct")
ax.set_title("Change across sleep (mean ± SEM)")
ax.grid(axis="y", alpha=0.3)

for a in axes:
    a.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(OUT, dpi=160)
print("saved:", OUT)
print(f"n={len(rows)}  Δshared={means2[0]:+.4f}±{sems2[0]:.4f}  Δunique={means2[1]:+.4f}±{sems2[1]:.4f}")
