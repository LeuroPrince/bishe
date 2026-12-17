from pathlib import Path
import glob, os, re, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
OUT = os.path.join(ROOT, "fig_sim2.png")

test_re = re.compile(r"^TEST,run=(\d+),epoch=(\d+),stage=(\w+),blk=(\d+),ab=([\d.]+),ac=([\d.]+)")


def read_text(path):
    raw = open(path, "rb").read()
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def load(path):
    """return {(file,run): {blk:(stage,ab,ac)}}"""
    out = {}
    for line in read_text(path).splitlines():
        m = test_re.match(line.strip())
        if not m:
            continue
        blk = int(m.group(4))
        if blk == 0:
            continue
        out.setdefault(int(m.group(1)), {})[blk] = (m.group(3), float(m.group(5)), float(m.group(6)))
    return out


fixed_files = sorted(glob.glob(os.path.join(LOG_DIR, "sim2b*.log")) + glob.glob(os.path.join(LOG_DIR, "sim2_k*.log")))
runs = []
for f in fixed_files:
    for run, d in load(f).items():
        if set(d) == set(range(1, 11)):
            runs.append((f, run, d))

broken = []
bp = os.path.join(LOG_DIR, "sim2_pilot.log")
if os.path.exists(bp):
    for run, d in load(bp).items():
        if set(d) == set(range(1, 11)):
            broken.append(d)

print(f"修复版完整 run 数: {len(runs)}   未修复版: {len(broken)}")

blocks = sorted({b for _, _, d in runs for b in d})


def agg(idx):
    m, se = [], []
    for b in blocks:
        vals = [d[b][idx] for _, _, d in runs if b in d]
        m.append(st.mean(vals))
        se.append(st.stdev(vals) / len(vals) ** 0.5 if len(vals) > 1 else 0)
    return m, se


ab_m, ab_se = agg(1)
ac_m, ac_se = agg(2)

fig, ax = plt.subplots(figsize=(8.6, 4.8))
ax.errorbar(blocks, ab_m, yerr=ab_se, marker="o", color="#3182bd", label="Env 1 (fixed code)", capsize=3, linewidth=1.8, markersize=6)
ax.errorbar(blocks, ac_m, yerr=ac_se, marker="s", color="#e6550d", label="Env 2 (fixed code)", capsize=3, linewidth=1.8, markersize=6)

if broken:
    d0 = broken[0]
    ax.plot(sorted(d0), [d0[b][1] for b in sorted(d0)], linestyle="--", color="#9ecae1", linewidth=1.6, label="Env 1 (original code, n=1)")
    ax.plot(sorted(d0), [d0[b][2] for b in sorted(d0)], linestyle="--", color="#fdae6b", linewidth=1.6, label="Env 2 (original code, n=1)")

ax.set_xlabel("Sleep block (odd = NREM/SWS, even = REM)")
ax.set_ylabel("Proportion correct (cortex only)")
ax.set_ylim(-0.02, 1.05)
ax.set_xticks(blocks)
ax.set_title(f"Simulation 2: alternating NREM/REM (fixed, n={len(runs)}; mean ± SEM)")
ax.legend(loc="center right", frameon=False, fontsize=8.5)
ax.grid(alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT, dpi=160)

print(f"block 1 : Env1={ab_m[0]:.3f}±{ab_se[0]:.3f}  Env2={ac_m[0]:.3f}±{ac_se[0]:.3f}")
print(f"block 10: Env1={ab_m[-1]:.3f}±{ab_se[-1]:.3f}  Env2={ac_m[-1]:.3f}±{ac_se[-1]:.3f}")

# 配对检验：每个 run 的 Env2 从 block1 到 block10 的变化
d_ac = [d[blocks[-1]][2] - d[blocks[0]][2] for _, _, d in runs if blocks[-1] in d and blocks[0] in d]
d_ab = [d[blocks[-1]][1] - d[blocks[0]][1] for _, _, d in runs if blocks[-1] in d and blocks[0] in d]
from scipy import stats
for nm, dd in [("Env2", d_ac), ("Env1", d_ab)]:
    t, p = stats.ttest_1samp(dd, 0)
    print(f"{nm}: 末块-首块 = {st.mean(dd):+.3f}±{st.stdev(dd)/len(dd)**0.5:.3f}  t={t:.2f} p={p:.4g}")

print("saved:", OUT)
