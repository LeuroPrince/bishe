from pathlib import Path
import re, sys, glob, os, statistics as st

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "logs"
OUT_CSV = os.path.join(ROOT, "summary.csv")

train_re = re.compile(r"^TRAIN,run=(\d+),epoch=(\d+),sh=([\d.]+),un=([\d.]+)")
test_re = re.compile(r"^TEST,run=(\d+),epoch=(\d+),final=(true|false),sh=([\d.]+),un=([\d.]+)")
end_re = re.compile(r"^RUNEND,run=(\d+),seed=(\d+)")

def read_text(path):
    raw = open(path, "rb").read()
    if raw.startswith(b"\xff\xfe"):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    return raw.decode("utf-8", errors="replace")


files = sorted(glob.glob(os.path.join(LOG_DIR, "sim1*.log")))
pilot = os.path.join(LOG_DIR, "pilot_v2.log")
if os.path.exists(pilot):
    files.append(pilot)
if not files:
    print("no logs found in", LOG_DIR); sys.exit(1)

runs = {}   # key: (file, run) -> dict
for f in files:
    for line in read_text(f).splitlines():
        line = line.strip()
        m = train_re.match(line)
        if m:
            run = int(m.group(1))
            d = runs.setdefault((f, run), {"train": [], "test": [], "seed": None})
            d["train"].append((int(m.group(2)), float(m.group(3)), float(m.group(4))))
            continue
        m = test_re.match(line)
        if m:
            run = int(m.group(1))
            d = runs.setdefault((f, run), {"train": [], "test": [], "seed": None})
            d["test"].append((int(m.group(2)), m.group(3) == "true", float(m.group(4)), float(m.group(5))))
            continue
        m = end_re.match(line)
        if m:
            run = int(m.group(1))
            d = runs.setdefault((f, run), {"train": [], "test": [], "seed": None})
            d["seed"] = int(m.group(2))

rows = []
for (f, run), d in sorted(runs.items(), key=lambda kv: (kv[0][0], kv[0][1])):
    if not d["test"]:
        continue
    pre = [t for t in d["test"] if not t[1]]
    post = [t for t in d["test"] if t[1]]
    if not pre or not post:
        continue
    pre = pre[-1]; post = post[-1]
    rows.append({
        "file": os.path.basename(f), "run": run, "seed": d["seed"],
        "epochs": len(d["train"]),
        "pre_sh": pre[2], "pre_un": pre[3],
        "post_sh": post[2], "post_un": post[3],
        "d_sh": post[2] - pre[2], "d_un": post[3] - pre[3],
    })

if not rows:
    print("no complete run (needs both pre-sleep and post-sleep TEST lines)")
    print("available keys:", len(runs))
    sys.exit(2)

with open(OUT_CSV, "w", encoding="utf-8") as fh:
    cols = ["file", "run", "seed", "epochs", "pre_sh", "pre_un", "post_sh", "post_un", "d_sh", "d_un"]
    fh.write(",".join(cols) + "\n")
    for r in rows:
        fh.write(",".join(str(r[c]) for c in cols) + "\n")

def ms(vals):
    if len(vals) < 2:
        return (vals[0] if vals else float("nan")), float("nan")
    return st.mean(vals), st.stdev(vals) / (len(vals) ** 0.5)

n = len(rows)
print(f"完整 run 数: {n}")
for k, label in [("pre_sh", "睡眠前 shared"), ("post_sh", "睡眠后 shared"),
                 ("d_sh", "Δshared"), ("pre_un", "睡眠前 unique"),
                 ("post_un", "睡眠后 unique"), ("d_un", "Δunique")]:
    m, se = ms([r[k] for r in rows])
    print(f"{label:<14} mean={m:.4f}  SEM={se:.4f}")
print("汇总已写入:", OUT_CSV)
