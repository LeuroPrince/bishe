"""Independent NumPy replay and exploratory ranks for the M1 extension."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
cfg = json.loads((root/"config.json").read_text())
ana = root/"analysis"
reference = root.parent/cfg["reference"]
orders = np.load(root/"orders.npy")
with (ana/"summary.csv").open() as f:
    summary = {r["run"]:r for r in csv.DictReader(f)}
assert len(summary)==6
ranks = []
shared = None
for seed in cfg["seeds"]:
    folder = root/f"s{seed}"
    log = np.loadtxt(folder/"training.csv", delimiter=",", skiprows=1)
    old = reference/f"d101_s{seed}"
    np.testing.assert_array_equal(log[:25],np.loadtxt(old/"training.csv", delimiter=",", skiprows=1))
    anchor = log[:25,2].min()
    reset = 25
    for n in range(26,len(log)+1):
        if anchor-log[:n,2].min()>cfg["delta"]:
            anchor, reset = log[:n,2].min(), n
        if n-reset>=cfg["patience"]:
            break
    assert n==len(log) and (n==cfg["epochs"] or n-reset==cfg["patience"])
    optimizer_state = folder/"last_adam.npz"
    if optimizer_state.exists():
        with np.load(optimizer_state) as state:
            assert state["next_step"] == 8*n
    for label, budget in [("short",25),("long",n)]:
        run = f"s{seed}_{label}"
        row = summary[run]
        p = folder/label
        d, w, a = [np.load(p/(k+".npz")) for k in ("data","weights","activity")]
        x, c, f = d["test_x"],d["test_category"],d["foil"]
        assert int(row["best_epoch"])==1+np.argmin(log[:budget,2])
        np.testing.assert_array_equal(d["orders"],orders[:budget])
        if shared is None:
            shared = {k:d[k] for k in d.files if k!="orders"}
        for k in shared:
            np.testing.assert_array_equal(d[k],shared[k])
        assert len(np.unique(np.vstack([d["train_x"],d["val_x"],np.load(old/"data.npz")["test_x"],x]),axis=0))==1152
        assert np.all(c[f]==c) and np.all(f!=np.arange(len(f)))
        np.testing.assert_array_equal(np.bincount(c), [64]*4)
        np.testing.assert_allclose(x,d["mu"][c]+d["test_residual"])
        if label=="short":
            baseline=np.load(old/"weights.npz")
            for k in baseline.files:
                np.testing.assert_array_equal(w[k],baseline[k])
        for split in ("val","test"):
            inputs=d[split+"_x"]
            h=np.zeros((len(inputs),64),dtype=float)
            hs=[]
            for t in range(80):
                h=.8*h+.2*np.tanh(h@w["W"]+(inputs@w["U"] if t<40 else 0)+w["b"])
                hs.append(h)
            y=np.stack(hs)@w["V"]+w["o"]
            mse=np.mean((y[-5:]-inputs)**2)
            np.testing.assert_allclose(mse,float(row["best_val" if split=="val" else "step_mse"]),atol=1e-5)
        maxdiff=np.max(abs(hs-a["test_hidden"]))
        assert maxdiff<1e-5
        np.testing.assert_allclose(y,a["output"],atol=1e-5)
        pred=y[-5:].mean(0)
        np.testing.assert_allclose(np.mean((pred-x)**2),float(row["mse"]),atol=1e-5)
        rank=[]
        correct=[]
        for i in range(len(x)):
            dist=np.linalg.norm(x-pred[i],axis=1)
            same=np.flatnonzero(c==c[i])
            assert np.count_nonzero(dist[same]==dist[i])==1
            rank.append(1+np.count_nonzero(dist[same]<dist[i]))
            correct.append(dist[i]<dist[f[i]])
            ranks.append([run,d["test_id"][i],c[i],rank[-1]])
        np.testing.assert_allclose(np.mean(correct),float(row["accuracy"]))
        np.testing.assert_allclose((64-np.mean(rank))/63,float(row["all_foils"]))
        print(run, "verified; max hidden error", maxdiff, "top1", rank.count(1), "median rank", np.median(rank))
path = ana/"exploratory_ranks.csv"
if path.exists():
    with path.open() as f:
        assert list(csv.reader(f))[1:]==[list(map(str,r)) for r in ranks]
else:
    f = path.open("x",newline="")
    with f:
        writer=csv.writer(f)
        writer.writerow(["run","test_id","category","rank_of_64"])
        writer.writerows(ranks)
