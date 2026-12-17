"""Paired M1 budget comparison. Run with python -B trial1/extend.py."""
import hashlib
import json
from importlib.metadata import version
import shutil
import sys
import time

import m1 as m
import numpy as np
from analyze import analyze, table
from diagnose import diagnose

SOURCE = m.ROOT/"results"/"20261216_142758_full"
SEEDS = (7, 8, 9)
LIMIT, PATIENCE, DELTA = 300, 30, .001
TEST_SEED, ORDER_SEED = 20261217, 20261218


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


def fit(out, seed, d, orders):
    source = SOURCE/f"d101_s{seed}"
    target = out/f"s{seed}"
    target.mkdir()
    ref = np.loadtxt(source/"training.csv", delimiter=",", skiprows=1)
    saved = np.load(source/"weights.npz")
    initial = m.parameters(seed)
    opt = m.init(initial)
    history = []
    best = np.inf
    step = 0
    for epoch, order in enumerate(orders, 1):
        losses = []
        for batch in order.reshape(-1, m.BATCH):
            opt, loss = m.train_step(step, opt, d["train_x"][batch])
            losses.append(float(loss))
            step += 1
        current = m.get(opt)
        val = float(m.evaluate(current, d["val_x"]))
        history.append((epoch, np.mean(losses), val))
        if not np.isfinite(history[-1]).all():
            raise ValueError((seed, epoch, history[-1]))
        if val < best:
            best, chosen, weights = val, epoch, current
        if epoch == 25:
            log_diff = float(np.max(abs(np.array(history)-ref)))
            weight_diff = max(float(np.max(abs(np.asarray(weights[k])-saved[k]))) for k in weights)
            assert max(log_diff, weight_diff) <= 1e-5 and chosen == 1+ref[:,2].argmin()
            print(seed, "replay errors", log_diff, weight_diff, flush=True)
            short = (chosen, best, weights)
            anchor, reset = best, epoch
        if epoch > 25 and anchor-best > DELTA:
            anchor, reset = best, epoch
        if epoch % 50 == 0:
            print(seed, epoch, val, chosen, best, flush=True)
        if epoch >= 25 and epoch-reset >= PATIENCE:
            break
    np.savetxt(target/"training.csv", history, delimiter=",", header="epoch,train_mse,val_mse", comments="")
    # Restore via tree_unflatten(tree_structure(m.init(initial)), leaves) and resume at step.
    leaves = m.jax.tree_util.tree_leaves(opt)
    np.savez(target/"last_adam.npz", *leaves, next_step=step)
    stop = "patience" if epoch-reset >= PATIENCE else "limit"
    write(target/"stop.json", dict(stop=stop, epochs=epoch, reset=reset, anchor=anchor,
                                   log_diff=log_diff, weight_diff=weight_diff))
    print(seed, stop, epoch, "best", chosen, best, flush=True)
    for label, (e, v, p), budget in [("short", short, 25), ("long", (chosen,best,weights), epoch)]:
        folder = target/label
        folder.mkdir()
        np.savez(folder/"weights.npz", **p, **{"initial_"+k:w for k,w in initial.items()})
        write(folder/"run.json", dict(data_seed=101, test_seed=TEST_SEED, init_seed=seed,
              budget=label, epochs=budget, best_epoch=e, best_val=v, steps=8*budget,
              parameters=sum(w.size for w in p.values())))


def heldout(d):
    rng = np.random.default_rng(TEST_SEED)
    c = np.repeat(np.arange(m.K), 64)
    r = rng.normal(size=(len(c),m.D)).astype(np.float32)
    order = rng.permutation(len(c))
    x = (d["mu"][c]+r)[order]
    all_x = np.vstack([d["train_x"], d["val_x"], d["test_x"], x])
    assert len(np.unique(all_x, axis=0)) == len(all_x) == 1152
    c = c[order]
    foil = np.array([rng.choice(np.flatnonzero((c==k) & (np.arange(len(c))!=i))) for i,k in enumerate(c)])
    return dict(d, test_x=x, test_category=c, test_residual=r[order], test_id=896+order, foil=foil)


def measure(out, d, orders, cfg):
    summary, delays, windows, traces, calibration = [], [], [], [], []
    analysis = out/"analysis"
    analysis.mkdir()
    for seed in SEEDS:
        initial = m.parameters(seed)
        h0 = {f"initial_{key}_hidden":m.states(initial, d[key+"_x"]) for key in ("train","test")}
        for label in ("short", "long"):
            p = out/f"s{seed}"/label
            path = analysis/f"s{seed}"/label
            path.parent.mkdir(exist_ok=True)
            run_id = f"s{seed}_{label}"
            info = json.loads((p/"run.json").read_text())
            np.savez_compressed(p/"data.npz", **dict(d, orders=orders[:info["epochs"]]))
            saved = np.load(p/"weights.npz")
            weights = {k:saved[k] for k in initial}
            tr, te = [m.states(weights, d[key+"_x"]) for key in ("train","test")]
            y = np.asarray(te@weights["V"] + weights["o"])
            np.savez_compressed(p/"activity.npz", train_hidden=tr, test_hidden=te, output=y, **h0)
            s, ds, ws, ts = analyze(p, path, cfg)
            # Every possible same-class foil, excluding the target itself.
            x, c = d["test_x"], d["test_category"]
            dist = np.sum((y[-m.READ:].mean(0)[:,None,:]-x[None,:,:])**2, axis=2)
            gap = dist - np.diag(dist)[:,None]
            mask = (c[:,None]==c[None,:]) & ~np.eye(len(c), dtype=bool)
            hits = ((gap>0)+.5*(gap==0))[mask].reshape(len(c),63).mean(1)
            np.savetxt(path/"all_foils.csv", np.c_[d["test_id"],hits], delimiter=",",
                       header="test_id,accuracy", comments="")
            s["all_foils"] = hits.mean()
            # The shared analysis functions use the input directory name as the run identifier.
            for rows, collection in [([s],summary),(ds,delays),(ws,windows),(ts,traces)]:
                for row in rows:
                    row["run"] = run_id
                    collection.append(row)
            for stage in ("initial","trained"):
                for row in diagnose(p, cfg, analysis/f"s{seed}", stage):
                    calibration.append(dict(row, run=run_id))
            print(run_id, s["mse"], s["accuracy"], s["all_foils"], flush=True)
    for name, rows in [("summary",summary), ("delay",delays), ("windows",windows),
                       ("probes",traces), ("calibration",calibration)]:
        table(analysis/(name+".csv"), rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SOURCE = m.ROOT/"results"/sys.argv[1]
    out = m.ROOT/"results"/time.strftime("%Y%m%d_%H%M%S_extension")
    out.mkdir()
    print(out, flush=True)
    cfg = json.loads((SOURCE/"config.json").read_text())
    assert hashlib.sha256((SOURCE/"m1.py").read_bytes()).hexdigest()==cfg["source_sha256"]
    for name in ("m1.py","extend.py","extension_protocol.md","analyze.py","diagnose.py"):
        shutil.copy2(m.ROOT/name, out)
    cfg.update(source_sha256=hashlib.sha256((out/"m1.py").read_bytes()).hexdigest(),
               epochs=LIMIT, patience=PATIENCE, delta=DELTA, test_seed=TEST_SEED,
               order_seed=ORDER_SEED, seeds=SEEDS, reference=SOURCE.name, python=sys.version,
               versions={k:version(k) for k in cfg["versions"]}, devices=str(m.jax.devices()))
    write(out/"config.json", cfg)
    src = [SOURCE/f"d101_s{s}"/"data.npz" for s in SEEDS]
    assert len({hashlib.sha256(f.read_bytes()).digest() for f in src})==1
    d = dict(np.load(src[0]))
    rng = np.random.default_rng(ORDER_SEED)
    orders = np.vstack([d["orders"], [rng.permutation(len(d["train_x"])) for _ in range(LIMIT-25)]])
    np.save(out/"orders.npy", orders)
    for seed in SEEDS:
        fit(out, seed, d, orders)
    measure(out, heldout(d), orders, cfg)
