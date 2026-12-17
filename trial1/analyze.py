"""Analyze archived M1 states. No model training or parameter selection."""
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

os.environ.update(OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", OMP_NUM_THREADS="2")
import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def table(path, rows):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def probe(train, tests, d, conditional):
    # Freeze all processing at the training time, including the class means.
    c, t, mu = d["train_category"], d["test_category"], d["mu"]
    if conditional:
        a, b = d["train_residual"], d["test_residual"]
        means = np.stack([train[c == i].mean(0) for i in range(len(mu))])
        train = train - means[c]
        tests = tests - means[t]
    else:
        a, b = mu[c], mu[t]
    scaler = StandardScaler().fit(train)
    reg = Ridge(alpha=1.).fit(scaler.transform(train), a)
    baseline = ((b - a.mean(0))**2).sum()
    return [float(1 - ((b-reg.predict(scaler.transform(x)))**2).sum()/baseline) for x in tests]


def geometry(test, d):
    category = pdist(d["test_category"][:, None], metric="hamming")
    within = category == 0
    resid = pdist(d["test_residual"])[within]
    rdm = np.stack([pdist(h) for h in test])
    return dict(rdm=rdm, category_rdm=category, within_residual_rdm=resid,
                geometry=np.array([[spearmanr(x, y).statistic for y in rdm] for x in rdm]),
                rsa_class=np.array([spearmanr(x, category).statistic for x in rdm]),
                rsa_item=np.array([spearmanr(x[within], resid).statistic for x in rdm]))


def behavior(d, y, cfg, out):
    x, foil = d["test_x"], d["foil"]
    ids = d["test_id"]
    results, items = [], []
    for delay in cfg["delays_steps"]:
        t = cfg["enc_steps"] + delay
        ms = delay*cfg["dt_ms"]
        segment = y[t-cfg["read_steps"]:t]
        pred = segment.mean(0)
        err = np.mean((pred-x)**2, axis=1)
        other = np.mean((pred-x[foil])**2, axis=1)
        hit = (err < other) + 0.5*(err == other)
        q = np.quantile(err, [.1, .5, .9])
        results.append(dict(delay_ms=ms, step_mse=np.mean((segment-x)**2), mse=err.mean(),
                            accuracy=hit.mean(), p10=q[0], median=q[1], p90=q[2]))
        items.extend(dict(delay_ms=ms, item=i, foil=f, mse=e, foil_mse=o, correct=h)
                     for i, f, e, o, h in zip(ids, ids[foil], err, other, hit))
    table(out/"items.csv", items)
    return results


def analyze(p, out, cfg):
    out.mkdir()
    info = json.loads((p/"run.json").read_text())
    d = dict(np.load(p/"data.npz"))
    act = np.load(p/"activity.npz")
    xtr, xte, mu = d["train_x"], d["test_x"], d["mu"]
    stats = dict(run=p.name, **info, mean_baseline=np.mean((xte-xtr.mean(0))**2),
                 prototype_baseline=np.mean((xte-mu[d["test_category"]])**2),
                 prototype_distance=pdist(mu).mean(), prototype_energy=np.mean(mu**2),
                 residual_energy=np.mean(d["train_residual"]**2),
                 within_variance=np.mean([xtr[d["train_category"] == i].var(0) for i in range(len(mu))]),
                 input_class=probe(xtr, xte[None], d, False)[0], input_item=probe(xtr, xte[None], d, True)[0])
    delays = behavior(d, act["output"], cfg, out)
    stats.update(delays[-1])
    windows = cfg["windows"]
    rows, curves = [], []
    matrices = geometry(xte[None], d)
    np.savez_compressed(out/"input.npz", **matrices)
    for prefix in ["initial_", ""]:
        tr, te = act[prefix+"train_hidden"], act[prefix+"test_hidden"]
        assert np.isfinite(tr).all() and np.isfinite(te).all()
        def means(h):
            return np.stack([h[i:j].mean(0) for i, j in windows.values()])
        train, test = means(tr), means(te)
        mats = geometry(test, d)
        for target, cond in [("category", False), ("residual", True)]:
            mats[target] = np.array([probe(h, test, d, cond) for h in train])
        np.savez_compressed(out/(prefix+"matrices.npz"), **mats)
        stage = "initial" if prefix else "trained"
        for i, (w, (a, b)) in enumerate(windows.items()):
            rows.append(dict(run=p.name, stage=stage, window=w, start_ms=a*cfg["dt_ms"],
                             end_ms=b*cfg["dt_ms"], offset_start_ms=(a-cfg["enc_steps"])*cfg["dt_ms"],
                             offset_end_ms=(b-cfg["enc_steps"])*cfg["dt_ms"],
                             category=mats["category"][i,i], residual=mats["residual"][i,i],
                             rsa_class=mats["rsa_class"][i], rsa_item=mats["rsa_item"][i]))
        for t in range(3, len(te), 4):
            curves.append(dict(run=p.name, stage=stage, onset_ms=d["onset_ms"][t],
                               offset_ms=d["offset_ms"][t], category=probe(tr[t], te[t:t+1], d, False)[0],
                               residual=probe(tr[t], te[t:t+1], d, True)[0]))
    stats["geometry_E1_E2"] = mats["geometry"][0,1]
    return stats, [dict(run=p.name, **v) for v in delays], rows, curves


def compare(stats, rows, archive):
    differences = []
    for s in stats:
        seed = s["data_seed"]
        if seed != s["init_seed"]:
            continue
        folder = "results" if seed == 7 else f"results_seed{seed}"
        if archive.is_file():
            with zipfile.ZipFile(archive) as z:
                ref = json.loads(z.read(f"memory_m0_pilot/{folder}/metrics.json"))
        else:
            ref = json.loads((Path(__file__).parent/"pilot_reference"/folder/"metrics.json").read_text())
        diff = dict(run=s["run"])
        for k, key in [("mse","test_mean_prediction_mse"), ("step_mse","test_final_window_mse"),
                       ("accuracy","same_category_2AFC"), ("geometry_E1_E2","early_late_encoding_RDM_spearman"),
                       ("best_epoch","best_validation_epoch")]:
            diff[k] = s[k]-ref[key]
        for stage, key in [("trained","window_probes"), ("initial","untrained_diagnostic_window_probes")]:
            actual = [r for r in rows if r["run"] == s["run"] and r["stage"] == stage]
            diff[stage+"_max_abs_R2"] = max(abs(r[a]-old[b])
                for r, old in zip(actual, ref[key].values())
                for a,b in [("category","category_R2"), ("residual","conditional_residual_R2")])
        differences.append(diff)
    return differences


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    cfg = json.loads((root/"config.json").read_text())
    out = root/time.strftime("analysis_%Y%m%d_%H%M%S")
    out.mkdir()
    shutil.copy2(__file__, out)
    print(out, flush=True)
    stats, delays, windows, traces = [], [], [], []
    for p in sorted(root.glob("d*_s*")):
        s, ds, ws, ts = analyze(p, out/p.name, cfg)
        print(p.name, s["mse"], s["accuracy"], s["geometry_E1_E2"], flush=True)
        stats.append(s)
        delays.extend(ds)
        windows.extend(ws)
        traces.extend(ts)
    archive = Path(__file__).resolve().parent.parent/"memory_m0_pilot.zip"
    table(out/"comparison.csv", compare(stats, windows, archive))
    for name, values in [("summary",stats), ("delay",delays), ("windows",windows), ("probes",traces)]:
        table(out/(name+".csv"), values)
