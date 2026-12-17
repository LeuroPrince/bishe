"""Exploratory after primary analysis. Only training items set the calibration."""
from analyze import Path, np, sys, shutil, table, json, spearmanr, time, StandardScaler, Ridge


def diagnose(p, cfg, analysis, stage):
    d = dict(np.load(p/"data.npz"))
    prefix = "initial_" if stage == "initial" else ""
    act = np.load(p/"activity.npz")
    mat = np.load(analysis/p.name/(prefix+"matrices.npz"))
    c, t = d["train_category"], d["test_category"]
    r, y = d["train_residual"], d["test_residual"]
    within = mat["category_rdm"] == 0
    def center(h):
        means = np.stack([h[c==i].mean(0) for i in range(len(d["mu"]))])
        return means
    train, test, rms = [], [], []
    for a, b in cfg["windows"].values():
        tr = act[prefix+"train_hidden"][a:b].mean(0)
        te = act[prefix+"test_hidden"][a:b].mean(0)
        means = center(tr)
        train.append(tr-means[c])
        test.append(te-means[t])
        rms.append(np.sqrt(np.mean(train[-1]**2)))
    rows = []
    for i, source in enumerate(cfg["windows"]):
        scaler = StandardScaler().fit(train[i])
        reg = Ridge(alpha=1.).fit(scaler.transform(train[i]), r)
        def score(x):
            pred = reg.predict(scaler.transform(x))
            return 1 - ((pred-y)**2).sum()/((y-r.mean(0))**2).sum()
        for j, target in enumerate(cfg["windows"]):
            a, b = mat["rdm"][[i,j]]
            rows.append(dict(run=p.name, stage=stage, source=source, target=target,
                             source_rms=rms[i], target_rms=rms[j], raw=mat["residual"][i,j],
                             recentered=score(test[j]), rescaled=score(test[j]*(rms[i]/rms[j])),
                             refit=mat["residual"][j,j], all_pairs=mat["geometry"][i,j],
                             within_pairs=spearmanr(a[within], b[within]).statistic))
    return rows


if __name__ == "__main__":
    analysis = Path(sys.argv[1]).resolve()
    root = analysis.parent
    cfg = json.loads((root/"config.json").read_text())
    out = analysis/time.strftime("diagnostic_%Y%m%d_%H%M%S")
    out.mkdir()
    shutil.copy2(__file__, out)
    print(out)
    rows = [row for p in sorted(root.glob("d*_s*")) for stage in ["initial", "trained"]
            for row in diagnose(p, cfg, analysis, stage)]
    table(out/"calibration.csv", rows)
    for original in [True, False]:
        for stage in ["initial", "trained"]:
            for pair in ["E1E2", "E2E1", "D2E2", "D1D2"]:
                group = [r for r in rows if r["run"].startswith("d101") != original
                         and r["stage"] == stage and r["source"]+r["target"] == pair]
                print(original, stage, pair, np.mean([list(r.values())[4:] for r in group], 0).round(4))
