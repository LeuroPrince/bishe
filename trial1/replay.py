"""Rebuild the M1 results from published seeds and checkpoints without training."""
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import m1
import numpy as np
import extend


def run(script, path):
    subprocess.run([sys.executable, "-B", str(m1.ROOT/script), str(path)], check=True)


def compare_tables(rebuilt, published, names):
    for name in names:
        with (rebuilt/name).open(newline="") as a, (published/name).open(newline="") as b:
            actual, expected = list(csv.DictReader(a)), list(csv.DictReader(b))
        assert len(actual) == len(expected), name
        for row, reference in zip(actual, expected):
            assert row.keys() == reference.keys(), name
            for key, value in reference.items():
                try:
                    target = float(value)
                except ValueError:
                    assert row[key] == value, (name, key, value)
                else:
                    np.testing.assert_allclose(float(row[key]), target, atol=1e-5, rtol=1e-5,
                                               err_msg=f"{name}: {key}")


def main():
    archives = m1.ROOT/"results"
    baseline = archives/"20261216_142758_full"
    extension = archives/"20261217_145334_extension"
    output = m1.ROOT/"replayed"
    output.mkdir(exist_ok=True)
    target = Path(tempfile.mkdtemp(dir=output))
    print(target, flush=True)
    short, long = target/baseline.name, target/extension.name
    shutil.copytree(baseline, short, ignore=shutil.ignore_patterns("analysis_*"))
    shutil.copytree(extension, long, ignore=shutil.ignore_patterns("analysis", "last_adam.npz"))
    for folder in sorted(short.glob("d*_s*")):
        info = json.loads((folder/"run.json").read_text())
        mu, splits, orders, foil = m1.dataset(info["data_seed"])
        arrays = {f"{split}_{field}": value for split, values in splits.items()
                  for field, value in zip(("x", "category", "residual", "id"), values)}
        data = dict(arrays, mu=mu, foil=foil, orders=orders, visible=np.asarray(m1.on),
                    onset_ms=np.arange(1, 81)*m1.DT, offset_ms=(np.arange(1, 81)-m1.ENC)*m1.DT)
        np.savez_compressed(folder/"data.npz", **data)
        with np.load(folder/"weights.npz") as saved:
            activity = {}
            for prefix in ("", "initial_"):
                weights = {key: saved[prefix+key] for key in ("U", "W", "V", "b", "o")}
                for split in ("train", "test"):
                    hidden = m1.states(weights, data[f"{split}_x"])
                    activity[f"{prefix}{split}_hidden"] = hidden
                if not prefix:
                    activity["output"] = hidden @ weights["V"] + weights["o"]
        np.savez_compressed(folder/"activity.npz", **activity)

    run("analyze.py", short)
    analysis = next(short.glob("analysis_*"))
    run("diagnose.py", analysis)
    diagnostic = next(analysis.glob("diagnostic_*"))
    run("verify.py", diagnostic)
    published = baseline/"analysis_20261216_142927"
    tables = ("summary.csv", "delay.csv", "windows.csv", "probes.csv")
    compare_tables(analysis, published, (*tables, "comparison.csv"))
    compare_tables(diagnostic, published/"diagnostic_20261216_143015", ("calibration.csv",))

    cfg = json.loads((long/"config.json").read_text())
    with np.load(short/"d101_s7"/"data.npz") as saved:
        data = dict(saved)
    rng = np.random.default_rng(cfg["order_seed"])
    extra = [rng.permutation(len(data["train_x"])) for _ in range(cfg["epochs"]-len(data["orders"]))]
    orders = np.vstack([data["orders"], extra])
    np.save(long/"orders.npy", orders)
    extend.measure(long, extend.heldout(data), orders, cfg)
    run("check_extension.py", long)
    compare_tables(long/"analysis", extension/"analysis",
                   (*tables, "calibration.csv", "exploratory_ranks.csv"))
    print("Rebuilt results agree with the published tables.")


if __name__ == "__main__":
    main()
