"""Independent NumPy replay and consistency checks on disk, no retraining."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def verify(diag):
    ana, root = diag.parent, diag.parent.parent
    cfg = json.loads((root/"config.json").read_text())
    assert hashlib.sha256((root/"m1.py").read_bytes()).hexdigest() == cfg["source_sha256"]
    with (ana/"summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    assert len(summary) == 6
    fixed = set()
    for row in summary:
        p = root/row["run"]
        d = dict(np.load(p/"data.npz"))
        w = dict(np.load(p/"weights.npz"))
        a = np.load(p/"activity.npz")
        if row["data_seed"] == "101":
            fixed.add(hashlib.sha256((p/"data.npz").read_bytes()).digest())
        ids = []
        for key, count in zip(["train","val","test"], [128,32,64]):
            c = d[key+"_category"]
            np.testing.assert_array_equal(np.bincount(c), [count]*4)
            np.testing.assert_array_equal(d[key+"_x"], d["mu"][c]+d[key+"_residual"])
            ids.extend(d[key+"_id"])
        assert sorted(ids) == list(range(896))
        np.testing.assert_array_equal(d["visible"], np.arange(80)<40)
        np.testing.assert_array_equal(d["offset_ms"], d["onset_ms"]-800)
        for order in d["orders"]:
            np.testing.assert_array_equal(np.sort(order), np.arange(512))
        hist = np.loadtxt(p/"training.csv", delimiter=",", skiprows=1)
        assert hist.shape == (25,3) and hist[:,2].argmin()+1 == int(row["best_epoch"])
        for key in ["val", "test"]:
            x = d[key+"_x"]
            h = np.zeros((len(x),64), dtype=np.float32)
            hs = []
            for t in range(80):
                drive = h@w["W"] + (x@w["U"] if t<40 else 0) + w["b"]
                h = .8*h+.2*np.tanh(drive)
                hs.append(h)
            y = np.stack(hs)@w["V"] + w["o"]
            loss = np.mean((y[-5:]-x)**2)
            expected = hist[:,2].min() if key=="val" else float(row["step_mse"])
            np.testing.assert_allclose(loss, expected, atol=1e-5)
        diff = np.max(abs(np.stack(hs)-a["test_hidden"]))
        np.testing.assert_allclose(hs, a["test_hidden"], atol=1e-4)
        np.testing.assert_allclose(y, a["output"], atol=1e-4)
        f, c = d["foil"], d["test_category"]
        assert (f != np.arange(len(x))).all() and (c == c[f]).all()
        pred = y[-5:].mean(0)
        dist = np.linalg.norm(pred-x, axis=1)
        other = np.linalg.norm(pred-x[f], axis=1)
        acc = (dist<other).mean()+.5*(dist==other).mean()
        assert acc == float(row["accuracy"]) > .5
        np.testing.assert_allclose(np.mean((pred-x)**2), float(row["mse"]), atol=1e-5)
        assert float(row["mse"]) < min(float(row[k]) for k in ["mean_baseline","prototype_baseline"])
        for prefix in ["", "initial_"]:
            m = np.load(ana/p.name/(prefix+"matrices.npz"))
            assert m["rdm"].shape == (4,32640) and np.isfinite(m["residual"]).all()
            np.testing.assert_allclose(m["geometry"], m["geometry"].T)
            np.testing.assert_allclose(m["geometry"].diagonal(), 1)
        print(p.name, "PASS", "max |dh|", diff, "accuracy", acc)
    assert len(fixed)==1
    with (diag/"calibration.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==192
    for row in rows:
        if row["source"] == row["target"]:
            for name in ["recentered", "rescaled", "refit"]:
                np.testing.assert_allclose(float(row[name]),float(row["raw"]),atol=1e-5)
    print("Fixed data, splits, checkpoints, masks, foils, readout and matrix checks passed.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
