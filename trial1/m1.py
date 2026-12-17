"""BrainPy M1. Task, initialisation and Adam follow memory_m0_pilot.zip/m0_pilot.py."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.update(JAX_PLATFORMS="cpu", MPLBACKEND="Agg", MPLCONFIGDIR=str(ROOT / "mpl-cache"),
                  JAX_ENABLE_COMPILATION_CACHE="false", OMP_NUM_THREADS="2",
                  MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
import zipfile
from importlib.metadata import version

import brainpy as bp
import brainpy.math as bm
import jax
import jax.numpy as jnp
from jax.example_libraries import optimizers
import numpy as np

PILOT = ROOT.parent / "memory_m0_pilot.zip"
D, N, K, BATCH = 32, 64, 4, 64
DT, TAU, ENC, DELAY, READ = 20, 100, 40, 40, 5
WINDOWS = {"E1": (0, 10), "E2": (30, 40), "D1": (40, 50), "D2": (70, 80)}
DELAYS = [10, 20, 30, 40]
LR = 0.003
init, update, get = optimizers.adam(LR)


def dataset(seed):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=(K, D))
    mu -= mu.mean(axis=0)
    mu /= np.sqrt(np.mean(mu**2))
    mu = mu.astype(np.float32)
    splits = {}
    start = 0
    for name, count in zip(("train", "val", "test"), (128, 32, 64)):
        c = np.repeat(np.arange(K), count)
        residual = rng.normal(size=(len(c), D)).astype(np.float32)
        order = rng.permutation(len(c))
        splits[name] = ((mu[c] + residual)[order], c[order], residual[order], order + start)
        start += len(c)
    assert len(np.unique(np.concatenate([s[0] for s in splits.values()]), axis=0)) == start
    orders = np.stack([rng.permutation(len(splits["train"][0])) for _ in range(25)])
    labels = splits["test"][1]
    foil = np.array([rng.choice(np.flatnonzero((labels == ci) & (np.arange(len(labels)) != i)))
                     for i, ci in enumerate(labels)])
    assert np.all(labels == labels[foil]) and np.all(foil != np.arange(len(labels)))
    return mu, splits, orders, foil


def parameters(seed):
    a, b, c = jax.random.split(jax.random.PRNGKey(seed), 3)
    return dict(U=jax.random.normal(a, (D, N)) / np.sqrt(D),
                W=jax.random.normal(b, (N, N)) * 0.8 / np.sqrt(N),
                V=jax.random.normal(c, (N, D)) / np.sqrt(N),
                b=jnp.zeros(N), o=jnp.zeros(D))


class M1(bp.DynamicalSystem):
    def update(self, h, u, p):
        a = DT / TAU
        drive = h @ p["W"] + u @ p["U"] + p["b"]
        return (1 - a) * h + a * jnp.asarray(bm.tanh(drive))


model = M1()
on = jnp.arange(ENC + DELAY) < ENC


@jax.jit
def states(p, x):
    def step(h, visible):
        h = model(h, jnp.where(visible, x, 0.), p)
        return h, h
    return bm.scan(step, jnp.zeros((len(x), N)), on)[1]


def loss(p, x):
    y = states(p, x)[-READ:] @ p["V"] + p["o"]
    return jnp.mean((y - x[None])**2)


evaluate = jax.jit(loss)


@jax.jit
def train_step(i, opt, x):
    value, grad = jax.value_and_grad(loss)(get(opt), x)
    return update(i, grad, opt), value


def smoke(out):
    mu, splits, orders, foil = dataset(7)
    x = splits["train"][0][:8]
    p = parameters(7)
    h = np.zeros((len(x), N), np.float32)
    expected = []
    for t in range(80):
        u = x if t < 40 else np.zeros_like(x)
        h = 0.8*h + 0.2*np.tanh(h @ np.asarray(p["W"]) + u @ np.asarray(p["U"]))
        expected.append(h)
    hs = np.asarray(states(p, x))
    np.testing.assert_allclose(hs, expected, atol=2e-6)
    np.testing.assert_array_equal(hs, states(p, x))
    y = hs[-5:] @ np.asarray(p["V"]) + np.asarray(p["o"])
    np.testing.assert_allclose(evaluate(p, x), np.mean((y-x)**2), rtol=1e-5)
    opt, value = train_step(0, init(p), x)
    assert np.isfinite(value) and np.linalg.norm(get(opt)["W"] - p["W"]) > 0
    print("Smoke passed. NumPy max |dh|", np.max(abs(hs-expected)), "batch MSE", float(value))
    # The full local M0 archive enables an additional historical trajectory check.
    if not PILOT.is_file():
        return
    with zipfile.ZipFile(PILOT) as z:
        for seed, sub in [(7, "results"), (8, "results_seed8"), (9, "results_seed9")]:
            with z.open(f"memory_m0_pilot/{sub}/model_and_test.npz") as f, np.load(f) as old:
                x = dataset(seed)[1]["test"][0]
                np.testing.assert_array_equal(x, old["test_x"])
                weights = {k: old["param_" + k] for k in p}
                err = np.max(abs(np.asarray(states(weights, x)) - old["test_hidden"]))
                print("archive", seed, "max |dh|", err)
                assert err < 1e-4


def train(out, data_seed, seed):
    started = time.perf_counter()
    out.mkdir()
    mu, splits, orders, foil = dataset(data_seed)
    arrays = {name+"_"+field: arr for name, split in splits.items()
              for field, arr in zip(("x", "category", "residual", "id"), split)}
    np.savez_compressed(out/"data.npz", **arrays, mu=mu, foil=foil, orders=orders,
                        visible=on, onset_ms=np.arange(1, 81)*DT, offset_ms=(np.arange(1, 81)-ENC)*DT)
    x, val = arrays["train_x"], arrays["val_x"]
    initial = parameters(seed)
    opt = init(initial)
    best = np.inf
    history = []
    i = 0
    for epoch, order in enumerate(orders, 1):
        losses = []
        for batch in order.reshape(-1, BATCH):
            opt, value = train_step(i, opt, x[batch])
            losses.append(float(value))
            i += 1
        current = get(opt)
        vl = float(evaluate(current, val))
        history.append((epoch, np.mean(losses), vl))
        if vl < best:
            best, best_epoch, p = vl, epoch, current
        if epoch == 1 or epoch % 5 == 0:
            print(out.name, epoch, history[-1][1], vl, flush=True)
    np.savetxt(out/"training.csv", history, delimiter=",", header="epoch,train_mse,val_mse", comments="")
    np.savez(out/"weights.npz", **p, **{"initial_"+k: v for k, v in initial.items()})
    test = arrays["test_x"]
    h = np.asarray(states(p, test))
    y = np.asarray(jnp.asarray(h) @ p["V"] + p["o"])
    np.testing.assert_allclose(np.mean((y[-READ:] - test)**2), evaluate(p, test), rtol=1e-5)
    np.savez_compressed(out/"activity.npz", test_hidden=h, output=y,
                        initial_test_hidden=states(initial, test),
                        train_hidden=states(p, x), initial_train_hidden=states(initial, x))
    record = dict(data_seed=data_seed, init_seed=seed, best_epoch=best_epoch, best_val=best,
                  steps=i, parameters=sum(v.size for v in p.values()), seconds=time.perf_counter()-started)
    (out/"run.json").write_text(json.dumps(record, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full"])
    args = parser.parse_args()
    out = ROOT/"results"/(time.strftime("%Y%m%d_%H%M%S") + "_" + args.mode)
    out.mkdir(parents=True)
    shutil.copy2(__file__, out)
    config = dict(python=sys.version, platform=platform.platform(),
                  versions={k: version(k) for k in ("brainpy", "brainstate", "jax", "jaxlib", "numpy",
                                                     "scipy", "scikit-learn", "matplotlib")},
                  devices=str(jax.devices()), dt_ms=DT, tau_ms=TAU, enc_steps=ENC, delay_steps=DELAY,
                  read_steps=READ, windows=WINDOWS, delays_steps=DELAYS, input_dim=D, units=N, classes=K,
                  batch=BATCH, epochs=25, adam_lr=LR, dense=True, init_sd=dict(U=1/np.sqrt(D),
                  W=0.8/np.sqrt(N), V=1/np.sqrt(N)), bias_init=0, ridge_alpha=1.,
                  pilot_sha256=hashlib.sha256(PILOT.read_bytes()).hexdigest() if PILOT.is_file() else None,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/"config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(out, flush=True)
    if args.mode == "smoke":
        smoke(out)
    else:
        for data_seed, seed in [(7,7), (8,8), (9,9), (101,7), (101,8), (101,9)]:
            train(out/f"d{data_seed}_s{seed}", data_seed, seed)
