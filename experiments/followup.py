"""Follow-up runs that check the first results.

Run from the repository root with PYTHONPATH=. and FG_RESULTS=results_followup. Every output records the
software and GPU versions. Usage: python -u experiments/followup.py [c1 c2 c3]

C1  Runtime without host syncs: the forward-gradient update keeps d on the GPU (the original harness called
    d.item() once per parameter tensor, a host sync that backprop does not pay). Batch 64, 256 and 1024; per-repeat
    times kept so the report can show the spread. Plus the MNIST in-place re-timing (e03) without the sync.
C2  Weight-norm control, MLP, lr 2e-4, 20k steps, same initial weights and data stream as e03:
      bp_noise_fixnorm  backprop + the same isotropic noise, then theta rescaled to the norm it would have had
                        without the noise: noise kept, norm growth removed.
    The opposite control (norm growth imposed, noise removed) is experiments/normforced_first.py.
C3  Grid-edge extensions: width-64 forward SGD upward, MLP forward momentum downward. Runs are repeated only if
    the best value moves; old runs are kept under runs_before.
"""
import math
import platform
import sys

import torch

from experiments import e03_mnist as e03
from experiments import e04_runtime as e04
from experiments import e05_optimizers as e05
from experiments import e12_scale as e12
from fg import common, core, models
from fg.common import DEV


def env():
    return dict(torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
                gpu=torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu")


# ---------------------------------------------------------------- C1
def update_nosync(m, d, v):
    for p, vi in zip(m.parameters(), v):
        p.add_(vi * d, alpha=-e04.LR)


def inplace_fg_nosync(d, v, model, lr):
    for p, vi in zip(model.parameters(), v):
        p.add_(vi * d, alpha=-lr)


def c1():
    e04.update = update_nosync
    out = common.load("f1_runtime_nosync", dict(env=env(), batch={}, depth={}))
    for bs in (64, 256, 1024):
        e04.BATCH = bs
        blk = out["batch"].setdefault(str(bs), {})
        for name, make in (("logreg", models.logreg), ("mlp", models.mlp), ("cnn", models.cnn)):
            if name not in blk:
                blk[name] = e04.measure(make, DEV, ("bp", "jvp", "dual"))
                common.save("f1_runtime_nosync", out)
                print("c1 batch", bs, name, flush=True)
    e04.BATCH = 64
    for layers in (10, 50, 100):
        if str(layers) not in out["depth"]:
            out["depth"][str(layers)] = e04.measure(lambda: models.mlp(layers, bias=False), DEV, ("bp", "jvp", "dual"))
            common.save("f1_runtime_nosync", out)
    # MNIST in-place re-timing without the host sync (MLP at both learning rates).
    e03.INPLACE = True
    e03.inplace_fg = inplace_fg_nosync
    data = common.mnist()
    res = common.load("f1_mnist_nosync", dict(env=env()))
    for key, (make, lr, iters) in (("mlp_2e-5", (models.mlp, 2e-5, 20000)), ("mlp_2e-4", (models.mlp, 2e-4, 20000))):
        for method in ("bp", "fg_jvp", "fg_dual"):
            runs = res.setdefault(key, {}).setdefault(method, [])
            for s in range(len(runs), 1):
                runs.append(e03.run(make, lr, iters, method, s, data))
                common.save("f1_mnist_nosync", res)
                print("c1 mnist", key, method, s, flush=True)


# ---------------------------------------------------------------- C2
def c2():
    data = common.mnist()
    (X, Y), (Xv, Yv), (Xt, Yt) = data
    out = common.load("f2_norm_control", dict(env=env()))
    lr0, iters = 2e-4, 20000
    for case in ("bp_noise_fixnorm",):
        runs = out.setdefault(case, [])
        for s in range(len(runs), 1):
            common.fix_random(s)
            model = models.mlp().to(DEV)
            params = list(model.parameters())
            gen = common.batches(X, Y, e03.BATCH)
            log = dict(it=[], val=[], acc=[], norm=[])
            for i in range(1, iters + 1):
                x, y = next(gen)
                lr = lr0 * math.exp(-i * e03.K_DECAY)
                model.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(model(x), y).backward()
                with torch.no_grad():
                    g = core.flatten([p.grad for p in params])
                    for p in params:
                        p.sub_(p.grad, alpha=lr)
                    clean = core.flatten([p for p in params]).norm()
                    gn = g.norm()
                    for p in params:
                        p.sub_(torch.randn_like(p) * gn * lr)
                    scale = clean / core.flatten([p for p in params]).norm()
                    for p in params:
                        p.mul_(scale)
                if i % e03.EVERY == 0:
                    v, a = common.evaluate(model, Xv, Yv)
                    log["it"].append(i)
                    log["val"].append(v)
                    log["acc"].append(a)
                    log["norm"].append(core.flatten([p.detach() for p in params]).norm().item())
            log["test_loss"], log["test_acc"] = common.evaluate(model, Xt, Yt)
            runs.append(log)
            common.save("f2_norm_control", out)
            print("c2", case, s, f"val {log['val'][-1]:.4f} acc {log['test_acc']:.4f} norm {log['norm'][-1]:.2f}", flush=True)


# ---------------------------------------------------------------- C3
def extend(name, path, extra, tune, rerun, better, n_runs):
    """Add grid points to out[path]; if the best value moves, keep old runs as runs_before and rerun."""
    out = common.load(name)
    res = out
    for k in path:
        res = res[k]
    old = str(res.get("best_lr", res.get("lr")))
    for lr in extra:
        if str(lr) not in res["grid"]:
            res["grid"][str(lr)] = tune(lr)
            common.save(name, out)
            print("c3", name, path, lr, res["grid"][str(lr)], flush=True)
    best = better(res["grid"])
    res["extended_on"] = env()["gpu"]
    if float(best) != float(old) and not res.get("runs_before"):
        res["runs_before"], res["runs"] = res["runs"], []
    if "best_lr" in res:
        res["best_lr"] = best
    else:
        res["lr"] = float(best)
    while len(res["runs"]) < n_runs:
        res["runs"].append(rerun(float(best), len(res["runs"])))
        common.save(name, out)
    common.save(name, out)
    print("c3", name, path, old, "->", best, flush=True)


def c3():
    mn = common.mnist()
    e12_best = lambda g: min(g, key=g.get)  # noqa: E731
    e05.ITERS = 10000
    mk64 = lambda: models.mlp(width=64)  # noqa: E731
    extend("e12_scale", ["width", "64", "fg_sgd"], [3e-3], lambda lr: min(e05.run(mk64, "fg", "sgd", lr, 100, mn)["val"]),
           lambda lr, s: e05.run(mk64, "fg", "sgd", lr, s, mn), e12_best, e12.RUNS)
    e05_best = lambda g: min(g, key=lambda k: g[k]["val"])  # noqa: E731
    extend("e05_optimizers", ["mlp", "fg_momentum"], [3e-6, 1e-6],
           lambda lr: (lambda r: dict(val=min(r["val"]), acc=r["acc"][-1]))(e05.run(models.mlp, "fg", "momentum", lr, 100, mn)),
           lambda lr, s: e05.run(models.mlp, "fg", "momentum", lr, s, mn), e05_best, e05.RUNS)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["c1", "c2", "c3"]
    for part in parts:
        print("=====", part, env(), flush=True)
        globals()[part]()
