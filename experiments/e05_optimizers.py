"""Paper future work: forward gradients inside momentum, RMSProp and Adam.

Also tests a step-size rule derived for FGD. On a quadratic with Hessian H,
E[f(theta - eta g)] - f = -eta |grad|^2 + eta^2/2 (tr(H) |grad|^2 + 2 grad^T H grad),
so the best eta is about 1 / tr(H), far below BP's 1 / lambda_max. Forward-over-forward gives
v^T H v, an unbiased estimate of tr(H), in the same forward pass (Hutchinson).
"""
import math

import torch
import torch.nn.functional as F

from fg import common, core, models
from fg.common import DEV, clock

OPTS = dict(
    sgd=lambda p, lr: torch.optim.SGD(p, lr=lr),
    momentum=lambda p, lr: torch.optim.SGD(p, lr=lr, momentum=0.9),
    rmsprop=lambda p, lr: torch.optim.RMSprop(p, lr=lr),
    adam=lambda p, lr: torch.optim.Adam(p, lr=lr),
)
GRID = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
AUTO_GRID = [0.03, 0.1, 0.3]  # safety factor alpha in eta = alpha / tr(H)
ITERS, BATCH, EVERY = 10000, 64, 250
WARM = 50
RUNS = 1


def run(make, mode, opt_name, lr, s, data):
    (X, Y), (Xv, Yv), (Xt, Yt) = data
    common.fix_random(s)
    model = make().to(DEV)
    opt = OPTS["sgd" if opt_name == "auto" else opt_name](model.parameters(), lr)
    gen = common.batches(X, Y, BATCH)
    log = dict(it=[], val=[], acc=[], time=[], trace=[])
    elapsed, trace = 0.0, None
    for i in range(1, ITERS + 1):
        x, y = next(gen)
        if i % EVERY == 1:
            mark = clock()
        decay = math.exp(-i * 1e-4)
        if mode == "bp":
            model.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), y).backward()
        else:
            with torch.no_grad():
                f = core.functional(model, lambda o: F.cross_entropy(o, y), x)
                p = tuple(model.parameters())
                if opt_name == "auto":
                    v = core.tangent(p)
                    d, c = core.curvature(f, p, v)
                    c = c.clamp_min(0)
                    # First WARM steps only estimate tr(H): one sample can be near 0, and eta would explode.
                    trace = c if trace is None else trace + (c - trace) * max(0.01, 1 / i)
                    g = [(d * vi if i > WARM else torch.zeros_like(vi)) for vi in v]
                else:
                    g = core.forward_grad(f, p)[1]
                core.set_grads(model, g)
        for group in opt.param_groups:
            group["lr"] = (lr / (trace.item() + 1e-8) if opt_name == "auto" else lr) * decay
        opt.step()
        if i % EVERY == 0:
            elapsed += clock() - mark
            if not all(torch.isfinite(q).all() for q in model.parameters()):
                return dict(diverged=True, val=[float("inf")], acc=[0.0], test_acc=0.0)
            v, a = common.evaluate(model, Xv, Yv)
            log["it"].append(i)
            log["val"].append(v)
            log["acc"].append(a)
            log["time"].append(elapsed)
            log["trace"].append(trace.item() if trace is not None else None)
    log["test_loss"], log["test_acc"] = common.evaluate(model, Xt, Yt)
    return log


def main():
    data = common.mnist()
    out = common.load("e05_optimizers", {})
    for name, make in (("mlp", models.mlp), ("cnn", models.cnn)):
        for mode, opts in (("bp", list(OPTS)), ("fg", [*OPTS, "auto"])):
            for opt_name in opts:
                key = f"{mode}_{opt_name}"
                res = out.setdefault(name, {}).setdefault(key, dict(grid={}, runs=[]))
                for lr in AUTO_GRID if opt_name == "auto" else GRID:
                    if str(lr) not in res["grid"]:
                        r = run(make, mode, opt_name, lr, 100, data)
                        res["grid"][str(lr)] = dict(val=min(r["val"]), acc=r["acc"][-1])
                        common.save("e05_optimizers", out)
                res["best_lr"] = min(res["grid"], key=lambda k: res["grid"][k]["val"])
                while len(res["runs"]) < RUNS:
                    res["runs"].append(run(make, mode, opt_name, float(res["best_lr"]), len(res["runs"]), data))
                    common.save("e05_optimizers", out)
                print(name, key, res["best_lr"], [r["test_acc"] for r in res["runs"]], flush=True)


if __name__ == "__main__":
    main()
