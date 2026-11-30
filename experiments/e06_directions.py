"""Paper Section 3.4 and footnote 8: which directions, and how many per step?

All runs spend the same budget of forward passes, so K tangents means BUDGET / K steps.
The question is whether forward passes buy more as better gradients or as more steps.
"""
import torch
import torch.nn.functional as F

from fg import common, core, models
from fg.common import DEV, clock

BUDGET, BATCH = 16000, 64
GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
RUNS = 1
CASES = [(d, k) for d in ("normal", "rademacher", "orthogonal") for k in (1, 4, 16, 64)] + [("guided", 2)]


def cosine(model, x, y, g):
    with torch.enable_grad():
        true = torch.autograd.grad(F.cross_entropy(model(x), y), list(model.parameters()))
    return F.cosine_similarity(core.flatten(true), core.flatten(g), dim=0).item()


def run(dist, k, lr, s, data):
    (X, Y), (Xv, Yv), (Xt, Yt) = data
    common.fix_random(s)
    model = models.mlp().to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    gen, steps = common.batches(X, Y, BATCH), BUDGET // k
    every = max(1, steps // 40)
    log = dict(it=[], val=[], cos=[], guide_cos=[], time=[])
    elapsed, guide = 0.0, None
    for i in range(1, steps + 1):
        x, y = next(gen)
        if i % every == 1 or every == 1:
            mark = clock()
        with torch.no_grad():
            p = tuple(model.parameters())
            f = core.functional(model, lambda o: F.cross_entropy(o, y), x)
            if dist == "guided":
                _, g = core.guided_grad(f, p, guide) if guide is not None else core.forward_grad(f, p, k=2)
                guide = g if guide is None else [0.9 * a + 0.1 * b for a, b in zip(guide, g)]
            else:
                _, g = core.forward_grad(f, p, k=k, dist=dist)
            core.set_grads(model, g)
        opt.step()
        if i % every == 0:
            elapsed += clock() - mark
            if not torch.isfinite(core.flatten(model.parameters())).all():
                return dict(diverged=True, val=[float("inf")], test_acc=0.0)
            v, _ = common.evaluate(model, Xv, Yv)
            log["it"].append(i * k)
            log["val"].append(v)
            log["cos"].append(cosine(model, x, y, g))
            log["time"].append(elapsed)
    log["test_loss"], log["test_acc"] = common.evaluate(model, Xt, Yt)
    return log


def main():
    data = common.mnist()
    out = common.load("e06_directions", {})
    for dist, k in CASES:
        key = f"{dist}_{k}"
        res = out.setdefault(key, dict(grid={}, runs=[]))
        for lr in GRID:
            if str(lr) not in res["grid"]:
                res["grid"][str(lr)] = min(run(dist, k, lr, 100, data)["val"])
                common.save("e06_directions", out)
        res["best_lr"] = min(res["grid"], key=res["grid"].get)
        while len(res["runs"]) < RUNS:
            res["runs"].append(run(dist, k, float(res["best_lr"]), len(res["runs"]), data))
            common.save("e06_directions", out)
        print(key, res["best_lr"], [r["test_acc"] for r in res["runs"]], flush=True)


if __name__ == "__main__":
    main()
