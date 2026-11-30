"""Paper Figures 3-5: logistic regression, MLP and CNN on MNIST, same hyperparameters as the paper.

FG_INPLACE=1 replaces optimiser.step() by a bare in-place update for every method, as in e04:
backprop does p -= lr * grad, forward gradient does p -= lr * d * v and never stores g. Use it for timing.
"""
import math
import os

import torch
import torch.nn.functional as F

from fg import common, core, dual, models
from fg.common import DEV, clock

CONFIGS = {
    "logreg_1e-4": (models.logreg, 1e-4, 25000),
    "mlp_2e-5": (models.mlp, 2e-5, 20000),
    "mlp_2e-4": (models.mlp, 2e-4, 20000),
    "cnn_2e-4": (models.cnn, 2e-4, 40000),
}
METHODS = ("bp", "fg_jvp", "fg_dual")
K_DECAY = 1e-4
BATCH = 64
EVERY = 500


def step_bp(model, x, y):
    loss = F.cross_entropy(model(x), y)
    model.zero_grad(set_to_none=True)
    loss.backward()
    return loss.detach()


def step_jvp(model, x, y):
    with torch.no_grad():
        f = core.functional(model, lambda o: F.cross_entropy(o, y), x)
        loss, g = core.forward_grad(f, tuple(model.parameters()))
        core.set_grads(model, g)
    return loss


def step_dual(model, x, y):
    with torch.no_grad():
        p = tuple(model.parameters())
        v = core.tangent(p)
        loss, d = dual.xent(*dual.forward(model, x, v, stack=True), y)
        core.set_grads(model, [d * vi for vi in v])
    return loss


STEP = dict(bp=step_bp, fg_jvp=step_jvp, fg_dual=step_dual)
INPLACE = os.environ.get("FG_INPLACE") == "1"


def inplace_bp(model, x, y, lr):
    loss = step_bp(model, x, y)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(p.grad, alpha=-lr)
    return loss


def inplace_fg(d, v, model, lr):
    a = -lr * d.item()
    for p, vi in zip(model.parameters(), v):
        p.add_(vi, alpha=a)


def inplace_jvp(model, x, y, lr):
    with torch.no_grad():
        p = tuple(model.parameters())
        v = core.tangent(p)
        loss, d = torch.func.jvp(core.functional(model, lambda o: F.cross_entropy(o, y), x), (p,), (v,))
        inplace_fg(d, v, model, lr)
    return loss


def inplace_dual(model, x, y, lr):
    with torch.no_grad():
        v = core.tangent(tuple(model.parameters()))
        loss, d = dual.xent(*dual.forward(model, x, v, stack=True), y)
        inplace_fg(d, v, model, lr)
    return loss


INPLACE_STEP = dict(bp=inplace_bp, fg_jvp=inplace_jvp, fg_dual=inplace_dual)


def run(make, lr, iters, method, s, data):
    (X, Y), (Xv, Yv), (Xt, Yt) = data
    common.fix_random(s)
    model = make().to(DEV)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    gen, step = common.batches(X, Y, BATCH), STEP[method]
    log = dict(it=[], train=[], val=[], acc=[], time=[], norm=[])
    elapsed, window = 0.0, torch.zeros((), device=DEV)
    for i in range(1, iters + 1):
        x, y = next(gen)
        if i % EVERY == 1:
            mark = clock()
        now = lr * math.exp(-i * K_DECAY)
        if INPLACE and method in INPLACE_STEP:
            window += INPLACE_STEP[method](model, x, y, now)
        else:
            for g in opt.param_groups:
                g["lr"] = now
            window += step(model, x, y)
            opt.step()
        if i % EVERY == 0:
            elapsed += clock() - mark  # eval below stays outside the clock
            v, a = common.evaluate(model, Xv, Yv)
            log["it"].append(i)
            log["train"].append(window.item() / EVERY)
            log["val"].append(v)
            log["acc"].append(a)
            log["time"].append(elapsed)
            log["norm"].append(core.flatten([p.detach() for p in model.parameters()]).norm().item())
            window.zero_()
    log["test_loss"], log["test_acc"] = common.evaluate(model, Xt, Yt)
    return log


def main():
    data = common.mnist()
    out = common.load("e03_mnist", {})
    for name, (make, lr, iters) in CONFIGS.items():
        for method in METHODS:
            runs = out.setdefault(name, {}).setdefault(method, [])
            for s in range(len(runs), 1):
                runs.append(run(make, lr, iters, method, s, data))
                r = runs[-1]
                print(name, method, s, f"val {r['val'][-1]:.4f} acc {r['test_acc']:.4f} t {r['time'][-1]:.1f}", flush=True)
                common.save("e03_mnist", out)


if __name__ == "__main__":
    main()
