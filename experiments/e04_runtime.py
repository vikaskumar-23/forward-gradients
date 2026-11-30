"""Runtime cost R = time(gradient + update) / time(forward only), and memory, vs architecture and depth.

Paper Section 5.2 and Figure 6, with each forward engine measured separately.
Every engine updates in place with the same bare loop. Forward gradient never materialises g, as in
Algorithm 1: theta -= lr * d * v, so it holds n extra numbers (v), the same as backprop's n (the grads).
"""
import torch
import torch.nn.functional as F
from torch.func import jvp

from fg import common, core, dual, models
from fg.common import clock

ITERS, WARM, REPEATS = 60, 10, 10
BATCH = 64
LR = 1e-9  # keeps weights still, so every engine sees the same net


def base(m, x, y):
    with torch.no_grad():
        return F.cross_entropy(m(x), y)


def backprop(m, x, y):
    m.zero_grad(set_to_none=True)
    F.cross_entropy(m(x), y).backward()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(p.grad, alpha=-LR)


def update(m, d, v):
    for p, vi in zip(m.parameters(), v):
        p.add_(vi, alpha=-LR * d.item())


def fg_jvp(m, x, y):
    with torch.no_grad():
        p = tuple(m.parameters())
        v = core.tangent(p)
        d = jvp(core.functional(m, lambda o: F.cross_entropy(o, y), x), (p,), (v,))[1]
        update(m, d, v)


def fg_dual(m, x, y, stack=False):
    with torch.no_grad():
        v = core.tangent(tuple(m.parameters()))
        update(m, dual.xent(*dual.forward(m, x, v, stack), y)[1], v)


def fg_stack(m, x, y):
    fg_dual(m, x, y, True)


ENGINES = dict(bp=backprop, jvp=fg_jvp, dual=fg_dual, stack=fg_stack)


def timed(fn, make, x, y, dev):
    m = make().to(dev)
    for _ in range(WARM):
        fn(m, x, y)
    t0 = clock()
    for _ in range(ITERS):
        fn(m, x, y)
    return (clock() - t0) / ITERS


def memory(fn, make, x, y, dev):
    if dev.type != "cuda":
        return 0
    torch.cuda.empty_cache()
    m = make().to(dev)
    fn(m, x, y)
    common.peak_mem(reset=True)
    fn(m, x, y)
    return common.peak_mem()


def measure(make, dev, engines):
    x = torch.randn(BATCH, 1, 28, 28, device=dev)
    y = torch.randint(0, 10, (BATCH,), device=dev)
    # Round-robin, so slow drift of the machine hits every engine equally.
    t = {k: [] for k in ("base", *engines)}
    for _ in range(REPEATS):
        t["base"].append(timed(base, make, x, y, dev))
        for e in engines:
            t[e].append(timed(ENGINES[e], make, x, y, dev))
    return dict(times=t, mem={e: memory(ENGINES[e], make, x, y, dev) for e in engines})


def main():
    dev = common.DEV
    out = dict(device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", arch={}, depth={}, cpu={})
    for name, make in (("logreg", models.logreg), ("mlp", models.mlp), ("cnn", models.cnn)):
        engines = ("bp", "jvp", "dual", "stack") if name == "cnn" else ("bp", "jvp", "dual")
        out["arch"][name] = measure(make, dev, engines)
        out["cpu"][name] = measure(make, torch.device("cpu"), engines)
        print(name, flush=True)
        common.save("e04_runtime", out)
    for layers in (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        out["depth"][layers] = measure(lambda: models.mlp(layers, bias=False), dev, ("bp", "jvp", "dual"))
        print(layers, flush=True)
        common.save("e04_runtime", out)


if __name__ == "__main__":
    main()
