"""Paper Figure 2: forward gradient descent vs gradient descent on Beale and Rosenbrock."""
import time

import torch
from torch.func import grad, jvp

from fg import common


def beale(p):
    x, y = p
    return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2 + (2.625 - x + x * y**3) ** 2


def rosenbrock(p):
    x, y = p
    return (1 - x) ** 2 + 100 * (y - x**2) ** 2


# Paper does not state the start points; these match the extent of its trajectory panels.
PROBLEMS = {
    "beale": (beale, (1.0, -0.4), 0.01, 1000),
    "rosenbrock": (rosenbrock, (-1.0, 0.0), 5e-4, 25000),
}


def descend(f, start, lr, iters, forward):
    p = torch.tensor(start, dtype=torch.float64)
    every = max(1, iters // 200)
    losses, path, t = [], [], 0.0
    for i in range(iters):
        t0 = time.perf_counter()
        if forward:
            v = torch.randn_like(p)
            val, d = jvp(f, (p,), (v,))
            p = p - lr * d * v
        else:
            val = f(p)
            p = p - lr * grad(f)(p)
        t += time.perf_counter() - t0
        if i % every == 0:
            losses.append(val.item())
            path.append(p.tolist())
    return dict(loss=losses, path=path, time=t, every=every, final=f(p).item())


def main():
    out = {}
    for name, (f, start, lr, iters) in PROBLEMS.items():
        out[name] = dict(start=start, lr=lr, iters=iters, runs={"fg": [], "bp": []})
        for s in range(1):
            common.fix_random(s)
            out[name]["runs"]["fg"].append(descend(f, start, lr, iters, True))
            out[name]["runs"]["bp"].append(descend(f, start, lr, iters, False))
        print(name, [r["final"] for r in out[name]["runs"]["fg"]], out[name]["runs"]["bp"][0]["final"], flush=True)
        common.save("e02_testfns", out)


if __name__ == "__main__":
    main()
