"""Check the theory numerically: unbiasedness, exact variance, alignment, and AD vs finite differences."""
import math

import torch
import torch.nn.functional as F
from torch.func import jvp

from fg import common, core
from fg.common import DEV


def net(width):
    return torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(784, width), torch.nn.ReLU(), torch.nn.Linear(width, 10)
    ).to(DEV)


def samples(f, params, m, k=1, dist="normal"):
    with torch.no_grad():
        for _ in range(m):
            yield core.flatten(core.forward_grad(f, params, k=k, dist=dist)[1])


def stats(f, params, g, m, **kw):
    """Mean of E||g_hat - g||^2 / ||g||^2, mean cosine, and the relative error of the running mean at M = 1, 3, 10, ..."""
    mean, sq, cos, trace = torch.zeros_like(g), 0.0, 0.0, []
    for i, h in enumerate(samples(f, params, m, **kw), 1):
        mean += (h - mean) / i
        sq += ((h - g).pow(2).sum() / g.pow(2).sum()).item()
        cos += F.cosine_similarity(h, g, dim=0).item()
        if i in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000, 30000):
            trace.append([i, ((mean - g).norm() / g.norm()).item()])
    return dict(variance=sq / m, cosine=cos / m, trace=trace)


def directional_error():
    """Error of the directional derivative of Beale for FD, central FD, complex step, and AD."""
    def beale(x, y):
        return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2 + (2.625 - x + x * y**3) ** 2

    def exact_derivative(x, y, vx, vy):
        """By hand, in rational arithmetic, so the reference has no rounding error of its own."""
        from fractions import Fraction as Q

        x, y, vx, vy = map(Q, (x, y, vx, vy))
        total = Q(0)
        for c, p in ((Q(3, 2), 1), (Q(9, 4), 2), (Q(21, 8), 3)):
            r = c - x + x * y**p
            total += 2 * r * ((y**p - 1) * vx + x * p * y ** (p - 1) * vy)
        return float(total)

    x, y, vx, vy = 1.5, -0.1, 0.6, -0.8
    exact = exact_derivative(x, y, vx, vy)
    ad = jvp(lambda a, b: beale(a, b), (torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)),
             (torch.tensor(vx, dtype=torch.float64), torch.tensor(vy, dtype=torch.float64)))[1].item()
    rows = []
    for e in range(0, 33):
        h = 10.0 ** (-e)
        rows.append(dict(
            h=h,
            forward=abs((beale(x + h * vx, y + h * vy) - beale(x, y)) / h - exact),
            central=abs((beale(x + h * vx, y + h * vy) - beale(x - h * vx, y - h * vy)) / (2 * h) - exact),
            complex=abs(beale(complex(x, h * vx), complex(y, h * vy)).imag / h - exact),
        ))
    return dict(rows=rows, ad=abs(ad - exact), exact=exact)


def main():
    common.fix_random(0)
    (X, Y), _, _ = common.mnist()
    x, y = X[:64], Y[:64]
    out = dict(sizes=[], directional=directional_error())
    for width in (4, 16, 64, 256, 1024):
        m = net(width)
        p = tuple(m.parameters())
        n = sum(q.numel() for q in p)
        g = core.flatten(torch.autograd.grad(F.cross_entropy(m(x), y), list(p))).detach()
        f = core.functional(m, lambda o: F.cross_entropy(o, y), x)
        row = dict(width=width, n=n, predicted_cos=math.sqrt(2 / (math.pi * n)), runs={})
        for name, kw in (
            ("normal", dict(dist="normal")), ("rademacher", dict(dist="rademacher")),
            ("orthogonal8", dict(dist="orthogonal", k=8)), ("normal8", dict(dist="normal", k=8)),
        ):
            row["runs"][name] = stats(f, p, g, 3000 if n > 50000 else 30000, **kw)
        out["sizes"].append(row)
        print(row, flush=True)
    common.save("e01_verify", out)


if __name__ == "__main__":
    main()
