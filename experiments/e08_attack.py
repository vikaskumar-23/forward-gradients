"""White-box adversarial attacks (FGSM, PGD) without a backward pass.

The gradient is taken w.r.t. the input, and a batched input tangent returns one directional
derivative per image, so one jvp yields a separate forward gradient for every image in the batch.
SPSA is the finite-difference relative, at equal query count.
"""
import torch
import torch.nn.functional as F
from torch.func import jvp

from fg import common, models
from fg.common import DEV

EPS, STEPS, ALPHA = 0.3, 40, 0.01
MEAN, STD = 0.1307, 0.3081
BS = 500


class Pixels(torch.nn.Module):
    """Model that takes images in [0, 1], so epsilon means what it means in the attack literature."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m((x - MEAN) / STD)


def train(s, data):
    (X, Y), _, _ = data
    common.fix_random(s)
    m = models.cnn().to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    gen = common.batches(X, Y, 128)
    for _ in range(1500):
        x, y = next(gen)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(x), y).backward()
        opt.step()
    return Pixels(m).eval().requires_grad_(False)


def per_sample(m, y):
    return lambda z: F.cross_entropy(m(z), y, reduction="none")


def grad_bp(m, x, y, k):
    x = x.detach().requires_grad_()
    with torch.enable_grad():
        return torch.autograd.grad(per_sample(m, y)(x).sum(), x)[0]


def grad_fg(m, x, y, k):
    g = torch.zeros_like(x)
    for _ in range(k):
        v = torch.randn_like(x)
        _, d = jvp(per_sample(m, y), (x,), (v,))
        g += d.view(-1, 1, 1, 1) * v
    return g


def grad_spsa(m, x, y, k, delta=0.01):
    """Two loss evaluations per direction, so k//2 directions for k queries."""
    g, f = torch.zeros_like(x), per_sample(m, y)
    for _ in range(max(1, k // 2)):
        v = torch.randint_like(x, 0, 2) * 2 - 1
        g += ((f(x + delta * v) - f(x - delta * v)) / (2 * delta)).view(-1, 1, 1, 1) * v
    return g


def fgsm(m, x, y, grad, k):
    return (x + EPS * grad(m, x, y, k).sign()).clamp(0, 1)


def pgd(m, x, y, grad, k):
    z = (x + torch.empty_like(x).uniform_(-EPS, EPS)).clamp(0, 1)
    for _ in range(STEPS):
        z = z + ALPHA * grad(m, z, y, k).sign()
        z = torch.min(torch.max(z, x - EPS), x + EPS).clamp(0, 1)
    return z


@torch.no_grad()
def robust_acc(m, attack, grad, k, X, Y):
    hit = 0
    for i in range(0, len(X), BS):
        x, y = X[i : i + BS], Y[i : i + BS]
        hit += (m(attack(m, x, y, grad, k)).argmax(-1) == y).sum().item()
    return hit / len(X)


def main():
    data = common.mnist()
    Xt, Yt = data[2]
    X, Y = Xt * STD + MEAN, Yt
    out = common.load("e08_attack", dict(runs=[]))
    for s in range(len(out["runs"]), 1):
        m = train(s, data)
        row = dict(clean=robust_acc(m, lambda m, x, y, g, k: x, None, 0, X, Y))
        row["noise"] = robust_acc(m, lambda m, x, y, g, k: (x + EPS * torch.randn_like(x).sign()).clamp(0, 1), None, 0, X, Y)
        row["bp"] = dict(fgsm=robust_acc(m, fgsm, grad_bp, 0, X, Y), pgd=robust_acc(m, pgd, grad_bp, 0, X, Y))
        row["fg"], row["spsa"] = {}, {}
        for k in (1, 4, 16, 64, 256, 1024):
            row["fg"][k] = dict(fgsm=robust_acc(m, fgsm, grad_fg, k, X, Y))
            row["spsa"][k] = dict(fgsm=robust_acc(m, fgsm, grad_spsa, k, X, Y))
            if k <= 64:  # PGD costs 40 k forward passes
                row["fg"][k]["pgd"] = robust_acc(m, pgd, grad_fg, k, X, Y)
                row["spsa"][k]["pgd"] = robust_acc(m, pgd, grad_spsa, k, X, Y)
            print(s, k, row["fg"][k], row["spsa"][k], flush=True)
        out["runs"].append(row)
        common.save("e08_attack", out)
        print(row, flush=True)


if __name__ == "__main__":
    main()
