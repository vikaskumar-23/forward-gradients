"""Larger models: how the gap to backprop grows with size, and a new architecture.

A. Width sweep. MNIST MLPs of width 64 to 4096 (55k to 20M parameters), plain SGD, each method at its own
   tuned lr (the fair comparison Levi et al., TMLR 2026, ask for), plus the auto step with its fixed alpha = 0.1.
   Theory: forward gradient's best lr scales like 1/n, so its accuracy at fixed steps should fall with n.
B. A small Vision Transformer on CIFAR-10 with Adam, backprop vs forward gradient. Attention is written out
   by hand so that torch.func.jvp has forward rules for every op.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call, jvp

from experiments import e05_optimizers as e05
from fg import common, core, models
from fg.common import DEV, clock

WIDTHS = [64, 256, 1024, 4096]
GRIDS = dict(bp=[3e-3, 1e-2, 3e-2, 1e-1, 3e-1], fg=[1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3])
RUNS = 1


def widths(data, n_runs=RUNS, iters=10000):
    out = common.load("e12_scale", {})
    e05.ITERS = iters
    for w in WIDTHS:
        make = lambda: models.mlp(width=w)  # noqa: E731
        block = out.setdefault("width", {}).setdefault(str(w), {})
        block["n"] = sum(p.numel() for p in make().parameters())
        for mode, opt in (("bp", "sgd"), ("fg", "sgd"), ("fg", "auto")):
            key = f"{mode}_{opt}"
            res = block.setdefault(key, dict(grid={}, runs=[]))
            for lr in [0.1] if opt == "auto" else GRIDS[mode]:
                if str(lr) not in res["grid"]:
                    r = e05.run(make, mode, opt, lr, 100, data)
                    res["grid"][str(lr)] = min(r["val"])
                    common.save("e12_scale", out)
            res["best_lr"] = min(res["grid"], key=res["grid"].get)
            while len(res["runs"]) < n_runs:
                res["runs"].append(e05.run(make, mode, opt, float(res["best_lr"]), len(res["runs"]), data))
                common.save("e12_scale", out)
            print("width", w, key, res["best_lr"], [r["test_acc"] for r in res["runs"]], flush=True)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = (q @ k.transpose(-1, -2) / (d // self.h) ** 0.5).softmax(-1)
        x = x + self.proj((a @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    """Patch 4, width 192, depth 6, 3 heads: about 2.7M parameters."""

    def __init__(self, d=192, depth=6, heads=3, patch=4):
        super().__init__()
        self.embed = nn.Conv2d(3, d, patch, patch)
        self.pos = nn.Parameter(torch.zeros(1, (32 // patch) ** 2, d))
        self.blocks = nn.Sequential(*[Block(d, heads) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 10)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        return self.head(self.norm(self.blocks(x)).mean(1))


VIT_GRID = [1e-4, 3e-4, 1e-3]
EPOCHS, BATCH = 20, 128


def vit_run(method, lr, s, data, epochs=EPOCHS):
    (X, Y), (Xv, Yv), (Xt, Yt) = data
    common.fix_random(s)
    m = ViT().to(DEV)
    names = [n for n, _ in m.named_parameters()]
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    log = dict(epoch=[], acc=[], time=[])
    elapsed, steps = 0.0, len(X) // BATCH
    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(X), device=DEV)
        mark = clock()
        for i in range(steps):
            idx = perm[i * BATCH:(i + 1) * BATCH]
            x, y = X[idx], Y[idx]
            # Light augmentation: flip half of the batches horizontally.
            if torch.rand(()) < 0.5:
                x = x.flip(3)
            if method == "bp":
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(m(x), y).backward()
            else:
                with torch.no_grad():
                    p = tuple(m.parameters())
                    f = lambda q: F.cross_entropy(functional_call(m, dict(zip(names, q)), (x,)), y)  # noqa: E731
                    v = core.tangent(p)
                    _, d = jvp(f, (p,), (v,))
                    core.set_grads(m, [d * vi for vi in v])
            opt.step()
        elapsed += clock() - mark
        if not all(torch.isfinite(q).all() for q in m.parameters()):
            return dict(diverged=True, acc=[0.0], test_acc=0.0)
        _, a = common.evaluate(m, Xv, Yv)
        log["epoch"].append(ep)
        log["acc"].append(a)
        log["time"].append(elapsed)
    log["test_loss"], log["test_acc"] = common.evaluate(m, Xt, Yt)
    return log


def vit(data, n_runs=RUNS, epochs=EPOCHS):
    out = common.load("e12_scale", {})
    for method in ("bp", "fg"):
        res = out.setdefault("vit", {}).setdefault(method, dict(grid={}, runs=[]))
        for lr in VIT_GRID:
            if str(lr) not in res["grid"]:
                res["grid"][str(lr)] = max(vit_run(method, lr, 100, data, epochs)["acc"])
                common.save("e12_scale", out)
        res["best_lr"] = max(res["grid"], key=res["grid"].get)
        while len(res["runs"]) < n_runs:
            res["runs"].append(vit_run(method, float(res["best_lr"]), len(res["runs"]), data, epochs))
            common.save("e12_scale", out)
        print("vit", method, res["best_lr"], [r["test_acc"] for r in res["runs"]], flush=True)
    out["vit"]["n"] = sum(p.numel() for p in ViT().parameters())
    common.save("e12_scale", out)


def main():
    widths(common.mnist())
    vit(common.cifar10())


if __name__ == "__main__":
    main()
