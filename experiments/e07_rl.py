"""REINFORCE on CartPole with no backward pass.

The surrogate loss on a batch of collected episodes is an ordinary differentiable function, so
one jvp replaces loss.backward(). ES is the black-box relative: it needs fresh episodes per direction,
so the comparison is by environment steps.
"""
import math

import torch
from torch.func import functional_call, jvp, vmap

from fg import common
from fg.common import DEV

ENVS, MAX_T, GAMMA = 64, 500, 0.99
ITERS, RUNS, EVAL = 200, 1, 5


def reset(n):
    return (torch.rand(n, 4, device=DEV) - 0.5) * 0.1


def physics(s, a):
    """Standard CartPole-v1 dynamics, batched."""
    x, dx, th, dth = s.unbind(-1)
    force = (a.float() * 2 - 1) * 10.0
    cos, sin = th.cos(), th.sin()
    tmp = (force + 0.05 * dth**2 * sin) / 1.1
    ddth = (9.8 * sin - cos * tmp) / (0.5 * (4 / 3 - 0.1 * cos**2 / 1.1))
    ddx = tmp - 0.05 * ddth * cos / 1.1
    s = torch.stack([x + 0.02 * dx, dx + 0.02 * ddx, th + 0.02 * dth, dth + 0.02 * ddth], -1)
    return s, (s[:, 0].abs() > 2.4) | (s[:, 2].abs() > 12 * math.pi / 180)


@torch.no_grad()
def rollout(logits, n=ENVS):
    """Returns states, actions, rewards-to-go (T x n) and alive mask."""
    s, alive = reset(n), torch.ones(n, dtype=torch.bool, device=DEV)
    S, A, M = [], [], []
    for _ in range(MAX_T):
        a = torch.distributions.Categorical(logits=logits(s)).sample()
        S.append(s)
        A.append(a)
        M.append(alive)
        s, done = physics(s, a)
        alive = alive & ~done
        if not alive.any():
            break
    S, A, M = torch.stack(S), torch.stack(A), torch.stack(M).float()
    G, ret = torch.zeros(n, device=DEV), []
    for t in range(len(M) - 1, -1, -1):
        G = M[t] + GAMMA * G
        ret.append(G)
    G = torch.stack(ret[::-1])
    w = M * (G - (G * M).sum(1, keepdim=True) / M.sum(1, keepdim=True).clamp_min(1))
    return S, A, w / (w.std() + 1e-8), M


def policy():
    return torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.Tanh(), torch.nn.Linear(32, 2)).to(DEV)


def surrogate(m, names, params, S, A, w, M):
    logp = functional_call(m, dict(zip(names, params)), (S,)).log_softmax(-1)
    return -(logp.gather(-1, A[..., None])[..., 0] * w).sum() / M.sum()


def run(method, k, lr, s):
    common.fix_random(s)
    m = policy()
    names = [n for n, _ in m.named_parameters()]
    params = list(m.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    log = dict(steps=[], ret=[])
    total = 0
    for i in range(1, ITERS + 1):
        if method == "es":
            # Antithetic ES. Each direction costs two fresh batches of episodes.
            sigma, ep = 0.1, ENVS // 8
            g = [torch.zeros_like(p) for p in params]
            for _ in range(k):
                v = [torch.randn_like(p) for p in params]
                score = 0.0
                for sign in (1, -1):
                    q = {n: p.detach() + sign * sigma * e for n, p, e in zip(names, params, v)}
                    _, _, _, M = rollout(lambda x: functional_call(m, q, (x,)), ep)
                    total += int(M.sum())
                    score = score + sign * M.sum(0).mean()
                g = [gi - score / (2 * sigma * k) * e for gi, e in zip(g, v)]
            for p, gi in zip(params, g):
                p.grad = gi
            opt.step()
        else:
            S, A, w, M = rollout(lambda x: m(x))
            total += int(M.sum())
            if method == "bp":
                opt.zero_grad(set_to_none=True)
                surrogate(m, names, params, S, A, w, M).backward()
            else:
                with torch.no_grad():
                    p = tuple(q.detach() for q in params)
                    vs = tuple(torch.randn(k, *q.shape, device=DEV) for q in p)
                    _, d = vmap(lambda v: jvp(lambda q: surrogate(m, names, q, S, A, w, M), (p,), (v,)))(vs)
                    for q, v in zip(params, vs):
                        q.grad = (d.view(-1, *[1] * (v.dim() - 1)) * v).mean(0)
            opt.step()
        if i % EVAL == 0:
            _, _, _, M = rollout(lambda x: m(x), 256)
            log["steps"].append(total)
            log["ret"].append(M.sum(0).mean().item())
    return log


CASES = [("bp", 0), ("fg", 1), ("fg", 8), ("fg", 32), ("fg", 128), ("es", 8)]


def main():
    out = common.load("e07_rl", {})
    for method, k in CASES:
        key = f"{method}{k or ''}"
        if key in out:
            continue
        grid = {}
        for lr in (3e-3, 1e-2, 3e-2):
            r = run(method, k, lr, 100)
            grid[lr] = sum(r["ret"][-4:]) / 4
        lr = max(grid, key=grid.get)
        out[key] = dict(lr=lr, grid=grid, runs=[run(method, k, lr, s) for s in range(RUNS)])
        common.save("e07_rl", out)
        print(key, lr, sum(r["ret"][-1] for r in out[key]["runs"]) / RUNS, flush=True)


if __name__ == "__main__":
    main()
