"""The forward gradient estimator (Baydin et al. 2022) and its variants.

g(theta) = (grad f(theta) . v) v,  v ~ p(v) with independent, zero-mean, unit-variance entries.
Callers wrap training in no_grad: no autograd graph, no backward pass.
"""
import math

import torch
from torch.func import functional_call, jvp


def tangent(params, dist="normal"):
    """One random direction with the same structure as params."""
    if dist == "normal":
        return tuple(torch.randn_like(p) for p in params)
    if dist == "rademacher":
        return tuple(torch.randint_like(p, 0, 2) * 2 - 1 for p in params)
    raise ValueError(dist)


def flatten(ts):
    return torch.cat([t.reshape(-1) for t in ts])


def unflatten(x, like):
    out, i = [], 0
    for t in like:
        out.append(x[i : i + t.numel()].view_as(t))
        i += t.numel()
    return tuple(out)


def orthogonal_tangents(params, k):
    """k orthogonal directions scaled by sqrt(n), so E[v v^T] = I still holds."""
    n = sum(p.numel() for p in params)
    q, _ = torch.linalg.qr(torch.randn(n, k, device=params[0].device, dtype=params[0].dtype))
    return [unflatten(q[:, i] * math.sqrt(n), params) for i in range(k)]


def forward_grad(f, params, k=1, dist="normal", vs=None):
    """Return (f(params), g), g averaged over k tangents: k forward runs, no backward run."""
    if vs is None:
        vs = orthogonal_tangents(params, k) if dist == "orthogonal" else [tangent(params, dist) for _ in range(k)]
    g = None
    for v in vs:
        loss, d = jvp(f, (params,), (v,))
        g = [d * vi for vi in v] if g is None else [gi + d * vi for gi, vi in zip(g, v)]
    if len(vs) > 1:
        g = [gi / len(vs) for gi in g]
    return loss, g


def guided_grad(f, params, guide):
    """Unbiased control variate: measure the guide direction exactly, sample only its complement.

    g = (grad . u) u + (grad . w) w, with u = guide / |guide| and w = v - (v . u) u.
    Two forward runs. E[g] = grad and the variance scales with the part of grad outside u.
    """
    u = flatten(guide)
    u = u / u.norm().clamp_min(1e-12)
    v = flatten(tangent(params))
    w = v - (v @ u) * u
    ut, wt = unflatten(u, params), unflatten(w, params)
    _, du = jvp(f, (params,), (ut,))
    loss, dw = jvp(f, (params,), (wt,))
    return loss, [du * a + dw * b for a, b in zip(ut, wt)]


def curvature(f, params, v):
    """(directional derivative, v^T H v), by nesting forward mode twice."""
    return jvp(lambda p: jvp(f, (p,), (v,))[1], (params,), (v,))


def functional(model, loss, *inputs):
    """Turn a model plus a loss on its output into a pure function of the parameter tuple."""
    names = [n for n, _ in model.named_parameters()]
    return lambda params: loss(functional_call(model, dict(zip(names, params)), inputs))


def set_grads(model, g):
    for p, gi in zip(model.parameters(), g):
        p.grad = gi
