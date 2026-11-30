"""Fails if any estimator stops matching exact backprop. Run: python tests/test_core.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import torch
import torch.nn.functional as F
from torch.func import jvp

from fg import common, core, dual, models


def batch():
    common.fix_random(0)
    return torch.randn(8, 1, 28, 28), torch.randint(0, 10, (8,))


def true_grad(m, x, y):
    return core.flatten(torch.autograd.grad(F.cross_entropy(m(x), y), list(m.parameters())))


def small_net():
    """n = 91, so 30000 samples give an expected cosine of 1 / sqrt(1 + (n + 1) / 30000) = 0.998."""
    return torch.nn.Sequential(
        torch.nn.AvgPool2d(7), torch.nn.Flatten(), torch.nn.Linear(16, 3), torch.nn.ReLU(), torch.nn.Linear(3, 10)
    )


def test_dual_engine_matches_jvp():
    x, y = batch()
    for m in (models.logreg(), models.mlp(), models.cnn()):
        p = tuple(m.parameters())
        v = core.tangent(p)
        l0, d0 = jvp(core.functional(m, lambda o: F.cross_entropy(o, y), x), (p,), (v,))
        for stack in (False, True):
            with torch.no_grad():
                l1, d1 = dual.xent(*dual.forward(m, x, v, stack), y)
            assert abs(l0 - l1) < 1e-5 and abs(d0 - d1) < 1e-3 * max(1, abs(d0)), (d0, d1)


def test_directional_derivative_matches_backprop():
    x, y = batch()
    m = models.mlp(3, 64)
    p = tuple(m.parameters())
    v = core.tangent(p)
    _, d = jvp(core.functional(m, lambda o: F.cross_entropy(o, y), x), (p,), (v,))
    assert abs(d - true_grad(m, x, y) @ core.flatten(v)) < 1e-4


def test_estimators_are_unbiased():
    x, y = batch()
    m = small_net()
    p, g = tuple(m.parameters()), true_grad(m, x, y)
    f = core.functional(m, lambda o: F.cross_entropy(o, y), x)
    with torch.no_grad():
        for kw, m_ in ((dict(dist="normal"), 30000), (dict(dist="rademacher"), 30000), (dict(dist="orthogonal", k=8), 3000)):
            est = sum(core.flatten(core.forward_grad(f, p, **kw)[1]) for _ in range(m_)) / m_
            assert F.cosine_similarity(est, g, dim=0) > 0.99, kw


def test_guided_is_unbiased_and_exact_when_guide_is_the_gradient():
    x, y = batch()
    m = small_net()
    p, g = tuple(m.parameters()), true_grad(m, x, y)
    f = core.functional(m, lambda o: F.cross_entropy(o, y), x)
    with torch.no_grad():
        exact = core.flatten(core.guided_grad(f, p, core.unflatten(g, p))[1])
        guide = core.tangent(p)
        est = sum(core.flatten(core.guided_grad(f, p, guide)[1]) for _ in range(15000)) / 15000
    assert (exact - g).norm() < 1e-3 * g.norm()
    assert F.cosine_similarity(est, g, dim=0) > 0.99


def test_full_orthogonal_basis_is_exact():
    x, y = batch()
    m = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(784, 3))
    x, y = x[:2], y[:2] % 3
    p = tuple(m.parameters())
    n = sum(q.numel() for q in p)
    f = core.functional(m, lambda o: F.cross_entropy(o, y), x)
    with torch.no_grad():
        est = core.flatten(core.forward_grad(f, p, k=n, dist="orthogonal")[1])
    assert (est - true_grad(m, x, y)).norm() < 1e-3


def test_curvature_matches_hvp():
    x, y = batch()
    m = models.mlp(2, 32)
    p = tuple(m.parameters())
    v = core.tangent(p)
    f = core.functional(m, lambda o: F.cross_entropy(o, y), x)
    _, c = core.curvature(f, p, v)
    hv = torch.autograd.functional.hvp(lambda *q: f(q), p, v)[1]
    assert abs(c - core.flatten(hv) @ core.flatten(v)) < 1e-2 * max(1, abs(c)), (c,)


def test_detach_blocks_tangent():
    from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual

    with dual_level():
        assert unpack_dual(make_dual(torch.ones(2), torch.ones(2)).detach()).tangent is None


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
