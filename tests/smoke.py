"""Every experiment for a few iterations on fake data. Catches crashes, not science. Run: python tests/smoke.py"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ["FG_RESULTS"] = tempfile.mkdtemp()
import torch

from fg import common, models

DEV = common.DEV


def fake(shape, n=2000):
    x, y = torch.randn(n, *shape, device=DEV), torch.randint(0, 10, (n,), device=DEV)
    return (x, y), (x[:200], y[:200]), (x[:200], y[:200])


common.mnist = lambda: fake((1, 28, 28))
common.cifar10 = lambda: fake((3, 32, 32))
from experiments import e01_verify, e02_testfns, e03_mnist, e04_runtime, e05_optimizers, e06_directions, e07_rl, e08_attack, e09_noise

data = common.mnist()
print(e01_verify.directional_error()["ad"])
e02_testfns.descend(e02_testfns.beale, (1.0, -0.4), 0.01, 20, True)
for method in e03_mnist.METHODS:
    e03_mnist.EVERY = 5
    print(method, e03_mnist.run(models.cnn, 2e-4, 10, method, 0, data)["val"])
e04_runtime.ITERS, e04_runtime.WARM, e04_runtime.REPEATS = 2, 1, 1
print(e04_runtime.measure(models.cnn, DEV, ("bp", "jvp", "dual", "stack"))["times"])
e05_optimizers.ITERS, e05_optimizers.EVERY = 10, 5
for mode, opt in (("bp", "adam"), ("fg", "adam"), ("fg", "auto")):
    print(mode, opt, e05_optimizers.run(models.mlp, mode, opt, 1e-3, 0, data)["val"])
e06_directions.BUDGET = 8
for d, k in (("normal", 2), ("rademacher", 2), ("orthogonal", 2), ("guided", 2)):
    print(d, e06_directions.run(d, k, 1e-3, 0, data)["cos"])
e07_rl.ITERS, e07_rl.MAX_T, e07_rl.EVAL = 3, 30, 1
for method, k in e07_rl.CASES:
    print(method, k, e07_rl.run(method, k or 2, 1e-3, 0)["ret"])
m = e08_attack.Pixels(models.cnn().to(DEV)).eval().requires_grad_(False)
x, y = data[0][0][:8].clamp(0, 1), data[0][1][:8]
e08_attack.STEPS = 2
with torch.no_grad():
    for g in (e08_attack.grad_bp, e08_attack.grad_fg, e08_attack.grad_spsa):
        print(g.__name__, e08_attack.robust_acc(m, e08_attack.pgd, g, 2, x, y), e08_attack.robust_acc(m, e08_attack.fgsm, g, 2, x, y))
e09_noise.main(data, {k: (m, lr, 20, sc) for k, (m, lr, _, sc) in e09_noise.SETTINGS.items()}, n_runs=1)
from experiments import e03_mnist as _e03
_e03.INPLACE = True
for method in _e03.METHODS:
    print("inplace", method, _e03.run(models.mlp, 2e-4, 10, method, 0, data)["val"])
_e03.INPLACE = False
from experiments import e10_walltime, e11_grids, e12_scale
e10_walltime.ITERS = dict(adam=10, auto=10)
e05_optimizers.WARM = 2
e10_walltime.main(data, n_runs=1)
e12_scale.WIDTHS, e12_scale.GRIDS = [16], dict(bp=[1e-2], fg=[1e-4])
e12_scale.widths(data, n_runs=1, iters=10)
e12_scale.VIT_GRID = [1e-3]
cif = common.cifar10()
e12_scale.vit((cif[0], cif[1], cif[2]), n_runs=1, epochs=1)
e11_grids.E06_EXTRA, e11_grids.E07_EXTRA = [3e-5], [1e-1]
e06_directions.RUNS, e07_rl.RUNS = 1, 1
common.save("e06_directions", {"normal_1": {"grid": {"0.0001": 9.0, "0.0003": 9.5}, "best_lr": "0.0001", "runs": []}})
common.save("e07_rl", {"fg1": {"lr": 0.03, "grid": {"0.003": 1.0, "0.03": 2.0}, "runs": []}})
e11_grids.main(data)
print("SMOKE OK")
