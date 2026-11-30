"""Why does forward gradient beat backprop per iteration at small learning rates (e03)?

g = (grad . v) v has noise of covariance |grad|^2 I + grad grad^T around grad. Hypothesis: the isotropic
part inflates the weights, and that speeds up learning, rather than anything specific to forward mode.
  bp_noise   backprop plus isotropic noise of the same size: should match forward gradient if noise alone explains it
  bp_scale   backprop from weights scaled up to forward gradient's final norm, no noise: tests larger weights alone
Baselines bp and fg_jvp come from e03, same initial weights. pred is |theta_0|^2 + sum lr^2 n |grad|^2.
Settings: the MLP at 2e-4 (the main case), the CNN at 2e-4, and the MLP at 2e-5, where the noise is 100x
smaller, so the hypothesis predicts no gap (e03 shows none).
"""
import math

import torch

from experiments import e03_mnist as e03
from fg import common, core, models

# name: (model, lr, iterations, weight scale for bp_scale or None). Scales match e03's final |theta| ratio fg/bp.
SETTINGS = {
    "mlp_2e-4": (models.mlp, 2e-4, 20000, 2.0),
    "cnn_2e-4": (models.cnn, 2e-4, 40000, 1.3),
    "mlp_2e-5": (models.mlp, 2e-5, 20000, None),
}
RUNS = 1
pred = []


def step_noise(model, x, y):
    loss = e03.step_bp(model, x, y)
    ps = list(model.parameters())
    norm = core.flatten([p.grad for p in ps]).norm()
    pred.append((norm**2).item())
    with torch.no_grad():
        for p in ps:
            p.grad.add_(torch.randn_like(p), alpha=norm.item())
    return loss


e03.STEP["bp_noise"] = step_noise


def scaled(make, k):
    def f():
        m = make()
        with torch.no_grad():
            for p in m.parameters():
                p.mul_(k)
        return m

    return f


def main(data=None, settings=SETTINGS, n_runs=RUNS):
    data = data or common.mnist()
    out = common.load("e09_noise", {})
    # Older results stored the MLP 2e-4 runs at the top level; keep reading them.
    if "bp_noise" in out:
        out = {"mlp_2e-4": {"bp_noise": out.pop("bp_noise"), "bp_scale": out.pop("bp_scale2")}, **out}
    for name, (make, lr, iters, k) in settings.items():
        cases = [("bp_noise", make, "bp_noise")] + ([("bp_scale", scaled(make, k), "bp")] if k else [])
        for case, mk, method in cases:
            runs = out.setdefault(name, {}).setdefault(case, [])
            for s in range(len(runs), n_runs):
                pred.clear()
                r = e03.run(mk, lr, iters, method, s, data)
                if pred:
                    common.fix_random(s)
                    m = make()
                    n = sum(p.numel() for p in m.parameters())
                    r["pred"] = core.flatten([p.detach() for p in m.parameters()]).norm().item() ** 2 + sum(
                        (lr * math.exp(-(i + 1) * e03.K_DECAY)) ** 2 * n * g for i, g in enumerate(pred))
                runs.append(r)
                print(name, case, s, f"val {r['val'][-1]:.4f} acc {r['test_acc']:.4f} norm {r['norm'][-1]:.2f}", r.get("pred"), flush=True)
                common.save("e09_noise", out)


if __name__ == "__main__":
    main()
