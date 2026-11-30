"""Weight-norm control: backprop with no noise, theta rescaled every step to the weight-norm trajectory of the
forward-gradient run (e03, mlp_2e-4, fg_jvp): norm growth imposed, noise removed. Same initial weights, data
stream and schedule as that run. Writes FG_RESULTS/f2_norm_first.json."""
import json
import math
import platform

import numpy as np
import torch

from experiments import e03_mnist as e03
from fg import common, core, models
from fg.common import DEV

def env():
    return dict(torch=torch.__version__, cuda=torch.version.cuda, python=platform.python_version(),
                gpu=torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu")


data = common.mnist()
(X, Y), (Xv, Yv), (Xt, Yt) = data
fg = json.loads(open("results/e03_mnist.json").read())["mlp_2e-4"]["fg_jvp"][0]
its, curve = np.array(fg["it"]), np.array(fg["norm"])
lr0, iters = 2e-4, 20000
common.fix_random(0)
model = models.mlp().to(DEV)
params = list(model.parameters())
n0 = core.flatten([p.detach() for p in params]).norm().item()
xs, ys = np.concatenate([[0], its]), np.concatenate([[n0], curve])
gen = common.batches(X, Y, e03.BATCH)
log = dict(it=[], val=[], acc=[], norm=[], target_final=float(curve[-1]))
for i in range(1, iters + 1):
    x, y = next(gen)
    lr = lr0 * math.exp(-i * e03.K_DECAY)
    model.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(model(x), y).backward()
    with torch.no_grad():
        for p in params:
            p.sub_(p.grad, alpha=lr)
        scale = float(np.interp(i, xs, ys)) / core.flatten([p for p in params]).norm()
        for p in params:
            p.mul_(scale)
    if i % e03.EVERY == 0:
        v, a = common.evaluate(model, Xv, Yv)
        log["it"].append(i)
        log["val"].append(v)
        log["acc"].append(a)
        log["norm"].append(core.flatten([p.detach() for p in params]).norm().item())
log["test_loss"], log["test_acc"] = common.evaluate(model, Xt, Yt)
common.save("f2_norm_first", dict(env=env(), bp_normforced=[log]))
print(f"acc {log['test_acc']:.4f} norm {log['norm'][-1]:.2f} target {curve[-1]:.2f}", flush=True)
