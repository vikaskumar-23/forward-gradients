"""Data, random state and result files shared by the experiments."""
import json
import os
import time
from pathlib import Path

import torch

RESULTS = Path(os.environ.get("FG_RESULTS", "results"))
DATA = os.environ.get("FG_DATA", "data")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fix_random(s):
    """Fix PyTorch's random state, so a run is reproducible."""
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def clock():
    """perf_counter that first waits for the GPU, so timings are real."""
    if DEV.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def peak_mem(reset=False):
    if DEV.type != "cuda":
        return 0
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return torch.cuda.max_memory_allocated()


def save(name, obj):
    RESULTS.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS / f"{name}.json.tmp"
    tmp.write_text(json.dumps(obj))
    tmp.replace(RESULTS / f"{name}.json")


def load(name, default=None):
    p = RESULTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else default


def mnist():
    """((train), (val), (test)) on DEV, split 50k/10k/10k. In memory, so no loader pollutes timings."""
    from torchvision.datasets import MNIST

    tr, te = MNIST(DATA, train=True, download=True), MNIST(DATA, train=False, download=True)

    def norm(d):
        return ((d.data.float()[:, None] / 255 - 0.1307) / 0.3081).to(DEV)

    X, Y, Xt, Yt = norm(tr), tr.targets.to(DEV), norm(te), te.targets.to(DEV)
    p = torch.randperm(60000, generator=torch.Generator().manual_seed(0)).to(DEV)
    return (X[p[:50000]], Y[p[:50000]]), (X[p[50000:]], Y[p[50000:]]), (Xt, Yt)


def cifar10():
    """((train), (val), (test)) on DEV, split 45k/5k/10k."""
    from torchvision.datasets import CIFAR10

    tr, te = CIFAR10(DATA, train=True, download=True), CIFAR10(DATA, train=False, download=True)
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=DEV).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=DEV).view(1, 3, 1, 1)

    def norm(d):
        return (torch.tensor(d.data, device=DEV).permute(0, 3, 1, 2).float() / 255 - mean) / std

    X, Y, Xt, Yt = norm(tr), torch.tensor(tr.targets, device=DEV), norm(te), torch.tensor(te.targets, device=DEV)
    p = torch.randperm(50000, generator=torch.Generator().manual_seed(0)).to(DEV)
    return (X[p[:45000]], Y[p[:45000]]), (X[p[45000:]], Y[p[45000:]]), (Xt, Yt)


def batches(X, Y, bs):
    """Endless shuffled minibatches, dropping the last partial batch of each epoch."""
    while True:
        p = torch.randperm(len(X), device=X.device)
        for i in range(0, len(X) - bs + 1, bs):
            j = p[i : i + bs]
            yield X[j], Y[j]


@torch.no_grad()
def evaluate(model, X, Y, bs=1000):
    """(mean cross-entropy, accuracy)."""
    loss, hit = 0.0, 0.0
    for i in range(0, len(X), bs):
        o = model(X[i : i + bs])
        loss += torch.nn.functional.cross_entropy(o, Y[i : i + bs], reduction="sum").item()
        hit += (o.argmax(-1) == Y[i : i + bs]).sum().item()
    return loss / len(X), hit / len(X)
