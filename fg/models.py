"""The three MNIST architectures of the paper, as nn.Sequential so fg.dual can walk them."""
from torch import nn


def logreg():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 10))


def mlp(layers=3, width=1024, bias=True):
    """layers counts Linear layers. Section 5.4 of the paper is layers=3; Section 5.6 uses bias=False."""
    mods, d = [nn.Flatten()], 784
    for _ in range(layers - 1):
        mods += [nn.Linear(d, width, bias=bias), nn.ReLU()]
        d = width
    return nn.Sequential(*mods, nn.Linear(d, 10, bias=bias))


def cnn():
    def c(i, o):
        return nn.Conv2d(i, o, 3, padding=1)

    return nn.Sequential(
        c(1, 64), nn.ReLU(), c(64, 64), nn.ReLU(), nn.MaxPool2d(2),
        c(64, 64), nn.ReLU(), c(64, 64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(3136, 1024), nn.ReLU(), nn.Linear(1024, 10),
    )
