"""From-scratch forward-mode AD for nn.Sequential nets (the approach of the paper, Section 6).

No autograd and no dual-tensor bookkeeping: each layer pushes (primal, tangent) by hand.
stack=True is the optimisation the paper names but did not implement: run primal and
tangent through the same convolution as one larger batch.
"""
import torch
import torch.nn.functional as F
from torch import nn


def _linear(m, x, dx, w, b):
    return F.linear(x, m.weight, m.bias), F.linear(dx, m.weight) + F.linear(x, w, b)


def _conv(m, x, dx, w, b, stack):
    pad, conv = m.padding, F.conv2d
    if stack:
        y, dy = conv(torch.cat([x, dx]), m.weight, None, padding=pad).chunk(2)
        return y + m.bias.view(1, -1, 1, 1), dy + conv(x, w, b, padding=pad)
    return conv(x, m.weight, m.bias, padding=pad), conv(dx, m.weight, padding=pad) + conv(x, w, b, padding=pad)


def _pool(x, dx):
    y, i = F.max_pool2d(x, 2, return_indices=True)
    return y, dx.flatten(2).gather(2, i.flatten(2)).view_as(y)


def forward(seq, x, v, stack=False):
    """Primal and tangent output of seq at x, for a tangent v of seq.parameters()."""
    v, dx = iter(v), torch.zeros_like(x)
    for m in seq:
        if isinstance(m, nn.Linear):
            x, dx = _linear(m, x, dx, next(v), next(v) if m.bias is not None else None)
        elif isinstance(m, nn.Conv2d):
            x, dx = _conv(m, x, dx, next(v), next(v), stack)
        elif isinstance(m, nn.ReLU):
            dx, x = dx * (x > 0), F.relu(x)
        elif isinstance(m, nn.MaxPool2d):
            x, dx = _pool(x, dx)
        elif isinstance(m, nn.Flatten):
            x, dx = x.flatten(1), dx.flatten(1)
        else:
            raise TypeError(m)
    return x, dx


def xent(logits, dlogits, y):
    """Cross-entropy and its directional derivative."""
    logp = F.log_softmax(logits, -1)
    return F.nll_loss(logp, y), ((logp.exp() * dlogits).sum(-1) - dlogits.gather(1, y[:, None])[:, 0]).mean()
