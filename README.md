# Where do forward gradients pay off?

A reproduction of *Gradients without Backpropagation* (Baydin et al., 2022, [arXiv:2202.08587](https://arxiv.org/abs/2202.08587)), plus four extensions of the method: policy gradients, adversarial attacks, optimisers with a curvature step size, and the choice of tangent directions.

The forward gradient is `g = (∇f·v) v` with `v ~ N(0, I)`. It is unbiased, never points uphill, and needs one forward-mode pass (a Jacobian-vector product, JVP) and no backward pass. Its variance grows with the number of weights.

## Main results

`analysis/make_numbers.py` computes every number below from the JSON files in `results/` (main runs) and `results_followup/` (follow-up runs). Results are from one run per configuration, and all methods in a comparison start from the same initial weights.

- The estimator behaves as the theory says. On networks of 3,190 to 814,090 weights, the measured variance is within 2.4% of the formula and the alignment with the true gradient within 0.9%.
- At the paper's settings (plain SGD, batch 64), the headline MNIST results reproduce:

  | Setting | Backprop (%) | Forward gradient (%) | Difference | Verdict |
  |---|---|---|---|---|
  | Logistic regression, lr 1e-4 | 85.8 | 84.4 | -1.4 | does not reproduce |
  | MLP, lr 2e-5 | 39.5 | 40.0 | +0.4 | reproduces (close) |
  | MLP, lr 2e-4 | 82.8 | 86.6 | +3.8 | reproduces |
  | CNN, lr 2e-4 | 77.0 | 84.1 | +7.0 | reproduces |

- A forward-gradient step costs about as much as a backprop step. Timed at batch sizes 64, 256 and 1024, it costs 0.83 to 1.97 backprop steps with `torch.func.jvp` and 0.85 to 1.42 with our dual-number engine; the paper reports 0.555 to 0.649 with its own engine. The ratio drops slightly below 1 for the CNN with both engines, and with the dual engine for logistic regression at batches 256 and 1024 and the MLP at batch 64. Our first timing harness synced the GPU with the host inside the forward-gradient update, which backprop never did; these numbers come from re-timing without that sync.
- At lr 2e-4 the per-step advantage comes from bigger weights rather than from the noise. The isotropic noise in the forward gradient doubles the weight norm on the MLP (54.3 vs 26.3 for backprop), and backprop with noise of the same size ends at about the same validation loss as forward gradient (0.57 vs 0.54; plain backprop 0.92). Two controls separate the norm from the noise. Backprop with no noise, rescaled every step to forward gradient's norm, reaches 89.1% test accuracy (forward gradient: 86.6%). Backprop with the noise, held at its own norm, falls to 76.5% (plain backprop: 82.8%).
- In the extensions, forward gradients beat the usual backward-free methods. REINFORCE on CartPole needs 0.75M environment steps with forward gradients and 1.29M with evolution strategies. At the same number of forward passes, a PGD attack built on forward gradients leaves 27.2% accuracy, against 53.8% for finite differences (SPSA).
- The curvature step size reaches 83.9% on the MLP, against 80.3% for tuned forward Adam. It uses one constant, alpha = 0.1, picked once from three values and never retuned per model. At a fixed budget of forward passes, one tangent per step beats 64 per step by 7.7 points.
- Forward gradients get harder to use as networks grow. Across an MNIST width sweep the best forward-gradient learning rate falls 33-fold while the network grows 364-fold. A small vision transformer reaches 27.6% on CIFAR-10 with forward gradients and 73.3% with backprop.

## Layout

| Path | What it is |
|---|---|
| `fg/core.py` | The estimator: `forward_grad` (K tangents; Gaussian, Rademacher or orthogonal), `guided_grad`, `curvature` (forward-over-forward `vᵀHv`) |
| `fg/dual.py` | A dual-number forward-mode engine for `nn.Sequential` (Linear, Conv2d, ReLU, MaxPool, Flatten) |
| `fg/models.py`, `fg/common.py` | The paper's three models; data, random state, timing |
| `experiments/e01` to `e04` | Reproduction: theory checks, test functions, MNIST, runtime and memory |
| `experiments/e05` to `e08` | Extensions: optimisers and an automatic step size, tangent directions, REINFORCE, adversarial attacks |
| `experiments/e09` to `e12`, `followup.py`, `normforced_first.py` | Why forward beats backprop per step, equal wall-clock comparison, learning-rate grids, larger models, re-timing and controls |
| `results/`, `results_followup/` | Raw results (JSON) of every run |
| `analysis/` | `make_numbers.py` (every reported number), `figures.py` |
| `tests/` | `test_core.py` (correctness), `smoke.py` (every experiment for a few steps on fake data) |

## Reproduce

```bash
pip install -r requirements.txt
PYTHONPATH=. pytest tests/test_core.py          # correctness
PYTHONPATH=. python tests/smoke.py              # every experiment, a few steps
PYTHONPATH=. python experiments/e03_mnist.py    # any experiment; results go to results/
python analysis/make_numbers.py                 # numbers -> build/
python analysis/figures.py                      # figures -> build/figs/
```

An interrupted experiment resumes from its JSON file. `FG_RESULTS=results_followup` changes the output folder, and `FG_DATA` sets where datasets are downloaded.

## Cite

See [`CITATION.cff`](CITATION.cff). The method is from Baydin, Pearlmutter, Syme, Wood and Torr (2022).

## Licence

MIT, see [`LICENSE`](LICENSE).
