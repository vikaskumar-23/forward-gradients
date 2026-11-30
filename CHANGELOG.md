# Release notes

## v1.0.0 (2026-11-26)

First public release.

- Forward-gradient estimator (`fg/core.py`) with Gaussian, Rademacher and orthogonal tangents, a guided variant and a forward-over-forward curvature estimate, plus a dual-number forward-mode engine (`fg/dual.py`).
- Reproduction of the MNIST, test-function and runtime experiments of Baydin et al. (2022) on two GPUs, with the raw result of every run.
- Extensions to optimisers with an automatic step size, tangent directions, REINFORCE and adversarial attacks, and a width sweep and vision transformer for larger models.
- Controls for why forward gradients beat backprop per step at small learning rates: noise-injected and larger-initialisation backprop, and backprop with the weight norm imposed without noise or held fixed with noise.
- Follow-up runs (`experiments/followup.py`): re-timing without the host sync at three batch sizes, a weight-norm control, and learning-rate grids extended where the best value sat on an edge.
- `analysis/make_numbers.py` regenerates every reported number from the result files.
