"""Build every figure for the report and slides from the result files (PDF + PNG). No training happens here.

The reported numbers are computed in make_numbers.py.

Each method keeps one colour in every figure: backprop is always slot 1, forward gradient always slot 2.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R, A, FIG = ROOT / "results", ROOT / "results_followup", ROOT / "build" / "figs"
# REPORT=1 draws the same figures for the narrow sn-jnl text block (12.3 cm): canvases shrink, fonts stay in
# points, so text prints at about 8 pt instead of 5 pt. The slides use the default (wide) set.
SCALE = 0.6 if __import__("os").environ.get("REPORT") == "1" else 1.0
if SCALE != 1.0:
    FIG = ROOT / "build" / "figs_report"
    _subplots = plt.subplots

    def _report_subplots(*a, figsize=(6.4, 4.8), **k):
        """Three panels in a row become a 2x2 grid (fourth cell removed); everything else just shrinks."""
        if a[:2] == (1, 3):
            fig, axs = _subplots(2, 2, figsize=(figsize[0] * SCALE, figsize[1] * SCALE * 2.4), **k)
            axs = axs.flatten()
            axs[3].remove()
            return fig, axs[:3]
        return _subplots(*a, figsize=(figsize[0] * SCALE, figsize[1] * SCALE * 1.25), **k)

    plt.subplots = _report_subplots
    _flegend = matplotlib.figure.Figure.legend
    matplotlib.figure.Figure.legend = lambda self, *a, ncol=1, **k: _flegend(self, *a, ncol=min(ncol, 2), **k)
FIG.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
BP, FG = BLUE, ORANGE
plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 9.5, "figure.constrained_layout.use": True,
})
if SCALE != 1.0:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "lines.linewidth": 1.6})


def load(name, root=R):
    """Main runs are in results/; follow-up runs are in results_followup/."""
    p = root / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def out(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


def band(ax, x, ys, color, label=None, ls="-", log=False):
    """Mean line with a one-standard-deviation band across runs (geometric on log axes, NaN runs skipped)."""
    ys = np.array(ys, float)
    ys = ys[np.isfinite(ys).all(1)]
    if log:
        ys = np.log(ys)
    m, s = ys.mean(0), ys.std(0)
    lo, mid, hi = (np.exp(m - s), np.exp(m), np.exp(m + s)) if log else (m - s, m, m + s)
    ax.plot(x, mid, color=color, label=label, ls=ls)
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)


def fig_samples():
    """Paper Figure 1, from the analytic Beale gradient."""
    def beale(x, y):
        return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2 + (2.625 - x + x * y**3) ** 2

    def grad(x, y):
        a, b, c = 1.5 - x + x * y, 2.25 - x + x * y**2, 2.625 - x + x * y**3
        return np.array([2 * a * (y - 1) + 2 * b * (y**2 - 1) + 2 * c * (y**3 - 1),
                         2 * a * x + 4 * b * x * y + 6 * c * x * y**2])

    p, g = np.array([1.5, -0.1]), grad(1.5, -0.1)
    rng = np.random.default_rng(3)
    vs = rng.standard_normal((5, 2))
    gs = np.array([(g @ v) * v for v in vs])
    scale = 0.18
    X, Y = np.meshgrid(np.linspace(-4.5, 4.5, 300), np.linspace(-4.5, 4.5, 300))
    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    ax.contour(X, Y, np.log1p(beale(X, Y)), levels=18, colors=GRID, linewidths=0.8)
    ax.grid(False)

    def arrow(d, color, label=None, w=0.012):
        ax.quiver(*p, *(d * scale), color=color, angles="xy", scale_units="xy", scale=1, width=w, label=label, zorder=3)

    for i, v in enumerate(vs):
        ax.quiver(*p, *v, color=YELLOW, angles="xy", scale_units="xy", scale=1, width=0.006, zorder=2,
                  label=r"directions $v_k$" if i == 0 else None)
    for i, h in enumerate(gs):
        arrow(h, FG, r"forward gradients $(\nabla f\cdot v_k)\,v_k$" if i == 0 else None, 0.008)
    arrow(gs.mean(0), AQUA, "mean of the five")
    arrow(g, BP, r"true gradient $\nabla f$")
    ax.plot(3, 0.5, "*", color=INK, ms=11, label="minimum")
    ax.set(xlim=(-4.5, 4.5), ylim=(-4.5, 4.5), xlabel="x", ylabel="y", aspect="equal")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    out(fig, "samples")


def fig_concept():
    """Two illustrations on f(x, y) = (x^2 + 5 y^2) / 2, computed exactly (no training): the cloud of forward
    gradients at one point, and backprop's path against a forward-gradient path with the same step size."""
    H = np.array([1.0, 5.0])
    f = lambda q: 0.5 * (H * q**2).sum(-1)  # noqa: E731
    rng = np.random.default_rng(7)

    # 1. Many forward gradients at one point: noisy one by one, their mean is the true gradient, none goes uphill.
    p = np.array([-1.0, 0.45])
    g = H * p
    vs = rng.standard_normal((400, 2))
    gs = (vs @ g)[:, None] * vs
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    t = np.linspace(-14, 14, 2)
    nrm = np.array([-g[1], g[0]]) / np.linalg.norm(g)
    side = -g / np.linalg.norm(g) * 30
    ax.fill([t[0] * nrm[0], t[1] * nrm[0], t[1] * nrm[0] + side[0], t[0] * nrm[0] + side[0]],
            [t[0] * nrm[1], t[1] * nrm[1], t[1] * nrm[1] + side[1], t[0] * nrm[1] + side[1]], color=GRID, alpha=0.6, lw=0)
    ax.text(0.6, -3.6, "uphill side:\nno sample lands here", fontsize=9, color=MUTED)
    ax.scatter(gs[:, 0], gs[:, 1], s=9, color=FG, alpha=0.45, lw=0, label=r"400 forward gradients $g=(\nabla f\cdot v)\,v$")
    ax.annotate("", g, (0, 0), arrowprops=dict(arrowstyle="-|>", color=BP, lw=2.4, mutation_scale=16))
    ax.annotate("", gs.mean(0), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4, ls="--", mutation_scale=12))
    ax.plot([], [], color=BP, lw=2.4, label=r"true gradient $\nabla f$ (backprop)")
    ax.plot([], [], color=INK, lw=1.4, ls="--", label="mean of the 400 samples")
    ax.set(xlim=(-5, 5), ylim=(-5, 5), aspect="equal", xlabel="$g_1$", ylabel="$g_2$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
    out(fig, "concept_cloud")

    # 2. Descent from the same start with the same step size: smooth (backprop) against noisy (forward gradient).
    start, lr, steps = np.array([-4.0, 1.8]), 0.06, 120
    paths = {}
    for name in ("bp", "fg"):
        q, path = start.copy(), [start.copy()]
        for _ in range(steps):
            g = H * q
            if name == "fg":
                v = rng.standard_normal(2)
                g = (g @ v) * v
            q = q - lr * g
            path.append(q.copy())
        paths[name] = np.array(path)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.9))
    X, Y = np.meshgrid(np.linspace(-4.6, 4.6, 200), np.linspace(-2.4, 2.4, 200))
    ax[0].contour(X, Y, f(np.stack([X, Y], -1)), levels=[0.1, 0.5, 1.5, 3, 5, 8, 12], colors=GRID, linewidths=0.9)
    ax[0].grid(False)
    for name, c, label in (("fg", FG, "forward gradient (one random direction per step)"), ("bp", BP, "backprop (exact gradient)")):
        ax[0].plot(*paths[name].T, "-o", color=c, ms=2.2, lw=1.3, label=label)
    ax[0].plot(*start, "s", color=INK, ms=6)
    ax[0].plot(0, 0, "*", color=INK, ms=12, label="minimum")
    ax[0].set(xlim=(-4.6, 4.6), ylim=(-2.4, 2.4), aspect="equal", xlabel="weight 1", ylabel="weight 2",
              title="Same start, same step size")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    for name, c in (("bp", BP), ("fg", FG)):
        ax[1].plot(f(paths[name]), color=c, lw=1.6)
    ax[1].set(yscale="log", xlabel="step", ylabel="loss f", title="Loss: noisy steps, but always downhill on average")
    out(fig, "concept_descent")


def fig_verify():
    d = load("e01_verify")
    if not d:
        return
    rows = d["sizes"]
    n = np.array([r["n"] for r in rows], float)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    # Gaussian (n+1) and Rademacher (n-1) differ by 2 in n, so their dots coincide on a log axis; so do the two
    # K=8 variants. Big hollow markers under small filled ones keep all four visible.
    for name, c, label, theory, mk in (
        ("normal", FG, "Gaussian, K=1", n + 1, dict(marker="o", ms=11, mfc="none", mew=2)),
        ("rademacher", AQUA, "Rademacher, K=1", n - 1, dict(marker="o", ms=5)),
        ("normal8", YELLOW, "Gaussian, K=8", (n + 1) / 8, dict(marker="s", ms=11, mfc="none", mew=2)),
        ("orthogonal8", VIOLET, "orthogonal, K=8", n / 8 - 1, dict(marker="s", ms=5)),
    ):
        ax[0].plot(n, [r["runs"][name]["variance"] for r in rows], ls="none", color=c, label=label, **mk)
        ax[0].plot(n, theory, color=c, lw=1, ls="--")
    ax[0].set(xscale="log", yscale="log", xlabel="parameters n", ylabel=r"$E\|\hat g-\nabla f\|^2/\|\nabla f\|^2$",
              title="Variance: dots measured, dashed theory")
    lg = dict(title="pairs overlap (theory differs by 2)", title_fontsize=8, handletextpad=0.3)
    if SCALE == 1.0:
        ax[0].legend(loc="upper left", fontsize=8.5, markerscale=0.7, borderaxespad=0.2, **lg)
    else:  # report: the empty fourth cell of the 2x2 grid holds the legend
        fig.legend(*ax[0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(0.76, 0.26), ncol=1, fontsize=8, **lg)
    ax[1].plot(n, [r["runs"]["normal"]["cosine"] for r in rows], "o", color=FG, ms=7, label="measured")
    ax[1].plot(n, np.sqrt(2 / (np.pi * n)), color=INK, lw=1, ls="--", label=r"$\sqrt{2/(\pi n)}$")
    ax[1].set(xscale="log", yscale="log", xlabel="parameters n", ylabel=r"mean cos$(g,\nabla f)$", title="Alignment shrinks with n")
    ax[1].legend()
    t = [r for r in rows if r["n"] < 50000][-1]
    tr = np.array(t["runs"]["normal"]["trace"])
    ax[2].plot(tr[:, 0], tr[:, 1], "o-", color=FG, ms=6, label="measured")
    ax[2].plot(tr[:, 0], np.sqrt((t["n"] + 1) / tr[:, 0]), color=INK, lw=1, ls="--", label=r"$\sqrt{(n+1)/M}$")
    ax[2].set(xscale="log", yscale="log", xlabel="samples averaged M", ylabel="relative error of the mean", title="Unbiased: error falls as 1/sqrt(M)")
    ax[2].legend()
    out(fig, "verify")

    rows = d["directional"]["rows"]
    h = np.array([r["h"] for r in rows])
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    floor = 1e-17
    for key, c, label in (("forward", RED, "forward difference"), ("central", YELLOW, "central difference"), ("complex", AQUA, "complex step")):
        ax.plot(h, np.maximum([r[key] for r in rows], floor), color=c, label=label)
    ax.axhline(max(d["directional"]["ad"], floor), color=FG, ls="--", label="forward-mode AD")
    ax.set(xscale="log", yscale="log", xlabel="step size h", ylabel="absolute error of derivative")
    ax.invert_xaxis()
    ax.legend()
    out(fig, "fd_error")


def fig_testfns():
    d = load("e02_testfns")
    if not d:
        return
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6))
    fns = dict(
        beale=(lambda x, y: (1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2 + (2.625 - x + x * y**3) ** 2, (3, 0.5), (0, 3.3), (-0.6, 0.8)),
        rosenbrock=(lambda x, y: (1 - x) ** 2 + 100 * (y - x**2) ** 2, (1, 1), (-1.3, 1.3), (-0.3, 1.2)),
    )
    for row, (name, (f, opt, xl, yl)) in zip(ax, fns.items()):
        e = d[name]
        every = e["runs"]["fg"][0]["every"]
        it = np.arange(len(e["runs"]["fg"][0]["loss"])) * every
        for k, c, label in (("fg", FG, "forward gradient"), ("bp", BP, "backprop")):
            for r in e["runs"][k]:
                row[0].plot(it, r["loss"], color=c, lw=1, alpha=0.55)
                row[1].plot(np.array(it) / it[-1] * r["time"], r["loss"], color=c, lw=1, alpha=0.55)
            row[0].plot([], [], color=c, label=label)
        row[0].set(yscale="log", xlabel="iteration", ylabel="f", title=f"{name.capitalize()}, lr {e['lr']:g}")
        row[0].legend()
        row[1].set(yscale="log", xlabel="time (s)", ylabel="f", title="Against wall-clock time")
        X, Y = np.meshgrid(np.linspace(*xl, 300), np.linspace(*yl, 300))
        row[2].contour(X, Y, np.log1p(f(X, Y)), levels=16, colors=GRID, linewidths=0.8)
        row[2].grid(False)
        for k, c in (("fg", FG), ("bp", BP)):
            for r in e["runs"][k]:
                p = np.array(r["path"])
                row[2].plot(p[:, 0], p[:, 1], color=c, lw=1, alpha=0.7)
        row[2].plot(*opt, "*", color=INK, ms=11)
        row[2].set(xlabel="x", ylabel="y", title="Trajectories", xlim=xl, ylim=yl)
    out(fig, "testfns")


def fig_mnist():
    d = load("e03_mnist")
    if not d:
        return
    titles = dict(zip(d, ("Logistic regression, lr 1e-4", "MLP, lr 2e-5", "MLP, lr 2e-4", "CNN, lr 2e-4")))
    for name, cfg in d.items():
        if not all(len(cfg.get(m, [])) for m in ("bp", "fg_jvp")):
            continue
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
        for m, c, label in (("bp", BP, "backprop"), ("fg_jvp", FG, "forward gradient")):
            runs = cfg[m]
            it = runs[0]["it"]
            band(ax[0], it, [r["val"] for r in runs], c, label)
            band(ax[1], np.mean([r["time"] for r in runs], 0), [r["val"] for r in runs], c, label)
            band(ax[2], it, [r["acc"] for r in runs], c, label)
        ax[0].set(xlabel="iteration", ylabel="validation loss", title=titles[name])
        ax[1].set(xlabel="time (s), jvp engine", ylabel="validation loss", title="Against wall-clock time")
        ax[2].set(xlabel="iteration", ylabel="validation accuracy", title="Accuracy")
        ax[0].legend()
        out(fig, f"mnist_{name.replace('.', '_').replace('-', '_')}")
    # Why forward beats backprop per iteration at a small lr: test the noise directly, in three settings.
    a = load("e03_mnist", A) or {}
    e = load("e09_noise", A)
    if not (e and a):
        return
    panels = (("mlp_2e-4", "MLP, lr 2e-4", d), ("cnn_2e-4", "CNN, lr 2e-4", a), ("mlp_2e-5", "MLP, lr 2e-5", a))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0))
    for axi, (key, title, base) in zip(ax, panels):
        series = [("backprop", BP, base[key]["bp"]), ("forward gradient", FG, base[key]["fg_jvp"]),
                  ("backprop + isotropic noise", AQUA, e[key]["bp_noise"])]
        if "bp_scale" in e[key]:
            series.append(("backprop, larger initial weights", MAGENTA, e[key]["bp_scale"]))
        f2 = dict(load("f2_norm_control", A), bp_normforced=load("f2_norm_first")["bp_normforced"]) if key == "mlp_2e-4" else None
        if f2:  # follow-up controls: norm imposed without noise, and noise with the norm held
            series += [("backprop, no noise, norm forced to forward's", YELLOW, f2["bp_normforced"]),
                       ("backprop + noise, norm held at backprop's", VIOLET, f2["bp_noise_fixnorm"])]
        for label, c, runs in series:
            band(axi, runs[0]["it"], [r["val"] for r in runs], c, label)
        axi.set(xlabel="iteration", ylabel="validation loss", title=title)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    out(fig, "noise")


def ratios(block, engines):
    t = block["times"]
    base = np.array(t["base"])
    return {e: np.array(t[e]) / base for e in engines}


def fig_runtime():
    d = load("e04_runtime")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.3), sharey=False)
    engines = (("bp", BP, "backprop"), ("jvp", FG, "torch.func.jvp"), ("dual", AQUA, "our dual engine"), ("stack", YELLOW, "dual + stacked conv"))
    for a, block, title in ((ax[0], d["arch"], "GPU"), (ax[1], d["cpu"], "CPU")):
        names = list(block)
        for i, (e, c, label) in enumerate(engines):
            xs, ys = [], []
            for j, n in enumerate(names):
                if e in block[n]["times"]:
                    xs.append(j + (i - 1.5) * 0.2)
                    ys.append(np.median(ratios(block[n], [e])[e]))
            a.bar(xs, ys, 0.18, color=c, label=label)
            for x, y in zip(xs, ys):
                a.text(x, y, f"{y:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        a.set_xticks(range(len(names)), ["Logistic reg.", "MLP", "CNN"])
        a.set(ylabel="runtime cost R (x forward pass)", title=f"Cost of one training step, {title}")
        a.grid(axis="x", visible=False)
    ax[0].legend()
    out(fig, "runtime_arch")
    if not d["depth"]:
        return
    L = sorted(d["depth"], key=int)
    x = [int(k) for k in L]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    for e, c, label in engines[:3]:
        band(ax[0], x, np.array([ratios(d["depth"][k], (e,))[e] for k in L]).T, c, label)
        ax[2].plot(x, [d["depth"][k]["mem"][e] / 1e9 for k in L], "o-", color=c, ms=5, label=label)
    ax[0].set(xlabel="layers", ylabel="runtime cost R", title="Cost vs depth")
    ax[0].legend()
    for e, c, label in (("jvp", FG, "torch.func.jvp"), ("dual", AQUA, "our dual engine")):
        band(ax[1], x, np.array([ratios(d["depth"][k], (e,))[e] / np.median(ratios(d["depth"][k], ("bp",))["bp"]) for k in L]).T, c, label)
    ax[1].axhline(1, color=INK, lw=1, ls="--")
    ax[1].text(x[-1], 1, "backprop", ha="right", va="bottom", fontsize=9, color=MUTED)
    ax[1].set(xlabel="layers", ylabel="R forward / R backprop", title="Relative cost (below 1: forward wins)")
    ax[2].set(xlabel="layers", ylabel="peak GPU memory (GB)", title="Memory vs depth (lines overlap)")
    out(fig, "runtime_depth")


def fig_walltime():
    """Auto step vs forward Adam at an equal time budget."""
    d = load("e10_walltime", A)
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.1))
    for a, name in zip(ax, d):
        for opt, c, label in (("adam", FG, "forward + Adam, 25k steps"), ("auto", AQUA, "forward + auto step, 10k steps")):
            runs = d[name][opt]
            band(a, np.mean([r["time"] for r in runs], 0), [np.array(r["acc"]) * 100 for r in runs], c, label)
        a.set(xlabel="training time (s)", ylabel="validation accuracy (%)", title=f"{name.upper()}, same time budget")
    ax[0].legend(loc="lower right")
    out(fig, "walltime")


def fig_scale():
    """Width sweep on MNIST and a small ViT on CIFAR-10."""
    d = load("e12_scale", A)
    if not d:
        return
    W = sorted(d["width"], key=int)
    n = [d["width"][w]["n"] for w in W]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for key, c, label in (("bp_sgd", BP, "backprop, SGD"), ("fg_sgd", FG, "forward, SGD"), ("fg_auto", AQUA, "forward, auto step")):
        m, s = [], []
        for w, x in zip(W, n):
            runs = d["width"][w][key]["runs"]
            ok = [r["test_acc"] * 100 for r in runs if not r.get("diverged")]
            m.append(np.mean(ok))
            s.append(np.std(ok))
            if len(ok) < len(runs):
                ax[0].annotate("diverged", (x, m[-1]), textcoords="offset points",
                               xytext=(8, 0), fontsize=8, color=MUTED, va="center")
        ax[0].errorbar(n, m, s, color=c, marker="o", ms=6, capsize=3, label=label)
        if key != "fg_auto":
            ax[1].plot(n, [float(d["width"][w][key]["best_lr"]) for w in W], "o-", color=c, ms=6, label=label)
    ax[0].set(xscale="log", xlabel="parameters n", ylabel="test accuracy (%)", title="MNIST MLPs, 10k steps")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower left", ncol=3)
    ax[1].set(xscale="log", yscale="log", xlabel="parameters n", ylabel="tuned learning rate", title="Best SGD learning rate on the grid")
    vit = d["vit"]
    for m_, c, label in (("bp", BP, "backprop"), ("fg", FG, "forward gradient")):
        runs = vit[m_]["runs"]
        band(ax[2], runs[0]["epoch"], [np.array(r["acc"]) * 100 for r in runs], c, label)
    ax[2].set(ylim=(0, 80), xlabel="epoch", ylabel="validation accuracy (%)", title=f"ViT, {vit['n'] / 1e6:.1f}M params, CIFAR-10, Adam")
    ax[2].legend(loc="center right")
    out(fig, "scale")


def fig_optim():
    d = load("e05_optimizers")
    if not d:
        return
    opts = (("sgd", "SGD"), ("momentum", "Momentum"), ("rmsprop", "RMSProp"), ("adam", "Adam"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, name in zip(axes, d):
        block = d[name]
        for i, (key, c, label) in enumerate((("bp", BP, "backprop"), ("fg", FG, "forward gradient"))):
            xs, ys, es = [], [], []
            for j, (o, _) in enumerate(opts):
                runs = block.get(f"{key}_{o}", {}).get("runs", [])
                if runs:
                    xs.append(j + (i - 0.5) * 0.38)
                    ys.append(np.mean([r["test_acc"] for r in runs]) * 100)
                    es.append(np.std([r["test_acc"] for r in runs]) * 100)
            ax.bar(xs, ys, 0.34, color=c, label=label, yerr=es, error_kw=dict(ecolor=INK, lw=1))
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.3, f"{y:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
            for j, (o, _) in enumerate(opts):
                bad = sum(r["test_acc"] == 0 for r in block.get(f"{key}_{o}", {}).get("runs", []))
                if bad:
                    ax.text(j + (i - 0.5) * 0.38, 7, "diverged", ha="center", va="bottom", fontsize=8, color=INK, rotation=90)
        auto = block.get("fg_auto", {}).get("runs", [])
        if auto:
            y = np.mean([r["test_acc"] for r in auto]) * 100
            ax.bar([4], [y], 0.34, color=AQUA, label="forward, auto step (alpha / tr H)")
            ax.text(4, y + 0.3, f"{y:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(5), [o[1] for o in opts] + ["Auto"])
        ax.set(ylim=(0, 108), ylabel="test accuracy (%)", title=f"{name.upper()}, 10k iterations, tuned lr")
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    out(fig, "optimizers")


def fig_directions():
    d = load("e06_directions")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    for dist, c, label in (("normal", FG, "Gaussian"), ("rademacher", AQUA, "Rademacher"), ("orthogonal", VIOLET, "orthogonal")):
        ks = [k for k in (1, 4, 16, 64) if d.get(f"{dist}_{k}", {}).get("runs")]
        if not ks:
            continue
        acc = [[r["test_acc"] * 100 for r in d[f"{dist}_{k}"]["runs"]] for k in ks]
        ax[0].errorbar(ks, np.mean(acc, 1), np.std(acc, 1), color=c, marker="o", ms=6, capsize=3, label=label)
        cos = [[np.mean(r["cos"][-10:]) for r in d[f"{dist}_{k}"]["runs"]] for k in ks]
        ax[1].errorbar(ks, np.mean(cos, 1), np.std(cos, 1), color=c, marker="o", ms=6, capsize=3, label=label)
    if d.get("guided_2", {}).get("runs"):
        runs = d["guided_2"]["runs"]
        ax[0].plot([2], [np.mean([r["test_acc"] * 100 for r in runs])], "D", color=YELLOW, ms=8, label="guided control variate")
        ax[1].plot([2], [np.mean([np.mean(r["cos"][-10:]) for r in runs])], "D", color=YELLOW, ms=8, label="guided control variate")
    ax[0].set(xscale="log", xlabel="tangents per step K (steps = 16000 / K)", ylabel="test accuracy (%)", title="Same 16000 forward passes, split differently")
    ax[1].set(xscale="log", yscale="log", xlabel="tangents per step K", ylabel=r"cos$(\hat g,\nabla f)$ on the batch", title="Alignment with the true gradient")
    ax[0].set_xticks([1, 4, 16, 64], [1, 4, 16, 64])
    ax[1].set_xticks([1, 4, 16, 64], [1, 4, 16, 64])
    ax[0].minorticks_off()
    ax[0].legend()
    out(fig, "directions")


def fig_rl():
    # The follow-up copy is the main file with the edge-of-grid cases (forward K=1, 8) extended and rerun.
    d = load("e07_rl", A) or load("e07_rl")
    if not d:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    for key, c, label in (("bp", BP, "backprop"), ("fg1", YELLOW, "forward, K=1"), ("fg8", AQUA, "forward, K=8"), ("fg32", GREEN, "forward, K=32"), ("fg128", FG, "forward, K=128"), ("es8", MAGENTA, "evolution strategies, 8 pairs")):
        if key not in d:
            continue
        runs = d[key]["runs"]
        band(ax[0], np.arange(1, len(runs[0]["ret"]) + 1) * 5, [r["ret"] for r in runs], c, label)
        grid = np.linspace(0, min(r["steps"][-1] for r in runs), 200)
        curves = [np.interp(grid, r["steps"], r["ret"]) for r in runs]
        band(ax[1], grid, curves, c, label)
    ax[0].set(xlabel="policy update", ylabel="episode return", title="CartPole with REINFORCE")
    ax[1].set(xlabel="environment steps", ylabel="episode return", title="Same runs against samples used")
    ax[0].legend()
    out(fig, "rl")


def fig_attack():
    d = load("e08_attack")
    if not d:
        return
    runs = d["runs"]
    ks = [1, 4, 16, 64, 256, 1024]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
    for a, atk, title, ks_ in ((ax[0], "fgsm", "FGSM: one step", ks), (ax[1], "pgd", "PGD: 40 steps", ks[:4])):
        for key, c, label in (("fg", FG, "forward gradient"), ("spsa", VIOLET, "SPSA finite differences")):
            y = [[s[key][str(k)][atk] * 100 for s in runs] for k in ks_]
            a.errorbar(ks_, np.mean(y, 1), np.std(y, 1), color=c, marker="o", ms=6, capsize=3, label=label)
        a.axhline(np.mean([s["bp"][atk] for s in runs]) * 100, color=BP, label="backprop")
        a.axhline(np.mean([s["clean"] for s in runs]) * 100, color=INK, lw=1, ls="--", label="no attack")
        a.set(xscale="log", xlabel="queries per gradient K", ylabel="accuracy under attack (%)", title=title)
    ax[0].legend()
    out(fig, "attack")


def fig_ext():
    """One small panel per extension for the two extension slides (same result files as the full figures)."""
    size = (6.2, 3.3)
    rl = load("e07_rl", A) or load("e07_rl")
    if rl:
        fig, ax = plt.subplots(figsize=size)
        for key, c, label in (("bp", BP, "backprop"), ("fg128", FG, "forward gradient, K = 128"), ("es8", MAGENTA, "evolution strategies")):
            r = rl[key]["runs"][0]
            ax.plot(np.array(r["steps"]) / 1e6, r["ret"], color=c, label=label)
        ax.axhline(475, color=INK, lw=1, ls="--")
        ax.text(2.45, 455, "solved (475)", fontsize=9, color=MUTED, va="top")
        ax.set(xlim=(0, 2.5), xlabel="environment steps (millions)", ylabel="episode return", title="CartPole: return against experience used")
        ax.legend(loc="lower right")
        out(fig, "ext_rl")
    atk = load("e08_attack")
    if atk:
        r, ks = atk["runs"][0], [1, 4, 16, 64]
        fig, ax = plt.subplots(figsize=size)
        for key, c, label in (("fg", FG, "forward gradient"), ("spsa", VIOLET, "finite differences (SPSA)")):
            ax.plot(ks, [r[key][str(k)]["pgd"] * 100 for k in ks], "o-", color=c, ms=6, label=label)
        ax.axhline(r["clean"] * 100, color=INK, lw=1, ls="--", label="no attack")
        ax.axhline(r["bp"]["pgd"] * 100, color=BP, label="true gradient (backprop)")
        ax.set(xscale="log", ylim=(-3, 105), xlabel="forward passes per gradient K", ylabel="accuracy left (%)", title="PGD attack on an MNIST CNN (lower = stronger)")
        ax.set_xticks(ks, ks)
        ax.minorticks_off()
        ax.legend(loc="lower left", fontsize=8.5)
        out(fig, "ext_attack")
    opt = load("e05_optimizers")
    if opt:
        b = opt["mlp"]
        names = (("fg_sgd", "SGD"), ("fg_momentum", "Momentum"), ("fg_rmsprop", "RMSProp"), ("fg_adam", "Adam"), ("fg_auto", "Auto step"))
        ys = [b[k]["runs"][0]["test_acc"] * 100 for k, _ in names]
        fig, ax = plt.subplots(figsize=size)
        ax.bar(range(5), ys, 0.6, color=[FG] * 4 + [AQUA])
        for i, y in enumerate(ys):
            ax.text(i, y + 1, f"{y:.1f}", ha="center", va="bottom", fontsize=9.5, color=INK)
        best = max(b[k]["runs"][0]["test_acc"] for k in b if k.startswith("bp_")) * 100
        ax.axhline(best, color=BP, lw=1.5, ls="--")
        ax.text(4.4, best - 2, f"best backprop {best:.1f}", ha="right", va="top", fontsize=9, color=BP)
        ax.set_xticks(range(5), [n for _, n in names])
        ax.set(ylim=(0, 105), ylabel="test accuracy (%)", title="Forward gradient on the MLP, each optimiser tuned")
        ax.grid(axis="x", visible=False)
        out(fig, "ext_opt")
    dr = load("e06_directions")
    if dr:
        fig, ax = plt.subplots(figsize=size)
        for dist, c, label in (("normal", FG, "Gaussian"), ("rademacher", AQUA, "Rademacher (each entry ±1)"), ("orthogonal", VIOLET, "orthogonal")):
            ks = [k for k in (1, 4, 16, 64) if dr.get(f"{dist}_{k}", {}).get("runs")]
            ax.plot(ks, [dr[f"{dist}_{k}"]["runs"][0]["test_acc"] * 100 for k in ks], "o-", color=c, ms=6, label=label)
        ax.set(xscale="log", xlabel="tangents per step K   (steps = 16,000 / K)", ylabel="test accuracy (%)", title="Same 16,000 forward passes, split differently")
        ax.set_xticks([1, 4, 16, 64], [1, 4, 16, 64])
        ax.minorticks_off()
        ax.legend()
        out(fig, "ext_dir")


def main():
    for f in (fig_samples, fig_concept, fig_verify, fig_testfns, fig_mnist, fig_runtime, fig_optim, fig_walltime,
              fig_directions, fig_rl, fig_attack, fig_scale, fig_ext):
        f()
        print("ok", f.__name__)


if __name__ == "__main__":
    main()
