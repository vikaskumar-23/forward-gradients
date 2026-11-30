"""Compute every number used in the report, slides and README, straight from the result files.

Writes build/numbers.json (text + raw values) and build/numbers.tex (LaTeX: \\val{key}). Nothing is trained or
re-run here.

One run per configuration is reported; every method starts from the same initial weights and the same first-epoch
batch order. Differences are reported as forward minus backprop. A diverged run counts at chance accuracy (10%).
"""
import json
import math

import numpy as np

from data import BUILD, FOLLOW, MAIN, crossing, load, ratio_medians

NUM = {}


def put(key, text, raw=None):
    assert key not in NUM, key
    NUM[key] = dict(text=str(text), raw=raw)


def ms(xs, d=1, scale=1.0):
    """'mean \\pm sd' over runs (sample sd); one run gets no spread."""
    xs = np.asarray(xs, float) * scale
    if len(xs) == 1:
        return f"{xs[0]:.{d}f}", [float(xs[0]), None]
    return rf"{xs.mean():.{d}f} \pm {xs.std(ddof=1):.{d}f}", [float(xs.mean()), float(xs.std(ddof=1))]


CHANCE = 0.10


def acc_rule(runs):
    """Test accuracies with diverged runs counted at chance; returns (values, number diverged)."""
    out, div = [], 0
    for r in runs:
        bad = r.get("diverged") or r["test_acc"] == 0
        div += bool(bad)
        out.append(CHANCE if bad else r["test_acc"])
    return out, div


def put_ms(key, xs, d=1, scale=1.0):
    text, raw = ms(xs, d, scale)
    put(key, text, raw)
    put(key + ".mean", f"{raw[0]:.{d}f}", raw[0])


def paired(key, label, a, b, la, lb, metric, d=2):
    """Difference a - b of one run each (same initial weights); stores stats.<key>.diff and .abs"""
    diff = float(a[0] - b[0])
    put(f"stats.{key}.diff", f"{diff:+.{d}f}", diff)
    put(f"stats.{key}.abs", f"{abs(diff):.{d}f}", abs(diff))


# ---------------------------------------------------------------- theory (e01)
def theory():
    d = load("e01_verify")
    rows = d["sizes"]
    var_dev = max(abs(r["runs"]["normal"]["variance"] / (r["n"] + 1) - 1) for r in rows)
    cos_dev = max(abs(r["runs"]["normal"]["cosine"] / r["predicted_cos"] - 1) for r in rows)
    put("theory.nmin", f"{rows[0]['n']:,}".replace(",", "{,}"), rows[0]["n"])
    put("theory.nmax", f"{rows[-1]['n']:,}".replace(",", "{,}"), rows[-1]["n"])
    put("theory.vardev", f"{var_dev * 100:.1f}", var_dev)
    put("theory.cosdev", f"{cos_dev * 100:.1f}", cos_dev)
    put("theory.aderr", f"{d['directional']['ad']:.1e}", d["directional"]["ad"])
    best = {k: min(r[k] for r in d["directional"]["rows"]) for k in ("forward", "central", "complex")}
    for k, v in best.items():
        put(f"theory.fd.{k}", f"{v:.1e}", v)


# ---------------------------------------------------------------- test functions (e02)
def testfns():
    d = load("e02_testfns")
    for name, e in d.items():
        for m in ("fg", "bp"):
            v = float(np.median([r["final"] for r in e["runs"][m]]))
            put(f"testfn.{name}.{m}", f"{v:.1e}", v)
        put(f"testfn.{name}.lr", f"{e['lr']:g}", e["lr"])
        put(f"testfn.{name}.iters", f"{e['iters']:,}".replace(",", "{,}"), e["iters"])
        put(f"testfn.{name}.runs", str(len(e["runs"]["fg"])), len(e["runs"]["fg"]))


# ---------------------------------------------------------------- MNIST (e03) and the noise test (e09)
MNIST = {"logreg_1e-4": ("logreg", "Logistic regression", "1e-4"), "mlp_2e-5": ("mlpslow", "MLP", "2e-5"),
         "mlp_2e-4": ("mlp", "MLP", "2e-4"), "cnn_2e-4": ("cnn", "CNN", "2e-4")}
# T_f/T_b as stated in the text of Baydin et al. (2022), arXiv v1, Sections 5.3-5.5 (there is no table).
# The paper gives no number for the MLP at lr 2e-5 ("close to R_f/R_b"). Verified against the arXiv HTML.
PAPER_TF = {"logreg": "0.553", "mlpslow": "--", "mlp": "0.211", "cnn": "0.514"}


def mnist():
    mn, a1 = load("e03_mnist"), load("e03_mnist", FOLLOW)
    for key, (slug, model, lr) in MNIST.items():
        c = mn[key]
        put_ms(f"mnist.{slug}.bp.acc", [r["test_acc"] for r in c["bp"]], 1, 100)
        put_ms(f"mnist.{slug}.fg.acc", [r["test_acc"] for r in c["fg_jvp"]], 1, 100)
        put(f"mnist.{slug}.iters", f"{c['bp'][0]['it'][-1]:,}".replace(",", "{,}"), c["bp"][0]["it"][-1])
        put(f"mnist.{slug}.runs", str(len(c["bp"])), len(c["bp"]))
        paired(f"mnist.{slug}", f"MNIST {model}, lr {lr}: test accuracy (%)",
               [r["test_acc"] * 100 for r in c["fg_jvp"]], [r["test_acc"] * 100 for r in c["bp"]],
               "forward gradient", "backprop", "test accuracy (%)", 1)
        for gpu, src in (("gpu1", c), ("gpu2", a1[key])):
            ref = np.mean([r["val"] for r in src["bp"]], 0).min()
            tb = crossing(src["bp"], ref)
            for eng in ("fg_jvp", "fg_dual"):
                tf = crossing(src[eng], ref)
                v = tf / tb if tf and tb else None
                txt = f"{v:.2f}" if v else "n.r."
                put(f"mnist.{slug}.tftb.{gpu}.{eng[3:]}", txt, v)
        put(f"mnist.{slug}.tftb.paper", PAPER_TF[slug], None if PAPER_TF[slug] == "--" else float(PAPER_TF[slug]))

    # Noise test: does backprop + isotropic noise of the forward gradient's size behave like forward gradient?
    e = load("e09_noise", FOLLOW)
    for key, slug, base, gpu in (("mlp_2e-4", "mlp", mn, "main"), ("cnn_2e-4", "cnn", a1, "follow-up"), ("mlp_2e-5", "mlpslow", a1, "follow-up")):
        setting = {"mlp": "MLP, lr 2e-4", "cnn": "CNN, lr 2e-4", "mlpslow": "MLP, lr 2e-5"}[slug]
        bp, fg, nz = base[key]["bp"], base[key]["fg_jvp"], e[key]["bp_noise"]
        final = lambda runs: [r["val"][-1] for r in runs]  # noqa: E731
        put(f"noise.{slug}.gpu", gpu)
        for name, runs in (("bp", bp), ("fg", fg), ("noise", nz)):
            put(f"noise.{slug}.{name}.val", f"{np.mean(final(runs)):.2f}", float(np.mean(final(runs))))
            put_ms(f"noise.{slug}.{name}.acc", [r["test_acc"] for r in runs], 1, 100)
        put(f"noise.{slug}.norm.pred", f"{np.mean([math.sqrt(r['pred']) for r in nz]):.1f}", None)
        put(f"noise.{slug}.norm.meas", f"{np.mean([r['norm'][-1] for r in nz]):.1f}", None)
        put(f"noise.{slug}.norm.fg", f"{np.mean([r['norm'][-1] for r in fg]):.1f}", None)
        put(f"noise.{slug}.norm.bp", f"{np.mean([r['norm'][-1] for r in bp]):.1f}", None)
        paired(f"noise.{slug}.noisefg", f"{setting}: final val. loss, backprop+noise vs forward",
               final(nz), final(fg), "backprop + noise", "forward gradient", "final validation loss")
        paired(f"noise.{slug}.fgbp", f"{setting}: final val. loss, forward vs backprop",
               final(fg), final(bp), "forward gradient", "backprop", "final validation loss")
        if "bp_scale" in e[key]:
            sc = e[key]["bp_scale"]
            put(f"noise.{slug}.scale.val", f"{np.mean(final(sc)):.2f}", float(np.mean(final(sc))))
            put_ms(f"noise.{slug}.scale.acc", [r["test_acc"] for r in sc], 1, 100)
            paired(f"noise.{slug}.scalebp", f"{setting}: test accuracy, larger initial weights vs backprop",
                   [r["test_acc"] * 100 for r in sc], [r["test_acc"] * 100 for r in bp],
                   "backprop, larger init.", "backprop", "test accuracy (%)", 1)
    put("noise.mlp.scale.factor", "2")
    put("noise.cnn.scale.factor", "1.3")


# ---------------------------------------------------------------- runtime (e04)
def runtime():
    for gpu, root in (("gpu1", MAIN), ("gpu2", FOLLOW)):
        d = load("e04_runtime", root)
        put(f"runtime.{gpu}.device", d["device"].replace("NVIDIA ", ""))
        for n, block in d["arch"].items():
            for eng in ("jvp", "dual", "stack"):
                if eng in block["times"]:
                    v = ratio_medians(block, eng)
                    put(f"runtime.{gpu}.{n}.{eng}", f"{v:.2f}", v)
            mem = block["mem"]
            put(f"runtime.{gpu}.{n}.memdiff", f"{(mem['dual'] / mem['bp'] - 1) * 100:.0f}", mem["dual"] / mem["bp"] - 1)
        for n, block in d.get("cpu", {}).items():
            for eng in ("jvp", "dual"):
                if eng in block["times"]:
                    v = ratio_medians(block, eng)
                    put(f"runtime.{gpu}.cpu.{n}.{eng}", f"{v:.2f}", v)
        deep = [b for k, b in d["depth"].items() if int(k) >= 10]
        for eng in ("jvp", "dual"):
            v = float(np.median([ratio_medians(b, eng) for b in deep]))
            put(f"runtime.{gpu}.deep.{eng}", f"{v:.2f}", v)
        L = max(d["depth"], key=int)
        mem = d["depth"][L]["mem"]
        put(f"runtime.{gpu}.deep.layers", L, int(L))
        put(f"runtime.{gpu}.deep.mem.bp", f"{mem['bp'] / 1e6:.0f}", mem["bp"])
        put(f"runtime.{gpu}.deep.mem.dual", f"{mem['dual'] / 1e6:.0f}", mem["dual"])
    put("runtime.paper.logreg", "0.555", 0.555)
    put("runtime.paper.mlp", "0.592", 0.592)
    put("runtime.paper.cnn", "0.649", 0.649)


# ---------------------------------------------------------------- optimisers and the auto step (e05, e10)
def optim():
    d = load("e05_optimizers", FOLLOW)  # main runs plus the grid points added in the follow-up (followup.py c3)
    for model, block in d.items():
        for k, res in block.items():
            runs = res.get("runs", [])
            if not runs:
                continue
            vals, div = acc_rule(runs)
            put_ms(f"opt.{model}.{k}.acc", vals, 1, 100)
            put(f"opt.{model}.{k}.lr", res["best_lr"], float(res["best_lr"]))
            put(f"opt.{model}.{k}.div", str(div), div)
        fin = [float(lr) for lr, v in block["fg_sgd"]["grid"].items() if np.isfinite(v["val"])]
        put(f"opt.{model}.fgsgd.maxstable", f"{max(fin):g}", max(fin))
        acc = lambda k: [x * 100 for x in acc_rule(block[k]["runs"])[0]]  # noqa: E731
        paired(f"opt.{model}.autoadam", f"{model.upper()}: auto step vs forward Adam, per iteration (10k steps)",
               acc("fg_auto"), acc("fg_adam"), "auto step", "forward + Adam", "test accuracy (%)", 1)
        paired(f"opt.{model}.autosgd", f"{model.upper()}: auto step vs tuned forward SGD (10k steps)",
               acc("fg_auto"), acc("fg_sgd"), "auto step", "forward + SGD", "test accuracy (%)", 1)
        cost = np.mean([r["time"][-1] for r in block["fg_auto"]["runs"]]) / np.mean([r["time"][-1] for r in block["fg_adam"]["runs"]])
        put(f"opt.{model}.autocost", f"{cost:.1f}", float(cost))
        best_bp = max(np.mean(acc(k)) for k in block if k.startswith("bp_"))
        put(f"opt.{model}.bestbp", f"{best_bp:.1f}", best_bp)
        put(f"opt.{model}.iters", f"{block['fg_adam']['runs'][0]['it'][-1]:,}".replace(",", "{,}"), None)
    w = load("e10_walltime", FOLLOW)
    for model, block in w.items():
        for opt in ("adam", "auto"):
            put_ms(f"wall.{model}.{opt}.acc", [r["test_acc"] for r in block[opt]], 1, 100)
            put(f"wall.{model}.{opt}.time", f"{np.mean([r['time'][-1] for r in block[opt]]):.0f}", None)
            put(f"wall.{model}.{opt}.iters", f"{block[opt][0]['it'][-1]:,}".replace(",", "{,}"), None)
        paired(f"wall.{model}", f"{model.upper()}: auto step vs forward Adam, equal wall-clock",
               [r["test_acc"] * 100 for r in block["auto"]], [r["test_acc"] * 100 for r in block["adam"]],
               "auto step", "forward + Adam", "test accuracy (%)", 1)


# ---------------------------------------------------------------- directions (e06)
def directions():
    d = load("e06_directions")
    for key, res in d.items():
        if res.get("runs"):
            put_ms(f"dir.{key.replace('_', '')}.acc", [r["test_acc"] for r in res["runs"]], 1, 100)
            put(f"dir.{key.replace('_', '')}.cos", f"{np.mean([np.mean(r['cos'][-10:]) for r in res['runs']]):.4f}", None)
            put(f"dir.{key.replace('_', '')}.lr", res["best_lr"], float(res["best_lr"]))
    acc = lambda k: [r["test_acc"] * 100 for r in d[k]["runs"]]  # noqa: E731
    paired("dir.k1k64", "Directions: K=1 vs K=64 (Gaussian), same forward-pass budget",
           acc("normal_1"), acc("normal_64"), "K=1", "K=64", "test accuracy (%)", 1)
    paired("dir.orthnormal", "Directions: orthogonal vs Gaussian, K=1", acc("orthogonal_1"), acc("normal_1"),
           "orthogonal", "Gaussian", "test accuracy (%)", 1)
    paired("dir.guided", "Directions: guided control variate vs Gaussian K=1", acc("guided_2"), acc("normal_1"),
           "guided", "Gaussian, K=1", "test accuracy (%)", 1)
    put("dir.runs", str(len(d["normal_1"]["runs"])), None)
    a = load("e06_directions", FOLLOW)
    for lr in ("1e-05", "3e-05"):
        put(f"dir.k1.extra.{lr}", f"{a['normal_1']['grid'][lr]:.2f}", a["normal_1"]["grid"][lr])
    put("dir.k1.best.val", f"{a['normal_1']['grid']['0.0001']:.2f}", None)


# ---------------------------------------------------------------- policy gradients (e07)
def rl():
    d = load("e07_rl", FOLLOW)
    first = {}
    for key, res in d.items():
        runs = res["runs"]
        put(f"rl.{key}.ret", f"{np.mean([np.mean(r['ret'][-4:]) for r in runs]):.0f}", None)
        put(f"rl.{key}.lr", f"{res['lr']:g}", res["lr"])
        grid = np.linspace(0, min(r["steps"][-1] for r in runs), 200)
        curve = np.mean([np.interp(grid, r["steps"], r["ret"]) for r in runs], 0)
        hit = np.nonzero(curve >= 475)[0]
        put(f"rl.{key}.steps", f"{grid[hit[0]] / 1e6:.2f}M" if len(hit) else "not reached", None)
        per = []
        for r in runs:
            h = np.nonzero(np.array(r["ret"]) >= 475)[0]
            per.append(r["steps"][h[0]] / 1e6 if len(h) else np.nan)
        first[key] = np.array(per)
    put("rl.runs", str(len(d["bp"]["runs"])), None)
    for key, res in d.items():
        put(f"rl.{key}.gpu", "follow-up" if res.get("rerun") else "main", None)
    put("rl.policy.params", str(4 * 32 + 32 + 32 * 2 + 2), 4 * 32 + 32 + 32 * 2 + 2)  # Linear(4,32), Linear(32,2): e07_rl.policy
    for k in ("fg128", "es8"):
        if np.isfinite(first[k]).all() and np.isfinite(first["bp"]).all():
            paired(f"rl.{k}", f"CartPole: env. steps (M) to first return >= 475, {k} vs backprop",
                   first[k], first["bp"], k, "backprop", "environment steps (millions)", 2)


# ---------------------------------------------------------------- adversarial attacks (e08)
def attack():
    d = load("e08_attack")["runs"]
    put_ms("atk.clean", [s["clean"] for s in d], 1, 100)
    for a in ("fgsm", "pgd"):
        put_ms(f"atk.bp.{a}", [s["bp"][a] for s in d], 1, 100)
    for k in ("1", "4", "16", "64", "256", "1024"):
        for m in ("fg", "spsa"):
            for a in ("fgsm", "pgd"):
                if a in d[0][m][k]:
                    put_ms(f"atk.{m}.{a}.k{k}", [s[m][k][a] for s in d], 1, 100)
    for a in ("fgsm", "pgd"):
        paired(f"atk.{a}.k64", f"{a.upper()}, K=64: accuracy left, forward gradient vs SPSA",
               [s["fg"]["64"][a] * 100 for s in d], [s["spsa"]["64"][a] * 100 for s in d],
               "forward gradient", "SPSA", "accuracy under attack (%)", 1)
    put("atk.runs", str(len(d)), None)


# ---------------------------------------------------------------- larger models (e12)
def scale():
    d = load("e12_scale", FOLLOW)
    W = sorted(d["width"], key=int)
    put("scale.nmin", f"{d['width'][W[0]]['n'] / 1e3:.0f}k", d["width"][W[0]]["n"])
    put("scale.nmax", f"{d['width'][W[-1]]['n'] / 1e6:.0f}M", d["width"][W[-1]]["n"])
    for w in W:
        blk = d["width"][w]
        put(f"scale.w{w}.n", f"{blk['n']:,}".replace(",", "{,}"), blk["n"])
        for k in ("bp_sgd", "fg_sgd", "fg_auto"):
            runs = blk[k]["runs"]
            vals, div = acc_rule(runs)
            put_ms(f"scale.w{w}.{k.replace('_', '')}", vals, 1, 100)
            put(f"scale.w{w}.{k.replace('_', '')}.div", str(div), div)
            conv = [r["test_acc"] for r in runs if not (r.get("diverged") or r["test_acc"] == 0)]
            put(f"scale.w{w}.{k.replace('_', '')}.conv", f"{np.mean(conv) * 100:.1f}" if conv else "--", None)
            put(f"scale.w{w}.{k.replace('_', '')}.lr", f"{float(blk[k]['best_lr']):g}", float(blk[k]["best_lr"]))
        paired(f"scale.w{w}", f"Width {w}: auto step vs tuned forward SGD (diverged = chance)",
               [x * 100 for x in acc_rule(blk["fg_auto"]["runs"])[0]], [x * 100 for x in acc_rule(blk["fg_sgd"]["runs"])[0]],
               "auto step", "forward + SGD", "test accuracy (%)", 1)
        put(f"scale.w{w}.bpautogap", f"{(np.mean(acc_rule(blk['bp_sgd']['runs'])[0]) - np.mean(acc_rule(blk['fg_auto']['runs'])[0])) * 100:.1f}", None)
    lr0, lr1 = float(d["width"][W[0]]["fg_sgd"]["best_lr"]), float(d["width"][W[-1]]["fg_sgd"]["best_lr"])
    put("scale.lrfall", f"{lr0 / lr1:.0f}", lr0 / lr1)
    put("scale.ngrow", f"{d['width'][W[-1]]['n'] / d['width'][W[0]]['n']:.0f}", None)
    v = d["vit"]
    put("vit.n", f"{v['n'] / 1e6:.1f}", v["n"])
    for m in ("bp", "fg"):
        put_ms(f"vit.{m}", [r["test_acc"] for r in v[m]["runs"]], 1, 100)
        put(f"vit.{m}.lr", f"{float(v[m]['best_lr']):g}", None)
    paired("vit", "ViT on CIFAR-10: forward gradient vs backprop", [r["test_acc"] * 100 for r in v["fg"]["runs"]],
           [r["test_acc"] * 100 for r in v["bp"]["runs"]], "forward gradient", "backprop", "test accuracy (%)", 1)


# ---------------------------------------------------------------- follow-up runs (experiments/followup.py)
def _tftb(src, eng):
    """T_f/T_b with the paper's definition."""
    ref = np.mean([r["val"] for r in src["bp"]], 0).min()
    tb, tf = crossing(src["bp"], ref), crossing(src[eng], ref)
    return tf / tb if tf and tb else None


def followup():
    # C1: step cost without the host sync, three batch sizes, spread over repeats.
    f1 = load("f1_runtime_nosync", FOLLOW)
    put("fu.torch", f1["env"]["torch"].split("+")[0])
    allv = []
    for bs, blocks in f1["batch"].items():
        put(f"fu.rt.b{bs}", bs)
        for n, b in blocks.items():
            t = b["times"]
            base, bp = np.array(t["base"]), np.median(np.array(t["bp"]) / np.array(t["base"]))
            for eng in ("jvp", "dual"):
                v = ratio_medians(b, eng)
                q1, q3 = np.percentile((np.array(t[eng]) / base) / bp, [25, 75])
                put(f"fu.rt.b{bs}.{n}.{eng}", f"{v:.2f}", v)
                put(f"fu.rt.b{bs}.{n}.{eng}.iqr", f"{q1:.2f}--{q3:.2f}", [float(q1), float(q3)])
                allv.append((v, eng, bs, n))
            put(f"fu.rt.b{bs}.{n}.reps", str(len(t["bp"])), len(t["bp"]))
    for eng in ("jvp", "dual"):
        vs = [v for v, e, _, _ in allv if e == eng]
        put(f"fu.rt.{eng}.min", f"{min(vs):.2f}", min(vs))
        put(f"fu.rt.{eng}.max", f"{max(vs):.2f}", max(vs))
        put(f"fu.rt.{eng}.below1", str(sum(v < 1 for v in vs)), sum(v < 1 for v in vs))
        put(f"fu.rt.deep.{eng}", f"{np.median([ratio_medians(b, eng) for b in f1['depth'].values()]):.2f}", None)
    put("fu.rt.cells", str(len(allv) // 2), len(allv) // 2)
    put("fu.rt.min", f"{min(v for v, *_ in allv):.2f}", min(v for v, *_ in allv))
    put("fu.rt.max", f"{max(v for v, *_ in allv):.2f}", max(v for v, *_ in allv))

    # C1: MNIST in-place re-timing without the sync (MLP).
    fm = load("f1_mnist_nosync", FOLLOW)
    for key, slug in (("mlp_2e-5", "mlpslow"), ("mlp_2e-4", "mlp")):
        for eng in ("fg_jvp", "fg_dual"):
            v = _tftb(fm[key], eng)
            put(f"fu.mnist.{slug}.tftb.{eng[3:]}", f"{v:.2f}" if v else "n.r.", v)
        for m in ("bp", "fg_jvp"):
            put_ms(f"fu.mnist.{slug}.{m.replace('_', '')}.acc", [r["test_acc"] for r in fm[key][m]], 1, 100)
    # How much removing the sync moved the in-place follow-up time ratios (same settings, same initial weights).
    ch = [abs(NUM[f"fu.mnist.{s}.tftb.{e}"]["raw"] - NUM[f"mnist.{s}.tftb.gpu2.{e}"]["raw"])
          for s in ("mlpslow", "mlp") for e in ("jvp", "dual")]
    put("fu.mnist.maxchange", f"{max(ch):.2f}", max(ch))

    # C2: weight-norm controls, MLP at lr 2e-4 (baselines are the main runs from the same initial weights).
    f2, base = load("f2_norm_control", FOLLOW), load("e03_mnist")["mlp_2e-4"]
    f2["bp_normforced"] = load("f2_norm_first")["bp_normforced"]  # norm target = the forward-gradient run above
    final = lambda runs: [r["val"][-1] for r in runs]  # noqa: E731
    for case, slug in (("bp_noise_fixnorm", "fixnorm"), ("bp_normforced", "forced")):
        runs = f2[case]
        put(f"fu.norm.{slug}.val", f"{np.mean(final(runs)):.2f}", float(np.mean(final(runs))))
        put_ms(f"fu.norm.{slug}.acc", [r["test_acc"] for r in runs], 1, 100)
        put(f"fu.norm.{slug}.norm", f"{np.mean([r['norm'][-1] for r in runs]):.1f}", None)
        put(f"fu.norm.{slug}.runs", str(len(runs)), len(runs))
    paired("fu.forcedfg", "MLP, lr 2e-4: final val. loss, backprop at forward's norm (no noise) vs forward",
           final(f2["bp_normforced"]), final(base["fg_jvp"]), "backprop, norm forced", "forward gradient", "final validation loss")
    paired("fu.forcedfgacc", "MLP, lr 2e-4: test accuracy, backprop at forward's norm (no noise) vs forward",
           [r["test_acc"] * 100 for r in f2["bp_normforced"]], [r["test_acc"] * 100 for r in base["fg_jvp"]],
           "backprop, norm forced", "forward gradient", "test accuracy (%)", 1)
    paired("fu.fixnormbp", "MLP, lr 2e-4: final val. loss, backprop + noise at backprop's norm vs backprop",
           final(f2["bp_noise_fixnorm"]), final(base["bp"]), "backprop + noise, norm held", "backprop", "final validation loss")


def write():
    BUILD.mkdir(parents=True, exist_ok=True)
    for f in (theory, testfns, mnist, runtime, optim, directions, rl, attack, scale, followup):
        f()
    def clean(o):  # strict JSON: NaN/inf become null
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o

    (BUILD / "numbers.json").write_text(json.dumps(clean(dict(values=NUM)), indent=1, allow_nan=False), encoding="utf8")
    tex = [r"% Generated by analysis/make_numbers.py. Do not edit.",
           r"\makeatletter\newcommand{\val}[1]{\@ifundefined{num@#1}{\errmessage{Unknown number #1}}{\csname num@#1\endcsname}}\makeatother"]
    tex += [rf"\expandafter\def\csname num@{k}\endcsname{{{v['text']}}}" for k, v in NUM.items()]
    (BUILD / "numbers.tex").write_text("\n".join(tex) + "\n", encoding="utf8")
    print(f"{len(NUM)} numbers")


if __name__ == "__main__":
    write()
