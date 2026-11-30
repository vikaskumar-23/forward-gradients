"""Does the auto step (alpha / tr H) still beat Adam at equal wall-clock time?

e05 compared them per iteration, but each auto step nests a second jvp and costs about 2.5x a forward
Adam step. Here forward Adam gets 2.5x the iterations, at its tuned lr from e05, and both logs are
compared against time.
"""
from experiments import e05_optimizers as e05
from fg import common, models

CASES = {
    # model: (make, Adam lr tuned in e05, auto alpha tuned in e05)
    "mlp": (models.mlp, 3e-4, 0.1),
    "cnn": (models.cnn, 3e-4, 0.1),
}
ITERS = dict(adam=25000, auto=10000)
RUNS = 1


def main(data=None, n_runs=RUNS):
    data = data or common.mnist()
    out = common.load("e10_walltime", {})
    for name, (make, lr, alpha) in CASES.items():
        for opt, step in (("adam", lr), ("auto", alpha)):
            e05.ITERS = ITERS[opt]
            runs = out.setdefault(name, {}).setdefault(opt, [])
            for s in range(len(runs), n_runs):
                runs.append(e05.run(make, "fg", opt, step, s, data))
                r = runs[-1]
                print(name, opt, s, f"acc {r['test_acc']:.4f} time {r['time'][-1]:.1f}", flush=True)
                common.save("e10_walltime", out)


if __name__ == "__main__":
    main()
