"""Extend learning-rate grids whose best value sat on the edge, and rerun if the best value moves.

Starts from the existing e06 and e07 result files (copy them into FG_RESULTS first), so only the new grid
points and any changed cases are run. Edges found: e06 K=1 and guided at 1e-4 (lowest), e07 forward
gradient and ES at 3e-2 (highest).
"""
from experiments import e06_directions as e06
from experiments import e07_rl as e07
from fg import common

E06_EXTRA = [1e-5, 3e-5]
E07_EXTRA = [1e-1, 3e-1]


def directions(data):
    out = common.load("e06_directions")
    for key, res in out.items():
        if float(res["best_lr"]) != min(e06.GRID):
            continue
        dist, k = key.rsplit("_", 1)
        old = res["best_lr"]
        for lr in E06_EXTRA:
            if str(lr) not in res["grid"]:
                res["grid"][str(lr)] = min(e06.run(dist, int(k), lr, 100, data)["val"])
                common.save("e06_directions", out)
        res["best_lr"] = min(res["grid"], key=res["grid"].get)
        if res["best_lr"] != old and not res.get("rerun"):
            res["runs"], res["rerun"] = [], True
        while len(res["runs"]) < e06.RUNS:
            res["runs"].append(e06.run(dist, int(k), float(res["best_lr"]), len(res["runs"]), data))
            common.save("e06_directions", out)
        print("e06", key, old, "->", res["best_lr"], [r["test_acc"] for r in res["runs"]], flush=True)


def rl():
    out = common.load("e07_rl")
    for method, k in e07.CASES:
        key = f"{method}{k or ''}"
        res = out.get(key)
        if not res:
            continue
        grid = {float(a): b for a, b in res["grid"].items()}
        if res["lr"] != max(grid):
            continue
        old = res["lr"]
        for lr in E07_EXTRA:
            if lr not in grid:
                r = e07.run(method, k, lr, 100)
                grid[lr] = sum(r["ret"][-4:]) / 4
                res["grid"] = {str(a): b for a, b in grid.items()}
                common.save("e07_rl", out)
        # Ties at the maximum return (500) go to the smaller, safer learning rate.
        res["lr"] = max(sorted(grid), key=grid.get)
        if res["lr"] != old and not res.get("rerun"):
            res["runs"], res["rerun"] = [], True
        while len(res["runs"]) < e07.RUNS:
            res["runs"].append(e07.run(method, k, res["lr"], len(res["runs"])))
            common.save("e07_rl", out)
        print("e07", key, old, "->", res["lr"], sum(r["ret"][-1] for r in res["runs"]) / e07.RUNS, flush=True)


def main(data=None):
    directions(data or common.mnist())
    rl()


if __name__ == "__main__":
    main()
