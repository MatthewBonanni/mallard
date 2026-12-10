"""Sod shock tube: profiles against the exact solution and L1 density errors under refinement, with TENO-E 5
and MUSCL (examples/sod at 100, 200, 400 and 800 cells). `mallard validate sod` runs it."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from common import FIG, PLUM, TEAL, FLAME, example, load, last_snapshot, order, riemann_cell_avg, riemann_exact, run, sub
from mallard import validate

HERE = Path(__file__).resolve().parent
T_END = 0.2


def profile(d):
    c = load(last_snapshot(d, "sod"))
    row = c["y"] < c["y"].min() + 1e-9
    o = np.argsort(c["x"][row])
    return c["x"][row][o], c["RHO"][row][o], c["U_X"][row][o], c["P"][row][o], c["TIME"]


def case(n, recon):
    toml = sub(example("sod"), Nx=n, Ly=4.0 / n, time_interval=T_END, check_interval=100000)
    if recon == "MUSCL":
        toml = toml.replace('type = "TENO"\norder = 5', 'type = "MUSCL"\nlimiter = "venkatakrishnan"')
    return run(f"sod_{recon}_{n}", toml)


def main():
    results = {}
    for recon in ("TENO", "MUSCL"):
        errs = []
        for n in (100, 200, 400, 800):
            c = load(last_snapshot(case(n, recon), "sod"))
            assert abs(c["TIME"] - T_END) < 1e-12
            ex = riemann_cell_avg(np.linspace(0, 1, n + 1), T_END)[0]
            i = np.minimum((c["x"] * n).astype(int), n - 1)
            errs.append(float(np.mean(np.abs(c["RHO"] - ex[i]))))  # all cells: the rows can differ
        results[recon] = errs
    print(json.dumps(results, indent=1))
    for recon, e in results.items():
        print(recon, " ".join(f"{v:.3e}" for v in e), "orders", np.round(order(e), 2))

    x, rho, u, p, _ = profile(case(200, "TENO"))
    xm, rhom, um, pm, _ = profile(case(200, "MUSCL"))
    xe = np.linspace(0, 1, 4001)
    ex = riemann_exact(xe, T_END)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for ax, v, vm, e, lab in zip(axs, (rho, u, p), (rhom, um, pm), ex, (r"$\rho$", "$u$", "$p$")):
        ax.plot(xe, e, color=PLUM, lw=0.9, label="exact")
        ax.plot(xm, vm, "-", color=FLAME, lw=0.8, label="MUSCL, Venkatakrishnan")
        ax.plot(x, v, "o", ms=1.8, color=TEAL, label="TENO-E, order 5", zorder=3)
        ax.set_xlabel("$x$")
        ax.set_title(lab)
        ax.set_xlim(0, 1)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    fig.savefig(FIG / "sod.png")
    json.dump(results, open(FIG / "sod.json", "w"), indent=1)
    return validate.verdict(HERE, {f"{recon.lower()}_l1_{n}": e for recon, errs in results.items()
                                   for n, e in zip((100, 200, 400, 800), errs)})


if __name__ == "__main__":
    sys.exit(main())
