"""Sod shock tube in 3D: every cell of a 200 x 4 x 4 box (input.toml, a 3D build) against the exact solution,
and how far the solution departs from one dimension. `mallard validate sod_3d` runs it."""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from common import FIG, PLUM, TEAL, riemann_cell_avg, riemann_exact
from mallard import validate
from mallard.vtu import read_vtu_cells

HERE = Path(__file__).resolve().parent
N = 200


def main():
    d = Path(validate.run("runs/sod_3d", (HERE / "input.toml").read_text()))
    f = sorted(d.glob("solut/sod_*.vtu"))[-1]
    pts, conn, offs, _, data = read_vtu_cells(str(f))
    starts = np.concatenate([[0], offs[:-1]])
    cx = np.array([pts[conn[a:b], 0].mean() for a, b in zip(starts, offs)])
    t = float(data["TIME"])
    rho, U, p = data["RHO"], data["U"], data["P"]
    i = np.minimum((cx * N).astype(int), N - 1)
    ex = riemann_cell_avg(np.linspace(0, 1, N + 1), t)[0]
    res = dict(time=t, cells=int(len(rho)), L1_rho=float(np.mean(np.abs(rho - ex[i]))),
               max_transverse_velocity=float(np.max(np.abs(U[:, 1:]))),
               max_row_spread_rho=max(float(np.ptp(rho[i == k])) for k in range(N)))
    print(json.dumps(res, indent=1))
    json.dump(res, open(FIG / "sod_3d.json", "w"), indent=1)

    xe = np.linspace(0, 1, 4001)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), constrained_layout=True)
    for ax, v, e, lab in zip(axs, (rho, U[:, 0], p), riemann_exact(xe, t), (r"$\rho$", "$u$", "$p$")):
        ax.plot(xe, e, color=PLUM, lw=0.9, label="exact")
        ax.plot(cx, v, "o", ms=1.6, color=TEAL, label=f"3D, all {len(rho):,} cells", zorder=3)
        ax.set_xlabel("$x$")
        ax.set_title(lab)
        ax.set_xlim(0, 1)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    fig.savefig(FIG / "sod_3d.png")
    return validate.verdict(HERE, {"l1_rho": res["L1_rho"], "transverse_velocity": res["max_transverse_velocity"],
                                   "cross_section_spread": res["max_row_spread_rho"]})


if __name__ == "__main__":
    sys.exit(main())
