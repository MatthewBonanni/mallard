"""Figure of continuity = "C0" ([[write_data]] of an isosurface): the same
isocurve of a MUSCL run on a coarse triangle mesh, written exactly per cell
(the default) and smoothed by the C0 projection, against the exact isocurve.

    python tools/docs/continuous_surfaces.py --mallard build/src/mallard
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle
from surface_high_order import read_vtk

N = 7
CENTER = (0.5, 0.45)
WIDTH = 0.08
AMPLITUDE = 0.3
LEVEL = 1.15


def run(mallard, work):
    rho = f"1.0 + {AMPLITUDE} * exp(-((x - {CENTER[0]})^2 + (y - {CENTER[1]})^2) / {WIDTH})"
    sides = "".join(f'[[boundaries]]\nname = "{b}"\ntype = "outlet_extrapolation"\n'
                    for b in ("left", "right", "bottom", "top"))
    writers = "".join(f'[[write_data]]\nprefix = "out/{name}"\nformat = "vtu"\ninterval = 1\n'
                      f'continuity = "{name}"\nregion = {{type = "isosurface", field = "RHO", value = {LEVEL}}}\n'
                      'fields = ["RHO"]\n' for name in ("discontinuous", "C0"))
    writers += '[[write_data]]\nprefix = "out/flow"\nformat = "vtu"\ninterval = 1\nfields = ["RHO"]\n'
    (work / "input.toml").write_text(
        f'[run]\nn_steps = 1\ndt = 1.0e-6\n[mesh]\ntype = "cartesian_tri"\nNx = {N}\nNy = {N}\nLx = 1.0\nLy = 1.0\n'
        f'[initialize]\ntype = "analytical"\nrho = "{rho}"\nu = ["0.0", "0.0"]\np = "1.0"\n{sides}'
        '[physics]\ntype = "euler"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n'
        '[numerics.face_reconstruction]\ntype = "MUSCL"\n'
        f'{writers}[output]\nrun_log = ""\n')
    subprocess.run([mallard, "-i", "input.toml", "--kokkos-num-threads=2"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    data = {name: read_vtk(work / "out" / f"{name}_000000.vtp") for name in ("discontinuous", "C0")}
    data["mesh"] = read_vtk(work / "out" / "flow_000000.vtu")
    return data


def segments(data):
    ids = data["connectivity"].reshape(-1, 2)
    return data["Points"][ids]


def draw(P, data):
    plt.rcParams.update({"mathtext.fontset": "cm", "svg.fonttype": "path"})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    theta = np.linspace(0, 2 * np.pi, 400)
    r = np.sqrt(WIDTH * np.log(AMPLITUDE / (LEVEL - 1.0)))
    lo, hi = CENTER[0] - 1.35 * r, CENTER[0] + 1.35 * r
    titles = {"discontinuous": 'Exact per cell\ncontinuity = "discontinuous"',
              "C0": 'Smoothed: C0 projection\ncontinuity = "C0"'}
    for ax, name in zip(axes, ("discontinuous", "C0")):
        figstyle.bare(ax)
        mesh, start = data["mesh"], 0
        for end in mesh["offsets"]:
            corners = mesh["Points"][mesh["connectivity"][start:end]]
            ax.fill(*corners.T, facecolor="none", edgecolor=P["mesh"], lw=0.7, zorder=0)
            start = end
        ax.plot(CENTER[0] + r * np.cos(theta), CENTER[1] + r * np.sin(theta), color=P["muted"], lw=1.2,
                ls=(0, (4, 3)), zorder=1)
        color = P["flame"] if name == "discontinuous" else P["teal"]
        for a, b in segments(data[name]):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=2.4, solid_capstyle="butt", zorder=2)
            ax.plot([a[0], b[0]], [a[1], b[1]], "o", ms=3.2, color=color, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(CENTER[1] - 1.35 * r, CENTER[1] + 1.35 * r)
        ax.set_title(titles[name], fontsize=12)
    handles = [plt.Line2D([], [], color=P["flame"], lw=2.4, marker="o", ms=3.2),
               plt.Line2D([], [], color=P["teal"], lw=2.4, marker="o", ms=3.2),
               plt.Line2D([], [], color=P["muted"], lw=1.2, ls=(0, (4, 3)))]
    labels = ["each cell's linear reconstruction, cut on its own",
              "node averages of the reconstructions, cut once",
              r"exact isocurve, $\rho = %.2f$" % LEVEL]
    fig.legend(handles, labels, frameon=False, fontsize=11, loc="lower center", ncol=1, bbox_to_anchor=(0.5, -0.12))
    return fig


def figures(mallard):
    with tempfile.TemporaryDirectory() as tmp:
        data = run(str(Path(mallard).resolve()), Path(tmp))
    figstyle.save("continuous-surfaces", lambda P: draw(P, data))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", required=True, help="2D Mallard executable")
    figures(ap.parse_args().mallard)


if __name__ == "__main__":
    main()
