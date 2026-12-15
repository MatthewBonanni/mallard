"""Figure of continuity = "C0" ([[write_data]] of the whole mesh): a MUSCL
run on a coarse triangle mesh written per cell (the default, one value per
cell) and as the C0 projection (one value per node, interpolated linearly
across each cell by the viewer).

    python tools/docs/continuous_volumes.py --mallard build/src/mallard
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

import figstyle
from surface_high_order import read_vtk

N = 7
CENTER = (0.5, 0.45)
WIDTH = 0.08
AMPLITUDE = 0.3


def run(mallard, work):
    rho = f"1.0 + {AMPLITUDE} * exp(-((x - {CENTER[0]})^2 + (y - {CENTER[1]})^2) / {WIDTH})"
    sides = "".join(f'[[boundaries]]\nname = "{b}"\ntype = "outlet_extrapolation"\n'
                    for b in ("left", "right", "bottom", "top"))
    writers = "".join(f'[[write_data]]\nprefix = "out/{name}"\nformat = "vtu"\ninterval = 1\n'
                      f'continuity = "{name}"\nfields = ["RHO"]\n' for name in ("discontinuous", "C0"))
    (work / "input.toml").write_text(
        f'[run]\nn_steps = 1\ndt = 1.0e-6\n[mesh]\ntype = "cartesian_tri"\nNx = {N}\nNy = {N}\nLx = 1.0\nLy = 1.0\n'
        f'[initialize]\ntype = "analytical"\nrho = "{rho}"\nu = ["0.0", "0.0"]\np = "1.0"\n{sides}'
        '[physics]\ntype = "euler"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n'
        '[numerics.face_reconstruction]\ntype = "MUSCL"\n'
        f'{writers}[output]\nrun_log = ""\n')
    subprocess.run([mallard, "-i", "input.toml", "--kokkos-num-threads=2"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    return {name: read_vtk(work / "out" / f"{name}_000000.vtu") for name in ("discontinuous", "C0")}


def draw(P, data):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9))
    lo, hi = 1.0, 1.0 + AMPLITUDE
    titles = {"discontinuous": 'One value per cell\ncontinuity = "discontinuous"',
              "C0": 'One value per node: C0 projection\ncontinuity = "C0"'}
    for ax, name in zip(axes, ("discontinuous", "C0")):
        figstyle.bare(ax)
        d = data[name]
        tri = Triangulation(d["Points"][:, 0], d["Points"][:, 1], d["connectivity"].reshape(-1, 3))
        if name == "C0":
            image = ax.tripcolor(tri, d["RHO"], shading="gouraud", cmap=P["cmap"], vmin=lo, vmax=hi)
        else:
            image = ax.tripcolor(tri, facecolors=d["RHO"], cmap=P["cmap"], vmin=lo, vmax=hi)
        ax.triplot(tri, color=P["bg"], lw=0.5, alpha=0.6)
        ax.set_title(titles[name], fontsize=12)
    bar = fig.colorbar(image, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, aspect=40)
    bar.set_label(r"$\rho$")
    bar.outline.set_visible(False)
    return fig


def figures(mallard):
    with tempfile.TemporaryDirectory() as tmp:
        data = run(str(Path(mallard).resolve()), Path(tmp))
    figstyle.save("continuous-volumes", lambda P: draw(P, data))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", required=True, help="2D Mallard executable")
    figures(ap.parse_args().mallard)


if __name__ == "__main__":
    main()
