"""Figure of the LES subgrid dispersion of tracers, in the particles page of the
user guide (docs/images/guide/).

    python tools/docs/particle_dispersion.py --mallard build/src/mallard

From examples/couette_dispersion (a 2D build, a second on 2 CPU threads):
LES of Couette flow, whose Smagorinsky eddy viscosity is uniform. Left, the
tracers at t = 12: the cloud released by the centerline and the two plumes
of one nozzle, with and without subgrid dispersion. Right, the cloud's
variance across the flow from its probe against the exact variance of the
model's Ornstein-Uhlenbeck subgrid velocity started at rest, and the
diffusion 2 D t of the LES's subgrid diffusivity D = nu_t / Sc_t it tends to.
Positions are read from the run's restart file (tools/mallard/restart.py).
"""
import argparse
import csv
import functools
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mallard import restart  # noqa: E402

# The example's flow: wall speed, Smagorinsky constant, cell size, Sc_t; the model's C_k
U, C_S, DELTA, SC_T, C_K = 0.2, 0.17, 1.0 / 16, 0.9, 0.094


def scales():
    """sigma^2, T and D of the uniform eddy viscosity (C_S Delta)^2 du/dy."""
    nu_t = (C_S * DELTA) ** 2 * 2 * U
    sigma2 = 2.0 / 3.0 * (nu_t / (C_K * DELTA)) ** 2
    return sigma2, nu_t / (SC_T * sigma2), nu_t / SC_T


@functools.cache
def couette_run(binary):
    work = Path(tempfile.mkdtemp())
    (work / "input.toml").write_text((ROOT / "examples" / "couette_dispersion" / "input.toml").read_text())
    subprocess.run([str(binary), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    with open(work / "particle_probe_cloud.csv") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    probe = {name: np.array([float(r[k]) for r in rows[1:]]) for k, name in enumerate(rows[0])}
    r = restart.read(str(sorted(work.glob("tracers_*.restart"))[-1]))
    x = np.asarray(r.arrays["PARTICLE_X"], dtype=float).reshape(-1, 2)
    dispersed = np.asarray(r.arrays["PARTICLE_SGS"], dtype=float) != 0
    return probe, x, dispersed


def particle_dispersion(P, args):
    probe, x, dispersed = couette_run(args.mallard)
    fig = plt.figure(figsize=(11.0, 4.0))
    a = fig.add_axes([0.02, 0.12, 0.52, 0.76])
    b = fig.add_axes([0.64, 0.14, 0.34, 0.74])
    plume = x[:, 1] > 0.7
    groups = [(dispersed & ~plume, P["teal"], "cloud, with subgrid dispersion"),
              (dispersed & plume, P["flame"], "plume, with"),
              (~dispersed, P["plum"], "plume, without")]
    for mask, color, name in groups:
        a.plot(x[mask, 0], x[mask, 1], "o", ms=1.4, color=color, mec="none", label=name, rasterized=True)
    for y, u in [(0.0, -U), (1.0, U)]:
        a.plot([0, 2], [y, y], color=P["line"], lw=2)
        a.annotate("", xy=(1.0 + 1.2 * u, y + (0.06 if y == 0 else -0.06)),
                   xytext=(1.0, y + (0.06 if y == 0 else -0.06)),
                   arrowprops=dict(arrowstyle="->", color=P["muted"], lw=1.2))
    a.set_xlim(0, 2)
    a.set_ylim(-0.02, 1.02)
    a.set_aspect("equal")
    a.axis("off")
    a.legend(loc="center right", bbox_to_anchor=(1.0, 0.34), fontsize=10, markerscale=5, handletextpad=0.3)
    a.set_title("tracers at t = 12, walls moving at ∓0.2", fontsize=12)

    sigma2, T, D = scales()
    t = probe["t"]
    keep = t > 0
    b.loglog(t[keep], probe["STD_y"][keep] ** 2, "o", ms=3.5, color=P["teal"], mec="none",
             label="Mallard, 4000 tracers")
    s = np.geomspace(t[keep][0], t[-1], 200)
    e = np.exp(-s / T)
    b.loglog(s, sigma2 * T * T * (2 * s / T - 3 + 4 * e - e * e), color=P["fg"], lw=1.2,
             label="Ornstein-Uhlenbeck, from rest")
    b.loglog(s, 2 * D * s, color=P["muted"], lw=1.0, ls=":", label=r"$2 D t$, $D = \nu_t / Sc_t$")
    at_T = sigma2 * T * T * (2 - 3 + 4 * np.exp(-1) - np.exp(-2))
    b.plot([T, T], [1e-8, at_T], color=P["mesh"], lw=0.8, zorder=0)
    b.text(T * 1.08, 2e-8, "$T$", color=P["muted"], fontsize=11)
    b.set_xlabel("t")
    b.set_ylabel(r"variance of $y$ across the flow")
    b.set_xlim(t[keep][0] * 0.9, t[-1] * 1.1)
    b.set_ylim(1e-8, 1e-1)
    b.legend(loc="upper left", fontsize=10)
    return fig


GUIDE_RUNS = {"particle_dispersion": particle_dispersion}


def figures(mallard=None, names=None):
    if not mallard:
        return
    args = argparse.Namespace(mallard=str(Path(mallard).resolve()))
    for name, draw in GUIDE_RUNS.items():
        if not names or name in names:
            figstyle.save(name, lambda P, draw=draw: draw(P, args))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", required=True, help="2D Mallard executable")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    figures(args.mallard, args.names)


if __name__ == "__main__":
    main()
