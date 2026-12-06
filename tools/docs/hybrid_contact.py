"""Figures of the hybrid flux's contact sensor (docs/theory/fluxes.md,
[numerics.hybrid] contact_threshold): a density spot at uniform pressure (a
contact, or a thermal front) advected once across a periodic box, and Sod's
shock tube, each with the Riemann solver, the hybrid flux with the
compression sensor alone, and with the contact sensor and smooth blending.

    python tools/docs/hybrid_contact.py [--compute --mallard build/src/mallard]

--compute runs the cases (2D build, TENO-E 5, about a minute on 2 threads) and
writes hybrid_contact.json next to this script from their last snapshots;
without it the figures read that file, so drawing them needs NumPy and
Matplotlib only.
"""
import argparse
import glob
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "examples" / "sod")]
DATA = Path(__file__).resolve().parent / "hybrid_contact.json"
OUT = ROOT / "docs" / "images" / "theory"

HYBRID = 'convective_flux = "hybrid"\n'
SCHEMES = {
    "riemann": "",
    "compression": HYBRID + "[numerics.hybrid]\ncontact_threshold = 0.0\n",
    "contact": HYBRID + '[numerics.hybrid]\ncontact_threshold = 0.02\nblending = "smooth"\n',
}
LABELS = {"riemann": "Riemann solver", "compression": "compression sensor",
          "contact": "+ contact sensor, smooth"}
COLORS = {"riemann": "muted", "compression": "flame", "contact": "teal"}

COMMON = """
[numerics]
riemann_solver = "HLLC"
time_integrator = "SSPRK3"
{numerics}
[numerics.face_reconstruction]
type = "TENO"
order = 5
[physics]
type = "euler"
units = "nondimensional"
gamma = 1.4
p_ref = 1.0
T_ref = 1.0
rho_ref = 1.0
[output]
check_interval = 100000
[[write_data]]
prefix = "out/s"
format = "vtu"
time_interval = {t}
fields = {fields}
"""

N_SPOT = 64
SPOT = """
[run]
t_stop = 1.0
cfl = 0.5
[mesh]
type = "cartesian"
Nx = {n}
Ny = {n}
Lx = 1.0
Ly = 1.0
[[periodic]]
zones = ["left", "right"]
[[periodic]]
zones = ["bottom", "top"]
[initialize]
type = "analytical"
rho = "(x - 0.5)^2 + (y - 0.5)^2 < 0.04 ? 0.25 : 1.0"
u = ["1.0", "1.0"]
p = "1.0"
"""

N_SOD = 200
SOD = """
[run]
t_stop = 0.2
cfl = 0.5
[mesh]
type = "cartesian_tri"
Nx = {n}
Ny = 2
Lx = 1.0
Ly = 0.01
[initialize]
type = "analytical"
rho = "x < 0.5 ? 1.0 : 0.125"
u = ["0.0", "0.0"]
p = "x < 0.5 ? 1.0 : 0.1"
[[boundaries]]
name = "left"
type = "outlet_extrapolation"
[[boundaries]]
name = "right"
type = "outlet_extrapolation"
[[boundaries]]
name = "bottom"
type = "symmetry"
[[boundaries]]
name = "top"
type = "symmetry"
"""


def run(mallard, toml):
    """Cell centroids and arrays of the last snapshot of a run of toml."""
    from mallard.vtu import read_vtu_cells
    work = Path(tempfile.mkdtemp())
    (work / "input.toml").write_text(toml)
    subprocess.run([str(Path(mallard).resolve()), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=work,
                   check=True, stdout=subprocess.DEVNULL)
    pts, conn, offs, _, arrays = read_vtu_cells(sorted(glob.glob(str(work / "out" / "s_[0-9]*.vtu")))[-1])
    starts = np.concatenate([[0], offs[:-1]])
    centroids = np.array([pts[conn[a:b], :2].mean(axis=0) for a, b in zip(starts, offs)])
    return centroids, arrays


def case(mallard, setup, t, numerics):
    fields = ["RHO", "P"] + (["UPWIND_FRACTION"] if numerics else [])
    return run(mallard, setup + COMMON.format(numerics=numerics, t=t, fields=json.dumps(fields)))


def rounded(a, digits=5):
    return [float(f"{v:.{digits}g}") for v in a]


def compute(mallard):
    from plot_sod import exact_sod
    out = {"spot": {"n": N_SPOT}, "sod": {}}
    for name, numerics in SCHEMES.items():
        c, a = case(mallard, SPOT.format(n=N_SPOT), 1.0, numerics)
        order = np.lexsort((c[:, 0], c[:, 1]))  # row by row, from the bottom
        exact = np.where(((c[:, 0] - 0.5) ** 2 + (c[:, 1] - 0.5) ** 2) < 0.04, 0.25, 1.0)
        entry = {"rho": rounded(a["RHO"][order]), "dp": rounded(np.abs(a["P"][order] - 1.0), 3),
                 "l1": float(np.mean(np.abs(a["RHO"] - exact))), "overshoot": float(a["RHO"].max() - 1.0),
                 "dp_max": float(np.abs(a["P"] - 1.0).max())}
        if numerics:
            entry["upwind"] = rounded(a["UPWIND_FRACTION"][order], 3)
        out["spot"][name] = entry
        c, a = case(mallard, SOD.format(n=N_SOD), 0.2, numerics)
        order = np.argsort(c[:, 0], kind="stable")
        x = c[order, 0]
        # One cell per x: the triangles of the lower row whose centroid is a third of the way up
        row = np.abs(c[order, 1] - 0.005 / 3.0) < 1e-9
        entry = {"x": rounded(x[row]), "rho": rounded(a["RHO"][order][row]),
                 "l1": float(np.mean(np.abs(a["RHO"] - exact_sod(c[:, 0], 0.2))))}
        if numerics:
            entry["upwind"] = rounded(a["UPWIND_FRACTION"][order][row], 3)
        out["sod"][name] = entry
    DATA.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {DATA.name}")


def colorbar(fig, im, ax, text):
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label(text)
    return cb


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return r"%s \times 10^{%d}" % (m, int(e))


def spot(P):
    plt.rcParams["mathtext.fontset"] = "cm"
    d = json.loads(DATA.read_text())["spot"]
    n = d["n"]
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.6), gridspec_kw=dict(wspace=0.32, hspace=0.3))
    for row, name in zip(axes, ("compression", "contact")):
        e = d[name]
        fields = [(np.array(e["rho"]), r"$\rho$", dict(vmin=0.2, vmax=1.1)),
                  (np.log10(np.maximum(np.array(e["dp"]), 1e-7)), r"$\log_{10}\,|p - p_0|$", dict(vmin=-7, vmax=-1)),
                  (np.array(e["upwind"]), r"upwind fraction $\phi$", dict(vmin=0, vmax=1))]
        for ax, (f, text, lim) in zip(row, fields):
            im = ax.imshow(f.reshape(n, n), origin="lower", extent=(0, 1, 0, 1), cmap=P["cmap"], **lim,
                           interpolation="nearest")
            figstyle.bare(ax)
            colorbar(fig, im, ax, text)
        row[0].text(-0.08, 0.5, LABELS[name], rotation=90, ha="right", va="center", transform=row[0].transAxes,
                    color=P["fg"], fontsize=13)
        row[0].text(0.5, -0.05, r"$\max\,\rho - 1 = %s$" % sci(e["overshoot"]), ha="center", va="top",
                    transform=row[0].transAxes, color=P["muted"], fontsize=11)
        row[1].text(0.5, -0.05, r"$\max\,|p - p_0| = %s$" % sci(e["dp_max"]), ha="center", va="top",
                    transform=row[1].transAxes, color=P["muted"], fontsize=11)
    return fig


def sod(P):
    plt.rcParams["mathtext.fontset"] = "cm"
    from plot_sod import exact_sod
    d = json.loads(DATA.read_text())["sod"]
    fig = plt.figure(figsize=(9.8, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], wspace=0.28, hspace=0.25)
    ax = fig.add_subplot(gs[:, 0])
    strips = [fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    xe = np.linspace(0, 1, 2000)
    ax.plot(xe, exact_sod(xe, 0.2), color=P["fg"], lw=1.1, label="exact")
    for name in SCHEMES:
        e = d[name]
        ax.plot(e["x"], e["rho"], "-o", color=P[COLORS[name]], lw=1.3, ms=2.4,
                label=r"%s ($L_1$ = $%s$)" % (LABELS[name], sci(e["l1"])))
    ax.set_xlim(0.6, 0.9)
    ax.set_ylim(0.1, 0.45)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\rho$, $t = 0.2$")
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.0)
    for s, name in zip(strips, ("compression", "contact")):
        e = d[name]
        s.fill_between(e["x"], e["upwind"], step="mid", color=P[COLORS[name]], alpha=0.85, lw=0)
        s.set_xlim(0, 1)
        s.set_ylim(0, 1.05)
        s.set_yticks([0, 1])
        s.set_ylabel(r"$\phi$")
        s.set_title(LABELS[name], fontsize=11, color=P["muted"], loc="left")
        for x in (0.5 + 0.2 * 0.927, 0.5 + 0.2 * 1.752):
            s.axvline(x, color=P["fg"], lw=0.8, ls=":", zorder=3)
    strips[0].set_xticklabels([])
    strips[1].set_xlabel(r"$x$ (dotted: contact, shock)")
    return fig


FIGURES = {"hybrid_contact": spot, "hybrid_contact_sod": sod}


def figures():
    for name, draw in FIGURES.items():
        figstyle.save(name, draw, out=OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true", help="run the cases and write hybrid_contact.json")
    ap.add_argument("--mallard", default=str(ROOT / "build" / "src" / "mallard"), help="2D Mallard executable")
    args = ap.parse_args()
    if args.compute:
        compute(args.mallard)
    figures()


if __name__ == "__main__":
    main()
