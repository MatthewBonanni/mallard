"""Figure of examples/particle_clustering (docs/guide/particles.md, Accuracy): particles of two
Stokes numbers in a slab of the box over the vorticity, their radial distribution functions, and
the exponent c1 of the power law g ~ (eta / r)^c1 against the Stokes number, beside the DNS of
Ireland, Bragg & Collins (2016).

    python tools/docs/particle_clustering.py [--compute RUN_DIR]

--compute reads a run of examples/particle_clustering/input.toml (its restart snapshots, which carry
the particles, and integrals.csv) with the example's particle_clustering.py and writes
particle_clustering.json next to this script; without it the figure reads that file, so drawing it
needs NumPy and Matplotlib only.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

import figstyle

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "particle_clustering"
DATA = Path(__file__).resolve().parent / "particle_clustering.json"
SLAB_ST = (0.06, 0.5)


def compute(run_dir):
    sys.path[:0] = [str(EXAMPLE), str(ROOT / "tools")]
    import particle_clustering as pc
    from mallard import restart

    s, rows, curves = pc.analyze(run_dir)
    last = max(r["t_over_tau"] for r in rows)
    final = [c for c in curves if abs(c["t_over_tau"] - last) < 1e-9]
    f = sorted(glob.glob(str(Path(run_dir) / "restart" / "clustering_*.restart")))[-1]
    r = restart.read(f)
    nx, ny, nz = s["n"]
    w = np.sqrt(pc.enstrophy_cells(r, s)).reshape(nx, ny, nz)
    k0 = nz // 2
    h = s["L"] / nz
    z0 = (k0 + 0.5) * h
    x = np.mod(r.arrays["PARTICLE_X"].reshape(-1, 3), s["L"])
    d = r.arrays["PARTICLE_D"]
    slab = []
    for st in SLAB_ST:
        row = min((q for q in rows if abs(q["t_over_tau"] - last) < 1e-9), key=lambda q: abs(np.log(q["St"] / st)))
        sel = np.isclose(d, row["d"], rtol=1e-6) & (np.abs(x[:, 2] - z0) < h)
        slab.append(dict(St=row["St"], x=np.round(x[sel, 0], 4).tolist(), y=np.round(x[sel, 1], 4).tolist()))
    out = dict(L=s["L"], t_over_tau=last, rows=rows,
               curves=[dict(St=c["St"], r_over_eta=np.round(c["r_over_eta"], 4).tolist(),
                            g=np.round(c["g"], 4).tolist()) for c in final],
               vorticity=np.round(w[:, :, k0].T / w.mean(), 3).tolist(), slab=slab)
    DATA.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {DATA}")


def reference():
    lines = [ln for ln in open(EXAMPLE / "reference" / "ireland2016_c1.csv") if not ln.startswith("#")]
    names = lines[0].strip().split(",")
    data = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])
    return names, data


def draw(P):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import NullFormatter, ScalarFormatter

    data = json.loads(DATA.read_text())
    L = data["L"]
    fig = plt.figure(figsize=(11.5, 10.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.8], hspace=0.18, wspace=0.42)
    w = np.array(data["vorticity"])
    for i, s in enumerate(data["slab"]):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(w, origin="lower", extent=(0, L, 0, L), cmap="Greys" if P["name"] == "light" else "Greys_r",
                  norm=Normalize(0, 3), interpolation="bicubic")
        ax.scatter(s["x"], s["y"], s=2.5, color=P["flame"], linewidths=0)
        figstyle.bare(ax)
        ax.set_title(f"St = {s['St']:.2f}: {len(s['x'])} particles in a slab one cell thick",
                     color=P["fg"], fontsize=12)
    ax = fig.add_subplot(gs[1, 0])
    colors = plt.get_cmap(P["cmap"])(np.linspace(0.05, 0.9, len(data["curves"])))
    for c, col in zip(data["curves"], colors):
        r, g = np.array(c["r_over_eta"]), np.array(c["g"])
        ok = g > 0
        ax.plot(r[ok], g[ok], color=col, label=f"{c['St']:.2f}")
    ax.axvspan(0.75, 2.75, color=P["faint"], zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("r / η")
    ax.set_ylabel("radial distribution function g")
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0.9, 6.5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.legend(title="St", ncol=2, loc="upper right", fontsize=10, title_fontsize=11, handlelength=1.2,
              columnspacing=0.8)
    ax.set_title(f"t / τ = {data['t_over_tau']:.0f}; fit range shaded", fontsize=12)
    ax = fig.add_subplot(gs[1, 1])
    names, ref = reference()
    ax.fill_between(ref[:, 0], ref[:, 1:].min(axis=1), ref[:, 1:].max(axis=1), color=P["faint"], lw=0)
    ax.plot(ref[:, 0], ref[:, 1], color=P["muted"], lw=1.6, label="DNS, Re$_λ$ = 88")
    rows = data["rows"]
    times = sorted({round(q["t_over_tau"], 6) for q in rows if q["t_over_tau"] >= 2 - 1e-6})
    marks = ["o", "s", "^", "D", "v"]
    hues = [P["teal"], P["plum"], P["flame"], P["blue"], P["green"]]
    for k, t in enumerate(times):
        sel = [q for q in rows if abs(q["t_over_tau"] - t) < 1e-6]
        ax.plot([q["St"] for q in sel], [q["c1"] for q in sel], marks[k % 5], ms=6, mfc="none",
                color=hues[k % 5], mew=1.4, label=f"Mallard, t / τ = {t:g}")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 8)
    ax.set_ylim(0, 0.95)
    ax.set_xlabel("St = τ$_p$ / τ$_η$")
    ax.set_ylabel("$c_1$ of g ≈ $c_0$ (η / r)$^{c_1}$")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.02), fontsize=10, handlelength=1.2)
    ax.set_title("Re$_λ$ = 88 to 597 shaded", fontsize=12)
    return fig


def figures():
    figstyle.save("particle_clustering", draw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", metavar="RUN_DIR")
    args = ap.parse_args()
    if args.compute:
        compute(args.compute)
    figures()


if __name__ == "__main__":
    main()
