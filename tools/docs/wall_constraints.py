"""Figures of the TENO-E wall constraints at curved walls (docs/design/curved_boundaries.md):
the steady vortex between circular slip walls (tools/dev/curved_convergence.py), with the
constraints (the default) and without them (curved_wall_constraints = false, whose stencils
reaching the walls fit at most curved_wall_degree = 3, the results of releases before them).

- convergence: largest density error at t = 12 against n_r (quadrilaterals, M = 0.5),
  orders 3-6;
- stability: largest density drift against time, n_r = 6, M = 0.8, orders 5 and 6
  fitting their full degree up to the walls (curved_wall_degree = order - 1), with and
  without the constraints.

    python tools/docs/wall_constraints.py [--compute --mallard build/src/mallard [--runs DIR]]

--compute runs the cases into DIR (resuming those whose results.json holds them; the
convergence to n_r = 64 takes about 8 h on 2 threads) and writes wall_constraints.json
next to this script; without it the figures read that file.
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle
from figstyle import label

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "wall_constraints.json"
OUT = ROOT / "docs" / "images" / "theory"
ORDERS = (3, 4, 5, 6)
LEVELS = (8, 16, 32, 64)
VARIANTS = {"constrained": "", "capped": "curved_wall_constraints = false"}
STABILITY_ORDERS = (5, 6)
STABILITY = dict(level=6, mach=0.8, t_stop=12.0, snapshots=12)


def convergence(mallard, runs, args):
    """Run tools/dev/curved_convergence.py; return its results."""
    cmd = [sys.executable, str(ROOT / "tools" / "dev" / "curved_convergence.py"), str(runs), "--mallard", mallard,
           "--geometry", "curved", "--threads", str(args["threads"])]
    for key in ("orders", "levels"):
        cmd += [f"--{key}"] + [str(v) for v in args[key]]
    for key in ("mach", "t_stop", "snapshots"):
        if key in args:
            cmd += [f"--{key.replace('_', '-')}", str(args[key])]
    if args.get("extra"):
        cmd += ["--extra", args["extra"]]
    subprocess.run(cmd, check=True)
    return json.loads((Path(runs) / "results.json").read_text())


def compute(mallard, runs, threads):
    d = dict(convergence={}, stability={})
    for name, extra in VARIANTS.items():
        rows = convergence(mallard, Path(runs) / name, dict(orders=ORDERS, levels=LEVELS, mach=0.5, threads=threads,
                                                            extra=extra))
        d["convergence"][name] = [dict(order=r["order"], level=r["level"], L1=r["L1"], Linf=r["Linf"])
                                  for r in rows if not r["failed"] and r["level"] in LEVELS]
    for name, extra in (("constrained", ""), ("unconstrained", "curved_wall_constraints = false")):
        d["stability"][name] = []
        for order in STABILITY_ORDERS:
            line = f"curved_wall_degree = {order - 1}" + (f"\\n{extra}" if extra else "")
            rows = convergence(mallard, Path(runs) / f"stability_{name}_o{order}",
                               dict(orders=[order], levels=[STABILITY["level"]], mach=STABILITY["mach"],
                                    t_stop=STABILITY["t_stop"], snapshots=STABILITY["snapshots"], threads=threads,
                                    extra=line))
            r = rows[0]
            d["stability"][name].append(dict(order=order, failed=r["failed"], history=r.get("history", [])))
    d["setup"] = dict(levels=LEVELS, stability=STABILITY)
    DATA.write_text(json.dumps(d, indent=1) + "\n")


def draw(P, d):
    plt.rcParams["mathtext.fontset"] = "cm"
    cmap = plt.get_cmap(P["cmap"])
    color = {o: cmap(0.12 + 0.72 * k / (len(ORDERS) - 1)) for k, o in enumerate(ORDERS)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw=dict(wspace=0.3))
    for name, style in (("capped", "--"), ("constrained", "-")):
        for order in ORDERS:
            rows = sorted((r for r in d["convergence"][name] if r["order"] == order), key=lambda r: r["level"])
            n = np.array([r["level"] for r in rows], float)
            e = np.array([r["Linf"] for r in rows])
            ax.loglog(n, e, style, marker="o" if name == "constrained" else None, ms=4, color=color[order])
            if name == "constrained":
                rate = math.log(e[-2] / e[-1]) / math.log(n[-1] / n[-2])
                label(ax, n[-1] * 1.1, e[-1], f"{rate:.1f}", P, color=color[order], size=11, ha="left")
    for order in ORDERS:
        ax.plot([], [], "-", color=color[order], label=f"order {order}")
    ax.plot([], [], "-", color=P["muted"], label="wall constraints")
    ax.plot([], [], "--", color=P["muted"], label=r"none, degree $\leq 3$ at the walls")
    ax.set_xticks(LEVELS)
    ax.set_xticklabels([str(v) for v in LEVELS])
    ax.minorticks_off()
    ax.set_xlim(6.5, 90)
    ax.set_xlabel(r"cells across the annulus $n_r$ ($n_r \times 16 n_r$)")
    ax.set_ylabel(r"$\max_i |\bar\rho_i(12) - \bar\rho_i(0)|$")
    ax.set_title("convergence, $M = 0.5$ (last rates)", fontsize=13)
    ax.legend(loc="lower left", fontsize=10.5)
    s = d["setup"]["stability"]
    t = s["t_stop"] / s["snapshots"] * np.arange(1, s["snapshots"] + 1)
    for name, style in (("unconstrained", "--"), ("constrained", "-")):
        for r in d["stability"][name]:
            h = np.array(r["history"])
            bx.semilogy(t[:len(h)], h, style, color=color[r["order"]])
    for order in STABILITY_ORDERS:
        bx.plot([], [], "-", color=color[order], label=f"order {order}, degree {order - 1}")
    bx.plot([], [], "-", color=P["muted"], label="wall constraints")
    bx.plot([], [], "--", color=P["muted"], label="none")
    bx.set_xlim(0, s["t_stop"])
    bx.set_xlabel(r"$t$")
    bx.set_ylabel("largest density drift")
    bx.set_title(rf"full degree at the walls, $n_r = {s['level']}$, $M = {s['mach']}$", fontsize=13)
    bx.legend(loc="center right", fontsize=10.5)
    return fig


def figures():
    d = json.loads(DATA.read_text())
    figstyle.save("curved_wall_constraints", lambda P: draw(P, d), out=OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard")
    ap.add_argument("--runs")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.compute:
        if not args.mallard:
            ap.error("--compute needs --mallard")
        mallard = str(Path(args.mallard).resolve())
        if args.runs:
            compute(mallard, args.runs, args.threads)
        else:
            with tempfile.TemporaryDirectory() as runs:
                compute(mallard, runs, args.threads)
    figures()


if __name__ == "__main__":
    main()
