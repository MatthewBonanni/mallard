"""Figures of TENO central polynomials constrained at curved walls
(docs/design/curved_boundaries.md, docs/guide/numerics.md): the steady vortex
between circular slip walls (tools/dev/curved_convergence.py, Mach 0.5 at the
inner wall, quadrilateral O-grids of n_r x 16 n_r cells, HLLC, SSPRK3, CFL 0.4,
t = 12), whose density error at t = 12 is the scheme's.

- constrained_walls_convergence: the L1 and max density errors of TENO5 and
  TENO6 against n_r, with the default degree cap at the walls
  (curved_wall_degree = 3), with the cap and constrained_walls, and constrained
  at the full degree (curved_wall_degree = 5); the full degree without the
  constraint grows in time.
- constrained_walls_error: the density error of TENO5 at n_r = 16 over a
  sector of the annulus, capped and unconstrained, and constrained at the full
  degree.

    python tools/docs/constrained_walls.py [--compute --mallard build/src/mallard [--runs DIR] [--threads 2] [--jobs 1]]

--compute runs the cases (a few hours on 2 threads; with --runs, cases already
there are kept) and writes
constrained_walls.json next to this script; without it the figures read that
file, so drawing them needs NumPy and Matplotlib only.
"""
import argparse
import json
import math
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LogNorm

import figstyle

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "constrained_walls.json"
MACH = 0.5
ORDERS = (5, 6)
LEVELS = (8, 16, 32, 64)
MAP_LEVEL = 16
SECTOR = math.pi / 8
# name: extra TOML of [numerics.face_reconstruction], and whether to run every level
VARIANTS = {
    "capped": ("", True),
    "capped_constrained": ("constrained_walls = true", True),
    "constrained": ("constrained_walls = true\ncurved_wall_degree = 5", True),
    "unconstrained": ("curved_wall_degree = 5", False),
}
LABELS = {
    "capped": "degree 3 at the walls (default)",
    "capped_constrained": "degree 3, constrained",
    "constrained": "full degree, constrained",
    "unconstrained": "full degree, unconstrained",
}


def cell_errors(case_dir):
    """Cell polygons and density errors at the last snapshot, of the cells in the sector."""
    sys.path.insert(0, str(ROOT / "tools"))
    from mallard.vtu import read_vtu_cells

    solut = Path(case_dir) / "solut"
    files = sorted(f for f in os.listdir(solut) if f.endswith(".vtu") and "_" in f and "high_order" not in f)
    first = read_vtu_cells(str(solut / files[0]))
    last = read_vtu_cells(str(solut / files[-1]))
    points, conn, offsets = first[0], first[1], first[2]
    err = np.abs(last[4]["RHO"] - first[4]["RHO"])
    polygons, errors = [], []
    start = 0
    for c, end in enumerate(offsets):
        p = points[conn[start:end], :2]
        start = end
        theta = math.atan2(p[:, 1].mean(), p[:, 0].mean())
        if 0.0 <= theta <= SECTOR:
            polygons.append(p.tolist())
            errors.append(float(err[c]))
    return polygons, errors


def compute(mallard, runs, threads, jobs):
    """Runs every case, jobs at a time, finest first; a case whose result.json is in runs is not run again."""
    sys.path.insert(0, str(ROOT / "tools" / "dev"))
    import curved_convergence as cc

    tasks = [(name, extra, order, level) for name, (extra, every_level) in VARIANTS.items() for order in ORDERS
             for level in (LEVELS if every_level else LEVELS[:2])]

    def run(task):
        name, extra, order, level = task
        case_dir = Path(runs) / f"{name}_o{order}_n{level}"
        result = case_dir / "result.json"
        if result.exists():
            return json.loads(result.read_text())
        args = argparse.Namespace(mallard=str(Path(mallard).resolve()), triangles=False, jitter=0.0, t_stop=12.0,
                                  cfl=0.4, mach=MACH, threads=threads, launcher="", extra=extra.replace("\n", "\\n"))
        r = cc.run_case(str(case_dir), args, order, level, "curved")
        if r["failed"]:
            raise RuntimeError(f"{case_dir} failed: see its log.txt")
        print(f"{name} order {order} n_r = {level}: L1 {r['L1']:.3e}, Linf {r['Linf']:.3e}", flush=True)
        result.write_text(json.dumps(r) + "\n")
        return r

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        ordered = sorted(tasks, key=lambda t: -t[3])
        results = dict(zip(ordered, pool.map(run, ordered)))
    cases, maps = [], {}
    for task in tasks:
        name, _, order, level = task
        r = results[task]
        cases.append(dict(variant=name, order=order, level=level, L1=r["L1"], Linf=r["Linf"]))
        if order == 5 and level == MAP_LEVEL and name in ("capped", "constrained"):
            polygons, errors = cell_errors(Path(runs) / f"{name}_o{order}_n{level}")
            maps[name] = dict(polygons=polygons, errors=errors)
    DATA.write_text(json.dumps(dict(mach=MACH, t_stop=12.0, cases=cases, maps=maps)) + "\n")


def colors(P):
    """Viridis samples, lighter on the dark theme so that the darkest still reads on its background."""
    v = plt.get_cmap("viridis")
    stops = (0.05, 0.38, 0.62, 0.88) if P["name"] == "light" else (0.3, 0.5, 0.7, 0.92)
    return dict(zip(("capped", "capped_constrained", "constrained", "unconstrained"), map(v, stops)))


def math_style():
    """Computer Modern math, with every glyph drawn as a path: SVG text cannot name the CM fonts."""
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["svg.fonttype"] = "path"


def spread(ax, labels, gap=15.0):
    """Slope labels (x, y, text, color) to the right of their points, pushed apart vertically to gap points."""
    fig = ax.figure
    fig.canvas.draw()
    to_points = 72.0 / fig.dpi
    rows = sorted(((ax.transData.transform((x, y))[1] * to_points, x, y, text, color)
                   for x, y, text, color in labels))
    placed = []
    for y_pt, *_ in rows:
        placed.append(max(y_pt, placed[-1] + gap) if placed else y_pt)
    shift = (sum(r[0] for r in rows) - sum(placed)) / len(rows)
    for (y_pt, x, y, text, color), y_new in zip(rows, placed):
        ax.annotate(text, (x, y), xytext=(6, y_new + shift - y_pt), textcoords="offset points", color=color,
                    fontsize=12, va="center")


def draw_convergence(P, d):
    math_style()
    color = colors(P)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, order in zip(axes, ORDERS):
        labels = []
        for name in VARIANTS:
            rows = sorted((c for c in d["cases"] if c["variant"] == name and c["order"] == order),
                          key=lambda c: c["level"])
            n = np.array([c["level"] for c in rows], float)
            e = np.array([c["L1"] for c in rows])
            style = "s--" if name == "unconstrained" else "o-"
            ax.loglog(n, e, style, color=color[name], label=LABELS[name])
            if name != "unconstrained":
                rate = math.log(e[-2] / e[-1]) / math.log(n[-1] / n[-2])
                labels.append((n[-1], e[-1], f"{rate:.1f}", color[name]))
        ref = np.array([LEVELS[1], LEVELS[-1]], float)
        e0 = min(c["L1"] for c in d["cases"] if c["order"] == order and c["level"] == LEVELS[1]) * 0.25
        ax.loglog(ref, e0 * (ref / ref[0]) ** -order, ":", color=P["muted"], lw=1.2)
        ax.text(ref[-1] * 0.8, e0 * (ref[-1] / ref[0]) ** -order * 0.45, f"$h^{{{order}}}$", color=P["muted"],
                fontsize=13, ha="center")
        ax.set_xticks(LEVELS)
        ax.set_xticklabels([str(n) for n in LEVELS])
        ax.minorticks_off()
        ax.set_xlim(6.5, 90)
        ax.set_xlabel(r"radial cells $n_r$")
        ax.set_title(f"TENO{order}", fontsize=13)
        spread(ax, labels)
    axes[0].set_ylabel(r"$L_1$ density error at $t = 12$")
    axes[0].legend(loc="upper right", fontsize=11)
    return fig


def draw_error(P, d):
    math_style()
    maps = d["maps"]
    lo = max(1e-12, min(min(m["errors"]) for m in maps.values()))
    hi = max(max(m["errors"]) for m in maps.values())
    norm = LogNorm(vmin=max(lo, hi * 1e-5), vmax=hi)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw=dict(wspace=0.05))
    titles = {"capped": "degree 3 at the walls (default)", "constrained": "full degree, constrained"}
    for ax, name in zip(axes, ("capped", "constrained")):
        m = maps[name]
        pc = PolyCollection([np.array(p) for p in m["polygons"]], array=np.maximum(m["errors"], norm.vmin),
                            cmap=P["cmap"], norm=norm, edgecolors="face", linewidths=0.3)
        ax.add_collection(pc)
        ax.autoscale_view()
        figstyle.bare(ax)
        ax.set_title(titles[name], fontsize=13)
        ax.text(1.0, -0.03, "inner wall", color=P["muted"], fontsize=11, ha="center", va="top")
        ax.text(1.384, -0.03, "outer wall", color=P["muted"], fontsize=11, ha="center", va="top")
    cb = fig.colorbar(pc, ax=axes, fraction=0.035, pad=0.02)
    cb.set_label(r"$|\bar{\rho} - \bar{\rho}_\mathrm{exact}|$ at $t = 12$")
    cb.outline.set_edgecolor(P["muted"])
    return fig


def figures():
    d = json.loads(DATA.read_text())
    figstyle.save("constrained_walls_convergence", lambda P: draw_convergence(P, d))
    figstyle.save("constrained_walls_error", lambda P: draw_error(P, d))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard")
    ap.add_argument("--runs")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=1, help="cases run at a time")
    args = ap.parse_args()
    if args.compute:
        if not args.mallard:
            ap.error("--compute needs --mallard")
        if args.runs:
            compute(args.mallard, args.runs, args.threads, args.jobs)
        else:
            with tempfile.TemporaryDirectory() as runs:
                compute(args.mallard, runs, args.threads, args.jobs)
    figures()


if __name__ == "__main__":
    main()
