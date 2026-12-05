"""Validation of the Lebesgue-constant criterion of the TENO-E central stencils
(docs/design/lebesgue_stencils.md): the Lebesgue constants of the stencils the
setup chooses, and accuracy, stability and stencil size against the bound.

    python tools/docs/lebesgue.py --test build-3/test/mallard-test3d none/mallard-test3d --bounded b10/mallard-test3d ...
    python tools/docs/lebesgue.py            # redraw from lebesgue.json

The studies are the DISABLED_Verification/Lebesgue* tests of test/lebesgue_test.cpp,
which write one JSON line per case to $MALLARD_LEBESGUE_STUDY, with the bound the
build was compiled with:

- LebesgueStudy: each cell's Lebesgue constant and central stencil size on a box
  with symmetry walls (4^3 blocks in 3D, 10^2 in 2D; the 3D jittered tetrahedra
  and the 2D jittered mixed mesh of test/gmsh_fixtures.h), and the largest
  face-value error of a smooth field there and on twice as many cells per side;
- LebesgueStability: the largest speed at t = 2 of a grid-scale velocity
  perturbation of 1e-3 of a gas at rest on boxes of the stability battery of
  docs/numerics/teno_e.md, "3D stability", and on two 2D boxes with walls
  (the wall-layer transition of stretched quadrilaterals under triangles of
  test/lebesgue_test.cpp, and the jittered mixed mesh).

Each case runs with stencil_factor 2 (the default) and 3, except with
--bounded (stencil_factor 2 only); --raw adds files the tests wrote. Builds with other
bounds change MAX_LEBESGUE_3D (MAX_LEBESGUE_2D) in src/numerics/teno_setup.h;
1e300 is no criterion: the first full-rank stencil of ceil(stencil_factor N_r)
entries, the fixed sizes of TENO on unstructured meshes. The reduced results go
to lebesgue.json, which make_figures.py draws without running anything.
"""
import argparse
import json
import math
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "lebesgue.json"
OUT = ROOT / "docs" / "images" / "theory"
FILTER = "DISABLED_Verification/Lebesgue*"
CELLS = {
    3: [("cartesian", "hexahedra"), ("cartesian_tet", "tetrahedra"), ("cartesian_prism", "prisms"),
        ("cartesian_pyramid", "pyramids"), ("cartesian_mixed", "mixed"), ("jittered_tet", "jittered\ntetrahedra")],
    2: [("cartesian", "quadrilaterals"), ("cartesian_tri", "triangles"), ("jittered_mixed", "jittered\nmixed"),
        ("stretched_transition", "wall-layer\ntransition")],
}
CASES = ["prisms, walls", "prisms, side walls", "mixed, walls", "jittered tetrahedra, walls"]  # 3D
ORDERS = [3, 4, 5, 6]
DEFAULT = {2: 10.0, 3: 4.0}
# Bound settings, left to right: (bound, stencil_factor, label); None is no criterion
SETTINGS = [(None, 2.0, "none,\n$2N_r$"), (None, 3.0, "none,\n$3N_r$"), (10.0, 2.0, "10"), (6.0, 2.0, "6"),
            (4.0, 2.0, "4"), (3.0, 2.0, "3")]


# ------------------------------------------------------------------ running

def list_tests(test, factor3=True):
    """The tests' full names; without factor3, only those of stencil_factor 2."""
    out = subprocess.run([test, f"--gtest_filter={FILTER}", "--gtest_also_run_disabled_tests", "--gtest_list_tests"],
                         capture_output=True, text=True, check=True).stdout
    names, suite = [], ""
    for line in out.splitlines():
        if not line.startswith(" "):
            suite = line.strip()
        elif line.strip() and (factor3 or not line.rstrip().endswith(", 3)")):
            names.append(suite + line.split()[0])
    return names


def run_one(test, name, threads):
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        path = f.name
    env = dict(os.environ, MALLARD_LEBESGUE_STUDY=path)
    proc = subprocess.run([test, f"--gtest_filter={name}", "--gtest_also_run_disabled_tests", "--gtest_brief=1",
                           f"--kokkos-num-threads={threads}"], env=env, capture_output=True, text=True)
    lines = Path(path).read_text().splitlines()
    os.unlink(path)
    print(f"{'ok' if proc.returncode == 0 else 'FAILED'} {test} {name}", flush=True)
    return [json.loads(line) for line in lines]


def reduce(record):
    """The quantiles of a study's per-cell values, which the figures draw."""
    out = {k: v for k, v in record.items() if k not in ("lebesgue", "sizes")}
    if "lebesgue" in record:
        lam = np.array(record["lebesgue"])
        out["lebesgue"] = {q: float(np.quantile(lam, p)) for q, p in
                           (("min", 0.0), ("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1.0))}
        out["over_default"] = float(np.mean(lam > DEFAULT[record["dim"]]))
        out["mean_size"] = float(np.mean(record["sizes"]))
    return out


def run(tests, bounded, raw, jobs, threads):
    tasks = [(t, name) for t in tests for name in list_tests(t)]
    tasks += [(t, name) for t in bounded for name in list_tests(t, factor3=False)]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        parts = list(pool.map(lambda a: run_one(*a, threads), tasks))
    parts += [[json.loads(line) for line in Path(f).read_text().splitlines()] for f in raw]
    records = [reduce(r) for part in parts for r in part]
    old = json.loads(DATA.read_text()) if DATA.exists() else []
    key = lambda r: (r["study"], r["dim"], r["bound"], r["factor"], r.get("cells"), r.get("case"), r["order"])
    merged = {key(r): r for r in old}
    merged.update({key(r): r for r in records})
    DATA.write_text(json.dumps(sorted(merged.values(), key=lambda r: json.dumps(key(r))), indent=1) + "\n")


# ------------------------------------------------------------------ drawing

def load():
    return json.loads(DATA.read_text())


def find(records, **kw):
    for r in records:
        if all(r.get(k) == v for k, v in kw.items()):
            return r
    return None


def n_dof(order, dim):
    r = order - 1
    return math.comb(r + dim, dim) - 1


def colors(P, n):
    cmap = plt.get_cmap(P["cmap"])
    lo, hi = (0.08, 0.85) if P["name"] == "light" else (0.25, 0.97)
    return [cmap(lo + (hi - lo) * k / max(n - 1, 1)) for k in range(n)]


def selected(P):
    """Lebesgue constants of the chosen central stencils against fixed-size ones, by cell type and order."""
    plt.rcParams["mathtext.fontset"] = "cm"
    records = load()
    dims = [d for d in (3, 2) if find(records, study="stencils", dim=d, bound=DEFAULT[d])]
    fig, axes = plt.subplots(1, len(dims), figsize=(13, 5.0), squeeze=False,
                             gridspec_kw=dict(width_ratios=[len(CELLS[d]) for d in dims], wspace=0.18))
    order_colors = colors(P, len(ORDERS))
    for ax, dim in zip(axes[0], dims):
        width = 0.8 / len(ORDERS)
        for i, (cells, name) in enumerate(CELLS[dim]):
            for k, order in enumerate(ORDERS):
                x = i - 0.4 + width * (k + 0.5)
                fixed = find(records, study="stencils", dim=dim, bound=None, factor=2.0, cells=cells, order=order)
                chosen = find(records, study="stencils", dim=dim, bound=DEFAULT[dim], factor=2.0, cells=cells,
                              order=order)
                c = order_colors[k]
                if fixed:
                    q = fixed["lebesgue"]
                    ax.plot([x, x], [q["p50"], q["max"]], color=c, lw=1.2, alpha=0.55)
                    ax.plot(x, q["max"], marker="^", ms=6, color=c, mfc="none", ls="none")
                if chosen:
                    q = chosen["lebesgue"]
                    ax.plot([x, x], [q["p50"], q["max"]], color=c, lw=4.5, solid_capstyle="butt")
                    ax.plot(x, q["max"], marker="o", ms=5, color=c, ls="none")
        bound = DEFAULT[dim]
        ax.axhline(bound, color=P["muted"], lw=1.0, ls="--")
        figstyle.label(ax, -0.5, bound * 1.1, f"bound {bound:g}", P, size=11, color=P["muted"], ha="left",
                       va="bottom")
        ax.set_xticks(range(len(CELLS[dim])), [n for _, n in CELLS[dim]], fontsize=11)
        ax.set_xlim(-0.55, len(CELLS[dim]) - 0.45)
        ax.set_yscale("log")
        ax.set_ylim(1.0, 3e3)
        ax.set_title(f"{dim}D, walls", loc="left", fontsize=13)
        if dim == dims[0]:
            ax.set_ylabel(r"Lebesgue constant $\Lambda$ (median to largest)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=c, lw=4.5, label=f"order {o}") for o, c in zip(ORDERS, order_colors)]
    handles += [Line2D([], [], color=P["fg"], lw=4.5, marker="o", label="chosen (the bound)"),
                Line2D([], [], color=P["fg"], lw=1.2, alpha=0.55, marker="^", mfc="none",
                       label=r"fixed $\lceil 2N_r\rceil$ (no bound)")]
    axes[0][0].legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=6, fontsize=10.5)
    return fig


def bound(P):
    """Accuracy, stability and stencil size of the 3D schemes against the bound."""
    plt.rcParams["mathtext.fontset"] = "cm"
    records = load()
    dim = 3
    x = np.arange(len(SETTINGS))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 5.2), gridspec_kw=dict(wspace=0.32))
    order_colors = colors(P, len(ORDERS))
    for k, order in enumerate(ORDERS):
        ratio, size = [], []
        for bnd, factor, _ in SETTINGS:
            rs, ss = [], []
            for cells, _ in CELLS[dim]:
                r = find(records, study="stencils", dim=dim, bound=bnd, factor=factor, cells=cells, order=order)
                ref = find(records, study="stencils", dim=dim, bound=DEFAULT[dim], factor=2.0, cells=cells,
                           order=order)
                if r and ref:
                    rs.append(r["errors"][1] / ref["errors"][1])
                    ss.append(r["mean_size"] / n_dof(order, dim))
            ratio.append(math.exp(np.mean(np.log(rs))) if rs else np.nan)
            size.append(np.mean(ss) if ss else np.nan)
        a.plot(x, ratio, marker="o", color=order_colors[k], label=f"order {order}")
        c.plot(x, size, marker="o", color=order_colors[k], label=f"order {order}")
    a.set_yscale("log")
    a.set_ylim(0.3, 5.0)
    a.set_yticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    a.minorticks_off()
    a.axhline(1.0, color=P["muted"], lw=1.0, ls="--")
    a.set_ylabel("face-value error / error with bound 4")
    a.set_title("Smooth field, 8³ blocks, walls", loc="left", fontsize=13)
    a.legend(loc="upper center", fontsize=10.5, ncol=2)
    case_colors = colors(P, len(CASES))
    markers = {4: "o", 6: "s"}
    for j, case in enumerate(CASES):
        for order in (4, 6):
            speed = [(find(records, study="stability", bound=bnd, factor=factor, case=case, order=order) or {})
                     .get("speed", np.nan) for bnd, factor, _ in SETTINGS]
            b.plot(x, speed, marker=markers[order], color=case_colors[j], ls="-" if order == 4 else ":",
                   label=f"{case}" if order == 4 else None)
    b.axhline(1e-3, color=P["muted"], lw=1.0, ls="--")
    figstyle.label(b, len(SETTINGS) - 0.6, 1.25e-3, "initial", P, size=10.5, color=P["muted"], ha="right",
                   va="bottom")
    b.set_yscale("log")
    b.set_ylabel("largest speed at $t = 2$")
    b.set_title("Perturbation at rest (— order 4, ··· order 6)", loc="left", fontsize=13)
    b.set_ylim(5e-5, 3.0)
    b.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.16), fontsize=10.5, ncol=2)
    c.set_ylabel(r"mean central stencil size / $N_r$")
    c.set_title("Stencil size", loc="left", fontsize=13)
    for ax in (a, b, c):
        ax.set_xticks(x, [s[2] for s in SETTINGS], fontsize=11)
        ax.set_xlabel(r"Lebesgue bound $\Lambda_\mathrm{max}$")
    return fig


FIGURES = {"teno_lebesgue_selected": selected, "teno_lebesgue_bound": bound}


def figures(names=None):
    if not DATA.exists():
        return
    for name, draw in FIGURES.items():
        if not names or name in names:
            figstyle.save(name, draw, OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", nargs="*", default=[], help="mallard-test2d/3d builds, of any bounds")
    ap.add_argument("--bounded", nargs="*", default=[], help="builds of which to run stencil_factor 2 only")
    ap.add_argument("--raw", nargs="*", default=[], help="files the tests wrote ($MALLARD_LEBESGUE_STUDY)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.test or args.bounded or args.raw:
        run(args.test, args.bounded, args.raw, args.jobs, args.threads)
    figures()


if __name__ == "__main__":
    main()
