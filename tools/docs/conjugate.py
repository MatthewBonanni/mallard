"""Figures of conjugate heat transfer (docs/theory/conjugate_heat_transfer.md):
the composite wall's temperature on its way to steady state, and the coupling
lag against the spatial error.

    python tools/docs/conjugate.py --test build/test/mallard-test2d
    python tools/docs/conjugate.py            # redraw from conjugate.json

The data are ConjugateTest.DISABLED_Study of test/conjugate_test.cpp, which
writes one JSON line per value to $MALLARD_CHT_STUDY: a gas (k = 0.25) at rest
beside a solid (k = 0.5) between walls at T = 1.5 and 1, from T = 1, on 16
quadrilaterals across; and its interface heat at t = 2 on 8 to 128 cells at
CFL 0.8, and on 8 cells at CFL 0.4 to 0.025.
"""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import figstyle

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "conjugate.json"
OUT = ROOT / "docs" / "images" / "theory"
T_LEFT, T_RIGHT, K_GAS, K_SOLID = 1.5, 1.0, 0.25, 0.5


def run(test, threads):
    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as f:
        path = f.name
    env = dict(os.environ, MALLARD_CHT_STUDY=path)
    subprocess.run([test, "--gtest_filter=ConjugateTest.DISABLED_Study", "--gtest_also_run_disabled_tests",
                    f"--kokkos-num-threads={threads}"], env=env, check=True, capture_output=True)
    records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    os.unlink(path)
    DATA.write_text(json.dumps(records, indent=1) + "\n")


def exact(x):
    q = (T_LEFT - T_RIGHT) / (0.5 / K_GAS + 0.5 / K_SOLID)
    return np.where(x < 0.5, T_LEFT - q * x / K_GAS, T_LEFT - q * 0.5 / K_GAS - q * (x - 0.5) / K_SOLID)


def profiles(P):
    import matplotlib.pyplot as plt
    records = [r for r in json.loads(DATA.read_text()) if r["study"] == "profile"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.axvspan(0.5, 1.0, color=P["faint"], lw=0)
    figstyle.label(ax, 0.25, 1.53, "gas, k = 0.25", P, size=12, color=P["muted"])
    figstyle.label(ax, 0.75, 1.53, "solid, k = 0.5", P, size=12, color=P["muted"])
    x = np.linspace(0.0, 1.0, 201)
    ax.plot(x, exact(x), color=P["muted"], lw=1.2, ls="--", label="exact steady state")
    times = sorted({r["t"] for r in records})
    colors = [P["blue"], P["teal"], P["flame"], P["plum"]]
    for t, c in zip(times, colors):
        pts = sorted((r["x"], r["T"]) for r in records if r["t"] == t)
        label = f"t = {t:g}" + (" (steady)" if t == times[-1] else "")
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=4, color=c, lw=1.2, label=label)
    ax.set_xlabel("x")
    ax.set_ylabel("T")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.98, 1.56)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92), fontsize=11)
    return fig


def refinement(P):
    import matplotlib.pyplot as plt
    records = [r for r in json.loads(DATA.read_text()) if r["study"] == "refinement"]
    space = sorted((r["cells"], r["Q"]) for r in records if r["cfl"] == 0.8)
    time = sorted(((0.8 / r["cfl"], r["Q"]) for r in records if r["cells"] == 8), key=lambda p: p[0])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    # Each level's change to the next: the error of that level, to the leading order
    r_space = [n / 8 for n, _ in space[:-1]]
    e_space = [abs(a[1] - b[1]) for a, b in zip(space[:-1], space[1:])]
    r_time = [r for r, _ in time[:-1]]
    e_time = [abs(a[1] - b[1]) for a, b in zip(time[:-1], time[1:])]
    ax.loglog(r_space, e_space, marker="o", color=P["teal"], label="mesh, dx / r at CFL 0.8: 2nd order")
    ax.loglog(r_time, e_time, marker="s", color=P["flame"], label="time step alone, dt / r on 8 cells: 1st order")
    ax.set_xlabel("refinement r")
    ax.set_ylabel("change of the interface heat at t = 2")
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.legend(loc="lower left", fontsize=11)
    return fig


FIGURES = {"cht_composite_wall": profiles, "cht_lag": refinement}


def figures(names=None):
    if not DATA.exists():
        return
    for name, draw in FIGURES.items():
        if not names or name in names:
            figstyle.save(name, draw, OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", help="a 2D mallard-test2d build")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    if args.test:
        run(args.test, args.threads)
    figures()


if __name__ == "__main__":
    main()
