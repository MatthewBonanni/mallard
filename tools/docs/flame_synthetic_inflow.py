"""Figures of the premixed flame in steady turbulence (docs/guide/thermochemistry.md,
"Flames in steady turbulence"): examples/flame_turbulence/synthetic_inflow.toml at
reduced resolution, in 2D, against the same run without [boundaries.turbulence],
whose turbulence decays:

- flame_inflow_turbulence: the transverse fluctuation v' across the channel against
  time at three distances from the inlet, and its mean over 0.5-1 ms against
  the distance from the inlet;
- flame_inflow_speed: the flame position x_f and the consumption speed S_c of
  `mallard post flame` against time.

    python tools/docs/flame_synthetic_inflow.py [--compute --mallard build2d/src/mallard] [names...]

--compute runs both side by side on 256 x 128 quadrilaterals of delta_L / 10 (the
example's cells in x and y), turning the example's 3D input into a 2D one, and
resumes from the runs' latest restart files if --runs holds some,
with line probes across the channel every 0.25 mm and restart files every 0.01 ms,
measures them with `mallard post flame` and writes flame_synthetic_inflow.json
next to this script (about an hour on 2 threads each, on a busy machine;
--measure-only measures runs already in --runs); without it the figures
read that file, so drawing them needs NumPy and Matplotlib only.
"""
import argparse
import csv
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle
from figstyle import label

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "flame_turbulence" / "synthetic_inflow.toml"
DATA = Path(__file__).resolve().parent / "flame_synthetic_inflow.json"
S_L = 2.332                 # Cantera, as in the example
NX, NY = 256, 128           # the example's cells in x and y: 33 um, delta_L / 10
STATIONS = [0.25e-3 * k for k in range(1, 11)]  # line probes across the channel [m]
SHOWN = (0.5e-3, 1.5e-3, 2.5e-3)                # the example's planes
RESTART_INTERVAL = 1.0e-5
CASES = ("inflow", "decaying")
T_AVERAGE = 5.0e-4          # the profile's window, to the end [s]
SMOOTH = 10                 # probe rows (5 us apart) in the running mean


# ------------------------------------------------------------------- compute
def reduced_input(case):
    s = EXAMPLE.read_text()
    ly = float(re.search(r"Ly = ([0-9.e+-]+)", s).group(1))

    def sub(pattern, repl):
        nonlocal s
        s, n = re.subn(pattern, repl, s, count=1, flags=re.S)
        if n == 0:
            sys.exit(f"{EXAMPLE.name}: no match for {pattern!r}")

    sub(r"Nx = \d+\nNy = \d+\nNz = \d+\n", f"Nx = {NX}\nNy = {NY}\n")
    sub(r"Lz = [0-9.e+-]+\n", "")
    sub(r'\[\[periodic\]\]\nzones = \["back", "front"\]\n\n', "")
    sub(r', "0\.0", "0\.0"\]', ', "0.0"]')
    sub(r'type = "box", center = \[0\.0, ([0-9.e+-]+), [0-9.e+-]+\], size = \[([0-9.e+-]+), 1\.0, 1\.0\]',
        r'type = "rectangle", center = [0.0, \1], size = [\2, 1.0]')
    sub(r"u = \[([0-9.e+-]+), 0\.0, 0\.0\]", r"u = [\1, 0.0]")
    sub(r"reynolds_stress = \[([0-9.e+-]+), \1, \1, 0\.0, 0\.0, 0\.0\]", r"reynolds_stress = [\1, \1, 0.0]")
    sub(r'mechanism = "[^"]*"', f'mechanism = "{ROOT / "mechanisms" / "h2o2.yaml"}"')
    sub(r"\n# u' across the box.*?(?=\n\[\[write_data\]\])", "")
    sub(r'\[\[write_data\]\]\nprefix = "\./solut/inflow".*?(?=\n\[\[write_data\]\])', "")
    sub(r'(prefix = "\./restart/inflow"\nformat = "restart"\ntime_interval = )[0-9.e+-]+',
        rf"\g<1>{RESTART_INTERVAL:g}")
    if case == "decaying":
        sub(r"\n\[boundaries\.turbulence\]\n.*?\n\n", "\n")
    for k, x in enumerate(STATIONS):
        s += (f'\n[[probes]]\nname = "u_{k}"\ntype = "line"\nstart = [{x!r}, 0.0]\nend = [{x!r}, {ly!r}]\n'
              f'n_points = "cells"\nfields = ["U"]\nreductions = ["mean", "rms"]\nsamples = false\n'
              f"time_interval = 5.0e-6\n")
    return s


def v_rms(path):
    """Times and the rms of the transverse velocity along a line: v has no mean, so this is v' with the
    line's mean, the part the channel's widest eddies carry."""
    rows = list(csv.DictReader(line for line in path.open() if not line.startswith("#")))
    return np.array([float(r["t"]) for r in rows]), np.array([float(r["RMS_U_Y"]) for r in rows])


def compute(mallard, runs=None, measure_only=False):
    mallard = str(Path(mallard).resolve())
    root = Path(runs) if runs else Path(tempfile.mkdtemp(prefix="flame_inflow_"))
    procs, logs = {}, []
    for case in [] if measure_only else CASES:  # side by side, 2 threads each
        work = root / case
        work.mkdir(parents=True, exist_ok=True)
        (work / "input.toml").write_text(reduced_input(case))
        resume = ["--restart", "latest"] if any((work / "restart").glob("inflow_*.restart")) else []
        logs.append(open(work / "run.log", "a"))
        procs[case] = subprocess.Popen([mallard, "-i", "input.toml", "--kokkos-num-threads=2", *resume], cwd=work,
                                       stdout=logs[-1], stderr=subprocess.STDOUT)
    for case, run in procs.items():
        if run.wait():
            sys.exit(f"{case}: mallard failed, see {root / case / 'run.log'}")
    data = {}
    for case in CASES:
        work = root / case
        restarts = sorted(str(p.relative_to(work)) for p in (work / "restart").glob("inflow_*.restart"))
        out = subprocess.run([mallard, "post", "flame", *restarts, "--reference-speed", str(S_L), "--format", "json"],
                             cwd=work, capture_output=True, text=True, check=True).stdout
        report = json.loads(out)
        probes = {}
        for k, x in enumerate(STATIONS):
            t, v = v_rms(work / f"probe_u_{k}_reductions.csv")
            probes[repr(x)] = dict(t=[round(a, 9) for a in t.tolist()], v_rms=[round(a, 4) for a in v.tolist()])
        data[case] = dict(flame=[dict(t=r["snapshot"]["t"], X_F=r["X_F"], S_C=r["S_C"]) for r in report["snapshots"]],
                          probes=probes)
    DATA.write_text(json.dumps(dict(cells=[NX, NY], cases=data)) + "\n")
    print(f"wrote {DATA.name}")


# ------------------------------------------------------------------- figures
def load():
    return json.loads(DATA.read_text())


def styles(P):
    cmap = plt.get_cmap(P["cmap"])
    lo, hi = (0.12, 0.72) if P["name"] == "light" else (0.35, 0.95)
    return [cmap(lo + (hi - lo) * k / (len(SHOWN) - 1)) for k in range(len(SHOWN))]


def smooth(y, n=SMOOTH):
    padded = np.concatenate([np.full(n // 2, y[0]), y, np.full(n - 1 - n // 2, y[-1])])
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def turbulence_figure(P, d):
    plt.rcParams["mathtext.fontset"] = "cm"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw=dict(wspace=0.28, width_ratios=[1.4, 1]))
    colors = styles(P)
    for x, c in zip(SHOWN, colors):
        for case, ls in (("inflow", "-"), ("decaying", "--")):
            p = d["cases"][case]["probes"][repr(x)]
            ax.plot(np.array(p["t"]) * 1e3, smooth(np.array(p["v_rms"])) / S_L, color=c, ls=ls,
                    lw=1.6 if ls == "-" else 1.3)
        label(ax, 0.02, 2.95 - 0.25 * SHOWN.index(x), f"{x * 1e3:g} mm from the inlet", P, color=c, size=11,
              ha="left")
    ax.axhline(2.1, color=P["muted"], lw=1.0, ls=":")
    label(ax, 1.0, 2.1, r"inlet target $2.1\,S_L$", P, color=P["muted"], size=11, ha="right", va="bottom")
    ax.set_xlabel(r"$t$ [ms]")
    ax.set_ylabel(r"$v' / S_L$")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 3.2)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=P["fg"], lw=1.6, label="synthetic inflow"),
                       Line2D([], [], color=P["fg"], lw=1.3, ls="--", label="without (decaying)")],
              loc="upper right")
    ax.set_title("Transverse velocity fluctuation across the channel", loc="left", fontsize=13)

    for case, ls, marker in (("inflow", "-", "o"), ("decaying", "--", "s")):
        probes = d["cases"][case]["probes"]
        means = []
        for x in STATIONS:
            p = probes[repr(x)]
            t, v = np.array(p["t"]), np.array(p["v_rms"])
            means.append(v[t >= T_AVERAGE].mean() / S_L)
        bx.plot(np.array(STATIONS) * 1e3, means, ls=ls, marker=marker, ms=4,
                color=P["teal"] if case == "inflow" else P["muted"],
                label="synthetic inflow" if case == "inflow" else "without (decaying)")
    bx.axhline(2.1, color=P["muted"], lw=1.0, ls=":")
    bx.set_xlabel("distance from the inlet [mm]")
    bx.set_ylabel(r"$\overline{v'} / S_L$")
    bx.set_ylim(0, 2.4)
    bx.set_xlim(0, 2.6)
    bx.legend(loc="upper left", bbox_to_anchor=(0.0, 0.84))
    bx.set_title(f"Mean over t = {T_AVERAGE * 1e3:g}-1 ms", loc="left", fontsize=13)
    fig.text(0.0, -0.06, f"2D at the example's resolution: {d['cells'][0]} x {d['cells'][1]} cells of delta_L / 10. "
             f"Left: running means over {SMOOTH * 5} us.",
             color=P["muted"], fontsize=11)
    return fig


def speed_figure(P, d):
    plt.rcParams["mathtext.fontset"] = "cm"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 4.4), sharex=True, gridspec_kw=dict(wspace=0.28))
    for case, ls, color in (("inflow", "-", P["teal"]), ("decaying", "--", P["muted"])):
        rows = d["cases"][case]["flame"]
        t = np.array([r["t"] for r in rows]) * 1e3
        name = "synthetic inflow" if case == "inflow" else "without (decaying)"
        ax.plot(t, np.array([r["X_F"] for r in rows]) * 1e3, ls=ls, lw=1.2, marker="o", ms=2.5, color=color,
                label=name)
        bx.plot(t, np.array([r["S_C"] for r in rows]) / S_L, ls=ls, lw=1.2, marker="o", ms=2.5, color=color,
                label=name)
    ax.set_xlabel(r"$t$ [ms]")
    ax.set_ylabel(r"flame position $x_f$ [mm]")
    ax.set_title("Flame position, from the inlet", loc="left", fontsize=13)
    ax.set_ylim(0, 5)
    ax.legend(loc="best")
    bx.axhline(1.0, color=P["muted"], lw=1.0, ls=":")
    bx.set_xlabel(r"$t$ [ms]")
    bx.set_ylabel(r"$S_c / S_L$")
    bx.set_title("Consumption speed", loc="left", fontsize=13)
    bx.set_ylim(0, None)
    fig.text(0.0, -0.06, f"2D at the example's resolution: {d['cells'][0]} x {d['cells'][1]} cells of delta_L / 10. "
             "mallard post flame on restart files every 10 us.",
             color=P["muted"], fontsize=11)
    return fig


def figures(names=None):
    d = load()
    for name, draw in (("flame_inflow_turbulence", turbulence_figure), ("flame_inflow_speed", speed_figure)):
        if not names or name in names:
            figstyle.save(name, lambda P, draw=draw: draw(P, d))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard", help="2D Mallard executable, for --compute")
    ap.add_argument("--runs", help="directory to run in (default: a temporary one)")
    ap.add_argument("--measure-only", action="store_true", help="with --compute: measure the runs already in --runs")
    ap.add_argument("--input", choices=CASES, help="print the reduced input of a case and exit")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    if args.input:
        print(reduced_input(args.input), end="")
        return
    if args.compute:
        if not args.mallard:
            ap.error("--compute needs --mallard")
        compute(args.mallard, args.runs, args.measure_only)
    figures(args.names)


if __name__ == "__main__":
    main()
