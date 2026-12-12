"""Figure of the premixed flame computed from an FPI table (docs/guide/flamelet.md
"Premixed flames (FPI)"), from examples/premixed_flame/fpi: the stoichiometric
H2/air flame at 300 K and 1 atm, with the table of its chemtab.toml (free flames
of h2o2.yaml at unity Lewis number), at 10, 20 and 40 cells per thermal
thickness over five flame times:

- flamelet_fpi_flame: the temperature and normalized progress variable of the
  20-cell run's last output against Cantera's unity-Lewis flame, and the
  displacement speed of every run against time (the fresh gas's velocity minus
  the drift of the front, where C_NORM = 0.5), with its mean over the last two
  flame times and the consumption speed (Cantera's S_L times the run's heat
  release over Cantera's), against Cantera's grid-converged flame speed and the
  table's SL at the run's mixture fraction.

    python tools/docs/flamelet_fpi.py [--compute --mallard build/src/mallard --runs DIR]

--compute builds the table with chemtab (`chemtab` on the PATH), Cantera's flame
with tools/setup/flame_reference.py (Cantera importable), runs the example at
the three resolutions in DIR (about 15 min on 2 threads) and writes
flamelet_fpi.json next to this script; without it the figure reads that file,
so drawing it needs NumPy and Matplotlib only.
"""
import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle
from figstyle import label

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "premixed_flame" / "fpi"
DATA = Path(__file__).resolve().parent / "flamelet_fpi.json"
REFERENCE = ROOT / "examples" / "premixed_flame" / "reference" / "h2_phi1.0_unity.csv"
S_L = 1.63700754      # Cantera's grid-converged unity-Lewis flame speed (examples/premixed_flame/reference/flames.csv)
CELLS = (10, 20, 40)
FLAME_TIME = 1.784e-4  # delta_T / S_L, s


def front(x, c):
    k = int(np.argmax(c >= 0.5))
    return x[k - 1] + (0.5 - c[k - 1]) * (x[k] - x[k - 1]) / (c[k] - c[k - 1])


def outputs(run):
    sys.path[:0] = [str(ROOT / "tools")]
    from mallard.vtu import read_vtu_cells
    snaps = []
    for path in sorted(glob.glob(str(run / "solut" / "flame_*.vtu"))):
        pts, conn, offs, _, cells = read_vtu_cells(path)
        starts = np.concatenate([[0], offs[:-1]])
        x = np.array([pts[conn[a:b], 0].mean() for a, b in zip(starts, offs)])
        o = np.argsort(x)
        snaps.append((float(np.asarray(cells["TIME"]).ravel()[0]), x[o],
                      {k: np.asarray(cells[k])[o] for k in ("T", "C_NORM", "U_X", "HRR")}))
    return sorted(snaps, key=lambda s: s[0])


def compute(mallard, runs):
    mallard = str(Path(mallard).resolve())
    work = Path(runs)
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(EXAMPLE / "chemtab.toml", work)
    subprocess.run(["chemtab", "run", "chemtab.toml"], cwd=work, check=True)
    subprocess.run([sys.executable, str(ROOT / "tools" / "setup" / "flame_reference.py"), "--single", "h2", "1.0", "300",
                    "full"], cwd=work, check=True)
    full = work / "full" / "h2_phi1_T300_unity_full.csv"
    base = (EXAMPLE / "input.toml").read_text()
    Z = float(re.search(r'^Z = "([0-9.e+-]+)"', base, re.M).group(1))
    ref = np.genfromtxt(REFERENCE, delimiter=",", names=True, skip_header=1)
    result = dict(S_L=S_L, Z=Z, runs={})
    for n in CELLS:
        run = work / f"c{n}"
        run.mkdir(exist_ok=True)
        subprocess.run([sys.executable, str(EXAMPLE / "fpi_setup.py"), "profile", str(full), str(run), "--cells", str(n)],
                       check=True)
        Lx = float(re.search(r"^Lx = ([0-9.e+-]+)", base, re.M).group(1))
        text = re.sub(r"^Nx = \d+", f"Nx = {15 * n}", base, flags=re.M)
        text = re.sub(r"^Ly = [0-9.e+-]+", f"Ly = {Lx / (15 * n):.17g}", text, flags=re.M)
        text = text.replace('table = "h2_fpi.h5"', f'table = "{work / "h2_fpi.h5"}"')
        (run / "input.toml").write_text(text)
        with open(run / "run.log", "w") as log:
            subprocess.run([mallard, "-i", "input.toml", "--kokkos-num-threads=2"], cwd=run, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        snaps = outputs(run)
        t = np.array([s[0] for s in snaps])
        xf = np.array([front(s[1], s[2]["C_NORM"]) for s in snaps])
        u = np.array([s[2]["U_X"][0] for s in snaps])
        last = t >= t[-1] - 2.0 * FLAME_TIME
        _, x, a = snaps[-1]
        xs = aligned(x, a["T"])
        m = (xs >= ref["x"][0]) & (xs <= ref["x"][-1])
        S_c = S_L * np.trapezoid(a["HRR"][m], xs[m]) / np.trapezoid(ref["hrr"], ref["x"])
        entry = dict(t=t.tolist(), x_front=xf.tolist(), u_fresh=u.tolist(), S_c=float(S_c),
                     S_d=float(u[last].mean() - np.polyfit(t[last], xf[last], 1)[0]))
        if n == 20:
            entry["profile"] = dict(x=x.tolist(), T=a["T"].tolist(), C_NORM=a["C_NORM"].tolist())
        result["runs"][str(n)] = entry
    import h5py
    with h5py.File(work / "h2_fpi.h5") as f:
        result["SL_table"] = float(np.interp(Z, f["axes/Z"][()], f["fields/SL"][()][:, 0]))
    d = np.genfromtxt(full, delimiter=",", names=True)
    result["cantera"] = dict(x=d["x"].tolist(), T=d["T"].tolist(), C=(d["Y_H2O"] / d["Y_H2O"][-1]).tolist())
    DATA.write_text(json.dumps(result) + "\n")
    print(f"wrote {DATA.name}")


def aligned(x, T):
    """x about the largest dT/dx."""
    g = np.gradient(T, x)
    return x - x[int(np.argmax(g))]


def flame_figure(P, d):
    p, c = d["runs"]["20"]["profile"], d["cantera"]
    fig, (ax, sp) = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.55))
    xm = aligned(np.array(p["x"]), np.array(p["T"])) * 1e3
    xc = aligned(np.array(c["x"]), np.array(c["T"])) * 1e3
    m = (xc > -0.9) & (xc < 1.5)
    ay = ax.twinx()
    ay.spines["right"].set_visible(True)
    ay.plot(xc[m], np.array(c["C"])[m], color=P["teal"], lw=1.3)
    ay.plot(xm, p["C_NORM"], "o", color=P["teal"], ms=3.2, mfc="none")
    ay.set_ylim(0, 1.6)
    ay.set_yticks([0, 0.5, 1])
    ay.set_ylabel("progress, C / C_burnt")
    ax.plot(xc[m], np.array(c["T"])[m], color=P["fg"], lw=1.5)
    ax.plot(xm, p["T"], "o", color=P["flame"], ms=3.2)
    ax.set_zorder(ay.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xlim(-0.9, 1.5)
    ax.set_ylim(0, 3400)
    ax.set_xlabel("x about the largest dT/dx [mm]")
    ax.set_ylabel("T [K]")
    label(ax, -0.85, 3150, "lines: Cantera, unity Lewis number", P, size=11, ha="left")
    label(ax, -0.85, 2880, "circles: Mallard, FPI table, 20 cells per thickness", P, size=11, ha="left")
    label(ax, 1.0, 2350, "T", P, color=P["flame"], size=12, ha="center", va="bottom")
    label(ax, -0.55, 1700, "C_NORM", P, color=P["teal"], size=12, ha="center")

    colors = {"10": P["plum"], "20": P["flame"], "40": P["blue"]}
    t_end = 0.0
    for n, r in d["runs"].items():
        t = np.array(r["t"])
        xf = np.array(r["x_front"])
        tm = 0.5 * (t[1:] + t[:-1])
        u = np.array(r["u_fresh"])
        s = 0.5 * (u[1:] + u[:-1]) - np.diff(xf) / np.diff(t)
        keep = tm > FLAME_TIME
        sp.plot(tm[keep] * 1e3, s[keep], color=colors[n], lw=1.5)
        y, va = {"10": (s[-1], "center"), "20": (s[-1] + 0.0015, "bottom"), "40": (s[-1] - 0.0015, "top")}[n]
        label(sp, tm[-1] * 1e3 + 0.04, y, f"{n} cells: S_d {100 * (r['S_d'] / d['S_L'] - 1):+.2f}%,"
              f" S_c {100 * (r['S_c'] / d['S_L'] - 1):+.2f}%", P, color=colors[n], size=11, ha="left", va=va)
        t_end = max(t_end, tm[-1] * 1e3)
    sp.axhline(d["SL_table"], color=P["muted"], lw=1.0, ls="--")
    sp.axhline(d["S_L"], color=P["muted"], lw=1.0, ls=":")
    sp.set_xlim(FLAME_TIME * 1e3, t_end * 1.85)
    lo = min(min(r["S_d"] for r in d["runs"].values()), d["S_L"]) - 0.012
    hi = d["SL_table"] + 0.012
    sp.set_ylim(lo, hi)
    label(sp, FLAME_TIME * 1e3 + 0.01, d["SL_table"] + 0.002, f"table's SL, {d['SL_table']:.4f} m/s", P,
          color=P["muted"], size=11, ha="left", va="bottom")
    label(sp, t_end * 1.83, d["S_L"] + 0.0007, f"Cantera, grid-converged, {d['S_L']:.4f} m/s", P,
          color=P["muted"], size=11, ha="right", va="bottom")
    sp.set_xlabel("t [ms]")
    sp.set_ylabel("displacement speed [m/s]")
    return fig


def figures(names=None):
    if not names or "flamelet_fpi_flame" in names:
        d = json.loads(DATA.read_text())
        figstyle.save("flamelet_fpi_flame", lambda P: flame_figure(P, d))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard", help="2D Mallard executable, for --compute")
    ap.add_argument("--runs", help="directory to run in, for --compute")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    if args.compute:
        if not args.mallard or not args.runs:
            ap.error("--compute needs --mallard and --runs")
        compute(args.mallard, args.runs)
    figures(args.names)


if __name__ == "__main__":
    main()
