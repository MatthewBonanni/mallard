"""Figure of the pressure-equilibrium-preserving central flux (docs/theory/fluxes.md,
[numerics.hybrid] two_point = "pep"): the largest pressure and velocity errors,
max |p/p0 - 1| and max |u/u0 - 1|, against time, of a 300 K slab of hydrogen or
helium advected through air at uniform pressure and velocity, under the central
part alone of the hybrid flux (sensor_threshold = 1) with two_point = "keep" and
"pep", conservative (APEC) and with double flux (KEEP-PE on each side).

    python tools/docs/pressure_equilibrium.py --compute --mallard build/src/mallard [--runs DIR]
    python tools/docs/pressure_equilibrium.py            # redraw from pressure_equilibrium.json

--compute runs the 12 cases (a periodic channel 1 m long, 160 cells, unlimited
MUSCL, a quarter of a flow-through at 1000 m/s, tanh edges 2 cm wide; seconds each
on 2 threads) and writes pressure_equilibrium.json next to this script from their
region probes (the minimum and maximum of p and u over the domain every step);
without it the figure reads that file.
"""
import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import figstyle

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "pressure_equilibrium.json"
OUT = figstyle.OUT.parent / "theory"
P0, U0 = 1.0e5, 1000.0
N = 160
GASES = {"H2": ("h2o2.yaml", 300.0, "hydrogen in air"), "HE": ("he_air.yaml", 300.0, "helium in air")}
SCHEMES = [("keep", False), ("pep", False), ("keep", True), ("pep", True)]


def case_input(gas, two_point, double_flux):
    mechanism, T_air, _ = GASES[gas]
    slab = "(0.5 * (tanh((x - 0.25) / 0.02) - tanh((x - 0.75) / 0.02)))"
    return f"""[run]
t_stop = 2.5e-4
cfl = 0.25

[mesh]
type = "cartesian"
Nx = {N}
Ny = 1
Lx = 1.0
Ly = {1.0 / N}

[[periodic]]
zones = ["left", "right"]

[initialize]
type = "analytical"
p = "{P0}"
T = "{T_air} + (300.0 - {T_air}) * {slab}"
u = ["{U0}", "0.0"]
X = {{ {gas} = "{slab}", O2 = "0.21 * (1 - {slab})", N2 = "0.79 * (1 - {slab})" }}

[[boundaries]]
name = "bottom"
type = "symmetry"

[[boundaries]]
name = "top"
type = "symmetry"

[numerics]
riemann_solver = "HLLC"
convective_flux = "hybrid"
double_flux = {str(double_flux).lower()}

[numerics.hybrid]
sensor_threshold = 1.0
two_point = "{two_point}"

[numerics.face_reconstruction]
type = "MUSCL"
limiter = "none"

[physics]
type = "euler"
gas = "mixture"
mechanism = "{ROOT / 'mechanisms' / mechanism}"

[output]
check_interval = 1000000

[[probes]]
name = "range"
fields = ["P", "U"]
region = {{type = "rectangle", center = [0.5, {0.5 / N}], size = [1.0, {1.0 / N}]}}
reductions = ["min", "max"]
"""


def history(run):
    t, dp, du = [], [], []
    with open(run / "probe_range_reductions.csv") as f:
        for row in csv.DictReader(line for line in f if not line.startswith("#")):
            row = {k.strip(): v for k, v in row.items()}
            t.append(float(row["t"]))
            dp.append(max(float(row["MAX_P"]) / P0 - 1.0, 1.0 - float(row["MIN_P"]) / P0))
            du.append(max(float(row["MAX_U_X"]) / U0 - 1.0, 1.0 - float(row["MIN_U_X"]) / U0))
    step = max(1, len(t) // 200)
    keep = list(range(0, len(t), step)) + ([len(t) - 1] if (len(t) - 1) % step else [])
    return {key: [float(f"{v[i]:.4g}") for i in keep] for key, v in (("t", t), ("p", dp), ("u", du))}


def compute(mallard, runs):
    out = {}
    for gas in GASES:
        for two_point, double_flux in SCHEMES:
            name = f"{gas}_{two_point}" + ("_df" if double_flux else "")
            run = Path(runs) / name
            run.mkdir(parents=True, exist_ok=True)
            (run / "input.toml").write_text(case_input(gas, two_point, double_flux))
            subprocess.run([str(Path(mallard).resolve()), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=run,
                           check=True, stdout=subprocess.DEVNULL)
            out[name] = history(run)
            print(f"{name}: max |p/p0 - 1| {max(out[name]['p']):.3g}, max |u/u0 - 1| {max(out[name]['u']):.3g}")
    DATA.write_text(json.dumps(out, separators=(",", ":")) + "\n")


def draw(P):
    import matplotlib.pyplot as plt
    data = json.loads(DATA.read_text())
    cmap = plt.get_cmap("viridis")
    keep, apec, keep_pe = (cmap(v) for v in ((0.1, 0.5, 0.75) if P["name"] == "light" else (0.4, 0.62, 0.9)))
    styles = {("keep", False): (keep, "-", "KEEP"), ("pep", False): (apec, "-", "PEP (APEC)"),
              ("keep", True): (keep, (0, (4, 2)), "KEEP, double flux"),
              ("pep", True): (keep_pe, (0, (4, 2)), "PEP (KEEP-PE), double flux")}
    floor = 1e-16
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6), sharex=True, sharey="row")
    for col, gas in enumerate(GASES):
        for row, (key, what) in enumerate((("p", r"$\max\,|p/p_0 - 1|$"),
                                           ("u", r"$\max\,|u/u_0 - 1|$"))):
            ax = axes[row, col]
            for (two_point, double_flux), (color, ls, label) in styles.items():
                d = data[f"{gas}_{two_point}" + ("_df" if double_flux else "")]
                ax.plot([1e3 * t for t in d["t"]], [max(v, floor) for v in d[key]], color=color, ls=ls,
                        label=label)
            ax.set_yscale("log")
            ax.set_ylim(floor / 2, 1.0)
            if col == 0:
                ax.set_ylabel(what)
            if row == 0:
                ax.set_title(GASES[gas][2].capitalize(), fontsize=13)
            else:
                ax.set_xlabel(r"$t$ (ms)")
    axes[0, 0].legend(loc="center right", fontsize=10.5)
    fig.tight_layout()
    return fig


RC = {"mathtext.fontset": "cm", "svg.fonttype": "path"}


def figures():
    figstyle.save("pressure_equilibrium", draw, OUT, RC)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard")
    ap.add_argument("--runs")
    args = ap.parse_args()
    if args.compute:
        if not args.mallard:
            ap.error("--compute needs --mallard")
        if args.runs:
            compute(args.mallard, args.runs)
        else:
            with tempfile.TemporaryDirectory() as runs:
                compute(args.mallard, runs)
    figures()


if __name__ == "__main__":
    main()
