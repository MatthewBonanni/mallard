#!/usr/bin/env python3
"""The heated-cylinder example (examples/heated_cylinder): the Nusselt number
of the heated wire against correlations.

    check_heated_cylinder.py DIR      (e.g. solut)

The wire's adiabatic temperature T_aw is the mean temperature of its last
snapshot of flow.toml (DIR/flow_solid_*.vtu), its heated temperature T_s
that of the last of input.toml (DIR/wire_solid_*.vtu), both weighted by
cell area. The heat source S leaves through the circle, q = S D / 4 per unit
area, so Nu = q D / (k (T_s - T_aw)) with the air's k = mu cp / Pr. The
probe of the interface (DIR/wall.csv) shows how close to steady the wire is:
the heat it passes to the air against the heat made in it. Nu is compared
at Re = rho U D / mu and Pr = 0.72 with
  Lange, van Steenhoven & van de Vosse (1998, computations):
      Nu = 0.082 Re^0.5 + 0.734 Re^x, x = 0.05 + 0.226 Re^0.085
  Collis & Williams (1959, experiments, 0.02 < Re < 44):
      Nu = 0.24 + 0.56 Re^0.45
  Churchill & Bernstein (1977, experiments):
      Nu = 0.3 + 0.62 Re^0.5 Pr^(1/3) / (1 + (0.4 / Pr)^(2/3))^(1/4)
Exits 1 if Nu is more than 5% from Lange et al.'s, about the scatter of
the experiments.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
from mallard import vtu  # noqa: E402

D, S = 5.0e-6, 1.0e11
U, RHO, MU, PR, GAMMA = 62.7, 1.1768, 1.846e-5, 0.72, 1.4
CP = GAMMA * 101325.0 / (RHO * 300.0) / (GAMMA - 1.0)
K = MU * CP / PR
TOLERANCE = 0.05


def snapshots(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no snapshot matches {pattern}")
    return files


def mean_temperature(path):
    """(area-weighted mean T, spread of T, time) of a 2D snapshot."""
    pts, conn, offs, _, a = vtu.read_vtu_cells(path)
    starts = np.concatenate([[0], offs[:-1]])
    area = []
    for s, e in zip(starts, offs):
        x, y = pts[conn[s:e], 0], pts[conn[s:e], 1]
        area.append(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    area = np.array(area)
    return (area * a["T"]).sum() / area.sum(), np.ptp(a["T"]), a["TIME"]


def correlations(Re):
    x = 0.05 + 0.226 * Re ** 0.085
    return {"Lange et al. (1998)": 0.082 * Re ** 0.5 + 0.734 * Re ** x,
            "Collis & Williams (1959)": 0.24 + 0.56 * Re ** 0.45,
            "Churchill & Bernstein (1977)": 0.3 + 0.62 * Re ** 0.5 * PR ** (1 / 3) / (1 + (0.4 / PR) ** (2 / 3)) ** 0.25}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    args = ap.parse_args()
    T_aw, _, _ = mean_temperature(snapshots(os.path.join(args.dir, "flow_solid_[0-9]*.vtu"))[-1])
    q = S * D / 4.0
    Nu = []
    for path in snapshots(os.path.join(args.dir, "wire_solid_[0-9]*.vtu"))[-3:]:
        T_s, spread, t = mean_temperature(path)
        Nu.append(q * D / (K * (T_s - T_aw)))
    print(f"adiabatic wire: {T_aw - 300.0:.3f} K above the air; heated: T_s - T_aw = {T_s - T_aw:.3f} K, "
          f"uniform to {spread:.1e} K, at t = {t:.3g} s")
    probe = os.path.join(args.dir, "wall.csv")
    if os.path.exists(probe):
        d = np.genfromtxt(probe, delimiter=",", comments="#", names=True)
        last = d["step"] == d["step"].max()
        print(f"heat into the air / heat made in the wire: {(d['Q_W'][last] * d['AREA'][last]).sum() / (S * np.pi * D * D / 4):.5f}")
    Re = RHO * U * D / MU
    print(f"Re = {Re:.2f}, Pr = {PR}: Nu = {Nu[-1]:.4f} (over the last two snapshots: {Nu[0]:.4f}, {Nu[1]:.4f})")
    for name, value in correlations(Re).items():
        print(f"  {name:29s} {value:.3f}  ({Nu[-1] / value - 1.0:+.1%})")
    reference = correlations(Re)["Lange et al. (1998)"]
    if abs(Nu[-1] / reference - 1.0) > TOLERANCE:
        print(f"FAIL: more than {TOLERANCE:.0%} from Lange et al.")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
