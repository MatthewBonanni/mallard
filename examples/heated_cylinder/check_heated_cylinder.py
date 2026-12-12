#!/usr/bin/env python3
"""The heated-cylinder example (examples/heated_cylinder): conduction in the
heated fiber against an exact identity, and its Nusselt number against
correlations.

    check_heated_cylinder.py DIR      (e.g. solut)

Read: the fiber's last snapshot of flow.toml (DIR/flow_solid_*.vtu), whose
mean temperature is the adiabatic temperature T_aw; its last of input.toml
(DIR/fiber_solid_*.vtu); and the probe of the interface (DIR/wall.csv), which
gives each face's temperature T_w and heat flux into the helium.

- Conduction: with a uniform source S, T in the fiber is -S r^2 / (4 k) plus
  a harmonic function, whose mean over the disk equals its mean over the
  circle. So the fiber's mean temperature exceeds the surface's mean by
  exactly S R^2 / (8 k), whatever the flow does to the surface. Fails if the
  computed difference is more than 2% off.
- How much conduction matters: the Biot number h R / k with
  h = q / (<T_w> - T_aw), q = S R / 2, and the range of T over the fiber and
  around its surface against the mean excess over the free stream.
- Convection: Nu = h D / k_He at Re = rho U D / mu and Pr = 0.667, against
    Lange, van Steenhoven & van de Vosse (1998, computations):
        Nu = 0.082 Re^0.5 + 0.734 Re^x, x = 0.05 + 0.226 Re^0.085
    Collis & Williams (1959, experiments, 0.02 < Re < 44):
        Nu = 0.24 + 0.56 Re^0.45
    Churchill & Bernstein (1977, experiments):
        Nu = 0.3 + 0.62 Re^0.5 Pr^(1/3) / (1 + (0.4 / Pr)^(2/3))^(1/4)
  They are for isothermal cylinders, which this surface is not; at Re = 20
  the difference is within their scatter. Fails if Nu is more than 5% from
  Lange et al.'s.
Exits 1 on failure.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
from mallard import vtu  # noqa: E402

D, S, K_S = 16.0e-6, 6.0e10, 0.19
U, RHO, MU, PR, GAMMA, T_INF = 150.0, 0.16261, 1.99e-5, 0.667, 5.0 / 3.0, 300.0
CP = GAMMA * 101325.0 / (RHO * 300.0) / (GAMMA - 1.0)
K_F = MU * CP / PR
TOLERANCE_IDENTITY, TOLERANCE_NU = 0.02, 0.05


def last(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no snapshot matches {pattern}")
    return files[-1]


def solid(path):
    """(area-weighted mean T, range of T, time) of a snapshot of the fiber."""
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
    T_aw, _, _ = solid(last(os.path.join(args.dir, "flow_solid_[0-9]*.vtu")))
    T_mean, T_range, t = solid(last(os.path.join(args.dir, "fiber_solid_[0-9]*.vtu")))
    d = np.genfromtxt(os.path.join(args.dir, "wall.csv"), delimiter=",", comments="#", names=True)
    d = d[d["step"] == d["step"].max()]
    R = 0.5 * D
    T_w, area = d["T"], d["AREA"]
    T_w_mean = (T_w * area).sum() / area.sum()
    angle = np.degrees(np.arctan2(d["y"], -d["x"]))   # from the front stagnation point
    h = S * R / 2.0 / (T_w_mean - T_aw)
    Bi, Nu = h * R / K_S, h * D / K_F
    print(f"fiber at t = {t:.3g} s; adiabatic temperature {T_aw - T_INF:.3f} K above the helium")
    print(f"heat into the helium / heat made in the fiber: {(d['Q_W'] * area).sum() / (S * np.pi * R * R):.5f}")
    print(f"Biot number h R / k: {Bi:.3f}")
    print(f"fiber: mean T - T_inf {T_mean - T_INF:.3f} K, range {T_range:.3f} K = "
          f"{T_range / (T_mean - T_INF):.0%} of it")
    print(f"surface: mean T_w - T_inf {T_w_mean - T_INF:.3f} K, range {np.ptp(T_w):.3f} K = "
          f"{np.ptp(T_w) / (T_w_mean - T_INF):.0%} of it; {T_w.min() - T_INF:.2f} K at "
          f"{abs(angle[np.argmin(T_w)]):.0f} deg from the front, {T_w.max() - T_INF:.2f} K at {abs(angle[np.argmax(T_w)]):.0f} deg")
    exact = S * R * R / (8.0 * K_S)
    identity = (T_mean - T_w_mean) / exact - 1.0
    print(f"mean T of the fiber - mean T of its surface: {T_mean - T_w_mean:.4f} K (exact S R^2 / (8 k) = {exact:.4f} K, "
          f"{identity:+.2%})")
    Re = RHO * U * D / MU
    print(f"Re = {Re:.2f}, Pr = {PR}: Nu = {Nu:.4f}")
    for name, value in correlations(Re).items():
        print(f"  {name:29s} {value:.3f}  ({Nu / value - 1.0:+.1%})")
    failed = abs(identity) > TOLERANCE_IDENTITY
    failed |= abs(Nu / correlations(Re)["Lange et al. (1998)"] - 1.0) > TOLERANCE_NU
    if failed:
        print("FAIL")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
