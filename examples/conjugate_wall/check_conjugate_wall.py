#!/usr/bin/env python3
"""The conjugate-wall example (examples/conjugate_wall): the steady temperature
of the gas gap and the tile against the exact solution.

    check_conjugate_wall.py PREFIX      (e.g. solut/wall)

At steady state the gas conducts a uniform flux q through the gap, so its T
is linear; the tile adds its source S, so the Kirchhoff transform
Phi(T) = int k dT of its k(T) is a parabola, Phi(x) = Phi(T_i) - q x - S x^2 / 2
from the interface; and the tile's outer face gives up q + S H to the
convection, h (T_o - T_inf). The interface temperature T_i is the root of
these. The last snapshots of the gas (PREFIX_*.vtu) and of the tile
(PREFIX_solid_*.vtu) are compared with it; a cell more than 0.01 K off fails.
Exits 1 on failure.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
from mallard import vtu  # noqa: E402

GAP, TILE = 1.0e-3, 2.0e-3
T_HOT, H, T_INF, S = 500.0, 200.0, 300.0, 1.0e6
R = 1000.0 / (0.011614401858304297 * 300.0)
K_GAS = 1.8e-5 * (1.4 * R / 0.4) / 0.72
TABLE = ((300.0, 0.5), (600.0, 1.0))
TOLERANCE = 0.01


def phi(T):
    """int_300^T k dT of the tile's linear k(T) (constant beyond the table, which the solution stays within)."""
    (T0, k0), (T1, k1) = TABLE
    slope = (k1 - k0) / (T1 - T0)
    return k0 * (T - T0) + 0.5 * slope * (T - T0) ** 2


def temperature(p):
    """The T of Phi(T) = p."""
    (T0, k0), (T1, k1) = TABLE
    slope = (k1 - k0) / (T1 - T0)
    return T0 + (-k0 + np.sqrt(k0 * k0 + 2.0 * slope * p)) / slope


def exact():
    """(T_i, a function of x giving the exact steady temperature)."""
    def mismatch(T_i):
        q = K_GAS * (T_HOT - T_i) / GAP
        T_o = temperature(phi(T_i) - q * TILE - 0.5 * S * TILE ** 2)
        return H * (T_o - T_INF) - (q + S * TILE)
    lo, hi = T_INF, T_HOT
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if mismatch(mid) < 0.0 else (lo, mid)
    T_i = 0.5 * (lo + hi)
    q = K_GAS * (T_HOT - T_i) / GAP

    def T(x):
        x = np.asarray(x)
        s = x - GAP
        return np.where(x < GAP, T_HOT - q * x / K_GAS, temperature(phi(T_i) - q * s - 0.5 * S * s * s))
    return T_i, q, T


def last(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no snapshot matches {pattern}")
    return files[-1]


def cell_centers(path):
    pts, conn, offs, _, arrays = vtu.read_vtu_cells(path)
    starts = np.concatenate([[0], offs[:-1]])
    x = np.array([pts[conn[s:e], 0].mean() for s, e in zip(starts, offs)])
    return x, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prefix")
    args = ap.parse_args()
    gas = last(args.prefix + "_[0-9]*.vtu")
    tile = last(args.prefix + "_solid_[0-9]*.vtu")
    T_i, q, T = exact()
    worst = 0.0
    for name, path in (("gas", gas), ("tile", tile)):
        x, a = cell_centers(path)
        error = np.abs(a["T"] - T(x)).max()
        worst = max(worst, error)
        print(f"{name}: {os.path.basename(path)}, t = {a['TIME']:.4g} s, T from {a['T'].min():.2f} to "
              f"{a['T'].max():.2f} K, largest error {error:.3g} K")
    print(f"exact: interface {T_i:.2f} K, flux through the gap {q:.1f} W/m^2, out of the tile {q + S * TILE:.1f} W/m^2")
    if worst > TOLERANCE:
        print(f"FAIL: an error above {TOLERANCE} K")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
