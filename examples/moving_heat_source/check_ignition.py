#!/usr/bin/env python3
"""The moving heat source example (examples/moving_heat_source): where and when
the beam ignites the mixture, and the flame it leaves against Cantera's laminar
flame speed.

    check_ignition.py [RUN] [--json FILE]      (RUN: the run directory, default .)

Burnt gas is gas that has lost half its hydrogen (Y_H2 < Y_H2,u / 2): the beam
heats the mixture but cannot consume hydrogen, so only chemistry burns it.

1. When: along the beam's path (probe_path.csv, every 5 steps) every point
   burns while the beam passes over it: within 2 r / v (12 us) of the beam's
   center passing it, the time the beam takes to move two radii, beyond which
   its intensity is below 2% of its peak.
2. Where: across the path at mid-height (probe_across.csv) the gas burns
   first within a beam radius of the path, x_0, and later the farther from
   it; and in no snapshot of the sweep does gas burn ahead of the beam
   (y > y_c(t) + 2 r).
3. On its own: once the beam has left (its power in the domain below 1e-6 of
   its peak), the front keeps moving toward the closed end in every snapshot.
4. Speed: from 0.25 ms (more than a flame time after the beam left), the
   consumption speed -integral(omega_H2) / (rho_u (Y_H2,u - Y_H2,b) L_f), as
   mallard post flame defines it, averaged over the snapshots, within 3% of
   Cantera's 2.3311 m/s (stoichiometric H2/air, 300 K, 1 atm, h2o2.yaml,
   mixture-averaged transport: examples/premixed_flame/reference/flames.csv).
   L_f is the length of the front Y_H2 = Y_H2,u / 2 (oblique, as the sweep
   left it, so longer than the width), rho_u the density of the fresh gas, and
   Y_H2,b the hydrogen the burnt gas keeps at the outlet (about a tenth of the
   fresh gas's: H2 and O2 left at equilibrium at 2400 K). The consumption
   speed holds in any frame; the front's own speed would also count the
   change of its shape, which a front between two walls keeps changing.
Exits 1 on any failure.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
from mallard import vtu  # noqa: E402

# The beam of input.toml: center (X0, Y0 + V t), radius R
X0, Y0, V, R = 8e-4, -4e-4, 25.0, 1.5e-4
S_L = 2.33108026
T_SETTLED = 2.5e-4
TOLERANCE = 0.03
FIELDS = ["RHO", "U", "Y_H2", "OMEGA_H2", "SOURCE_RHOE"]


def grid(path, fields=FIELDS):
    """Time, cell-center x and y, and fields as (nx, ny) arrays (U as U_X) of a snapshot of the Cartesian mesh."""
    t, c, arrays = vtu.read_quads(path, fields)
    if "U" in arrays:
        arrays["U_X"] = arrays.pop("U")[:, 0]
    xs, ys = np.unique(np.round(c[:, 0], 12)), np.unique(np.round(c[:, 1], 12))
    i = np.rint((c[:, 0] - xs[0]) / (xs[1] - xs[0])).astype(int)
    j = np.rint((c[:, 1] - ys[0]) / (ys[1] - ys[0])).astype(int)
    out = {}
    for name, values in arrays.items():
        out[name] = np.empty((xs.size, ys.size))
        out[name][i, j] = values
    return t, xs, ys, out


def beam_y(t):
    return Y0 + V * t


def read_probe(path, along):
    """Times, positions along (x or y) and Y_H2 (time, position) of a line probe."""
    data = np.genfromtxt(path, delimiter=",", names=True, comments="#")
    t = np.unique(data["t"])
    s = np.unique(data[along])
    y_h2 = np.empty((t.size, s.size))
    y_h2[np.searchsorted(t, data["t"]), np.searchsorted(s, data[along])] = data["Y_H2"]
    return t, s, y_h2


def ignition_times(t, y_h2, y_u):
    return np.array([first_below(t, y_h2[:, j], 0.5 * y_u) for j in range(y_h2.shape[1])])


def first_below(t, values, level):
    """Time at which values first fall below level, interpolated between samples."""
    k = np.argmax(values < level)
    if values[k] >= level:
        return np.nan
    if k == 0:
        return t[0]
    a, b = values[k - 1], values[k]
    return t[k - 1] + (t[k] - t[k - 1]) * (a - level) / (a - b)


def front(xs, ys, y_h2, level):
    """Mean x and length of the front, where Y_H2 last rises through level along each row (the one facing the
    closed end); nan if a row has none."""
    out = []
    for row in y_h2.T:
        k = np.nonzero((row[:-1] < level) & (row[1:] >= level))[0]
        if k.size == 0:
            return np.nan, np.nan
        k = k[-1]
        out.append(xs[k] + (xs[k + 1] - xs[k]) * (level - row[k]) / (row[k + 1] - row[k]))
    dy = ys[1] - ys[0]
    return float(np.mean(out)), float(np.sum(np.hypot(np.diff(out), dy)) + dy)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", nargs="?", default=".")
    ap.add_argument("--json", help="write the measurements here")
    args = ap.parse_args()
    ok = True

    def report(good, text):
        nonlocal ok
        ok &= bool(good)
        print(("ok   " if good else "FAIL ") + text)

    t_p, ys, y_p = read_probe(os.path.join(args.run, "probe_path.csv"), "y")
    y_u = y_p[0].max()
    t_ign = ignition_times(t_p, y_p, y_u)
    if np.isnan(t_ign).any():
        report(False, f"when: {np.isnan(t_ign).sum()} of {ys.size} points of the path never burn")
        sys.exit(1)
    speed = 1.0 / np.polyfit(ys, t_ign, 1)[0]
    delay = t_ign - (ys - Y0) / V
    report(np.abs(delay).max() < 2 * R / V,
           f"when: every point of the path burns {1e6 * delay.min():+.2f} to {1e6 * delay.max():+.2f} us from the "
           f"beam's center passing it (2 r / v = {2e6 * R / V:.1f} us); a line through the ignition times sweeps the "
           f"path at {speed:.2f} m/s (beam {V:g} m/s)")

    t_a, xa, y_a = read_probe(os.path.join(args.run, "probe_across.csv"), "x")
    t_x = ignition_times(t_a, y_a, y_u)
    first = int(np.nanargmin(t_x))
    burnt = ~np.isnan(t_x)
    left, right = t_x[:first + 1][burnt[:first + 1]], t_x[first:][burnt[first:]]
    dx = xa[1] - xa[0]
    files = vtu.series(os.path.join(args.run, "solut"), "ignition_[0-9]*")
    snaps = [grid(f) for f in files]
    xs, ys_g = snaps[0][1], snaps[0][2]
    dy = ys_g[1] - ys_g[0]
    ly = ys_g[-1] + 0.5 * dy
    ahead = []
    for t, _, _, g in snaps:
        b = g["Y_H2"] < 0.5 * y_u
        if beam_y(t) - 2 * R < ly and b.any():
            ahead.append(np.broadcast_to(ys_g, b.shape)[b].max() - (beam_y(t) + 2 * R))
    report(abs(xa[first] - X0) < R and np.all(np.diff(left) <= 0) and np.all(np.diff(right) >= 0)
           and max(ahead, default=-1.0) < 0.0,
           f"where: at y = {1e3 * ys_g.mean():.2f} mm the gas burns first at x = {1e3 * xa[first]:.3f} mm "
           f"(path at {1e3 * X0:.3f} mm, beam radius {1e3 * R:.2f} mm), later on both sides; during the sweep the burnt "
           f"gas stays {1e3 * -max(ahead, default=-np.inf):.3f} mm or more behind the beam's leading edge")

    dx = xs[1] - xs[0]
    peak_source = max(np.sum(g["SOURCE_RHOE"]) for _, _, _, g in snaps)
    t_s, x_f, l_f, s_c, u_u = [], [], [], [], []
    for t, _, _, g in snaps:
        if np.sum(g["SOURCE_RHOE"]) > 1e-6 * peak_source:
            continue
        x, length = front(xs, ys_g, g["Y_H2"], 0.5 * y_u)
        fresh = g["Y_H2"] > 0.99 * y_u
        y_b = g["Y_H2"][0].mean()
        t_s.append(t)
        x_f.append(x)
        l_f.append(length)
        u_u.append(g["U_X"][fresh].mean())
        s_c.append(-np.sum(g["OMEGA_H2"]) * dx * dy / (g["RHO"][fresh].mean() * (y_u - y_b) * length))
    t_s, x_f, l_f, s_c, u_u = map(np.array, (t_s, x_f, l_f, s_c, u_u))
    if t_s.size < 3 or t_s[-1] < T_SETTLED:
        report(False, f"on its own: the run ends at {1e3 * snaps[-1][0]:.3f} ms, before the flame can be measured "
                      f"(from {1e3 * T_SETTLED:.2f} ms)")
        sys.exit(1)
    report(not np.isnan(x_f).any() and np.all(np.diff(x_f) > 0),
           f"on its own: from t = {1e3 * t_s[0]:.3f} ms, with the beam gone, the front moves from x = "
           f"{1e3 * x_f[0]:.3f} to {1e3 * x_f[-1]:.3f} mm in {t_s.size} snapshots, never back")

    late = t_s >= T_SETTLED
    s_cons = float(s_c[late].mean())
    report(abs(s_cons / S_L - 1) < TOLERANCE,
           f"speed: from t = {1e3 * T_SETTLED:.2f} ms, consumption speed {s_cons:.3f} m/s "
           f"({100 * (s_cons / S_L - 1):+.1f}%, {s_c[late].min():.3f} to {s_c[late].max():.3f} over "
           f"{late.sum()} snapshots) against Cantera's {S_L:.4f} m/s; front {np.mean(l_f[late]) / ly:.3f} times the "
           f"width, fresh gas at {u_u[late].mean():+.3f} m/s")

    if args.json:
        out = dict(path=dict(y=ys.tolist(), t_ignition=t_ign.tolist(), beam=dict(x0=X0, y0=Y0, v=V, r=R)),
                   across=dict(x=xa.tolist(), t_ignition=[None if np.isnan(v) else v for v in t_x]),
                   front=dict(t=t_s.tolist(), x=x_f.tolist(), length=l_f.tolist(), s_c=s_c.tolist(), u_u=u_u.tolist()),
                   s_consumption=s_cons, s_l=S_L, t_settled=T_SETTLED, width=float(ly))
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
