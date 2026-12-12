#!/usr/bin/env python3
"""The cooled-channel example (examples/cooled_channel): the thermally
developed temperature of the air and the wall against the exact mode of the
conjugate Graetz problem.

    check_cooled_channel.py PREFIX      (e.g. solut/channel)

Far from the inlet the temperature decays as T - T_inf = f(y) exp(-beta x).
In the air (Poiseuille mass flux G(y), conductivity k_f)
    k_f (f'' + beta^2 f) + beta cp G(y) f = 0,  f'(0) = 0,
which includes axial conduction. In the wall, g'' + beta^2 g = 0, with T and
the heat flux continuous at the interface y = h and -k_w g' = h_out g on the
cooled face y = h + t. beta is the smallest root of these. The last
snapshots of the air (PREFIX_*.vtu) and the wall (PREFIX_solid_*.vtu) give,
column by column of cells, the air's bulk (mass-flux weighted) temperature,
and the interface temperature and heat flux from the wall's first two rows
of cells. Fitted to a exp(-beta x) + c over the developed stretch (the
constant c takes up the small heating by viscous dissipation), they give
beta, the Nusselt number on the hydraulic diameter 4 h,
Nu = 4 h q / (k_f (T_b - T_i)), and the interface's share of the air's
excess temperature, (T_i - T_inf) / (T_b - T_inf). Exits 1 if beta or Nu is
more than 2% off, or the share more than 0.02.
"""
import argparse
import glob
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, curve_fit

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
from mallard import vtu  # noqa: E402

H, T_WALL = 5.65e-6, 11.3e-6           # half height of the air gap and wall thickness (m), as make_channel_mesh.py
MDOT, K_W, H_OUT = 2.3075e-4, 0.15, 3.0e4
MU, PR, GAMMA = 1.846e-5, 0.72, 1.4
R_GAS = 101325.0 / (1.1768 * 300.0)
CP = GAMMA * R_GAS / (GAMMA - 1.0)
K_F = MU * CP / PR
FIT = (10.0 * H, 30.0 * H)             # the developed stretch, upstream of the outlet's influence
TOLERANCE = 0.02


def mode():
    """(beta, f) of the slowest-decaying mode: T - T_inf = f(y) exp(-beta x), f(0) = 1, over air and wall."""
    P = CP * MDOT / H / K_F

    def air(beta):
        rhs = lambda y, z: [z[1], -(beta ** 2 + beta * P * 1.5 * (1.0 - (y / H) ** 2)) * z[0]]  # noqa: E731
        return solve_ivp(rhs, [0.0, H], [1.0, 0.0], rtol=1e-12, atol=1e-14, dense_output=True)

    def wall(beta, s):
        """The wall's g and g' at y from the air's solution s (T and heat flux continuous at y = h)."""
        a, b = s.y[0, -1], K_F * s.y[1, -1] / (K_W * beta)
        return (lambda y: a * np.cos(beta * (y - H)) + b * np.sin(beta * (y - H)),
                lambda y: beta * (-a * np.sin(beta * (y - H)) + b * np.cos(beta * (y - H))))

    def mismatch(beta):
        g, dg = wall(beta, air(beta))
        return K_W * dg(H + T_WALL) + H_OUT * g(H + T_WALL)
    betas = np.geomspace(1e-3 / H, 1.0 / H, 400)
    r = [mismatch(b) for b in betas]
    k = next(i for i in range(len(r) - 1) if r[i] * r[i + 1] < 0.0)
    beta = brentq(mismatch, betas[k], betas[k + 1], xtol=1e-14)
    s = air(beta)
    g, _ = wall(beta, s)
    return beta, lambda y: np.where(np.asarray(y) <= H, s.sol(np.minimum(y, H))[0], g(y))


def exact():
    """(beta, Nu, interface share) of the slowest-decaying mode."""
    beta, f = mode()
    y = np.linspace(0.0, H, 4001)
    fy, w = f(y), 1.0 - (y / H) ** 2
    T_b = np.trapezoid(w * fy, y) / np.trapezoid(w, y)
    dy = 1e-4 * H
    q = -K_F * (f(H) - f(H - dy)) / dy
    return beta, 4.0 * H * q / (K_F * (T_b - fy[-1])), fy[-1] / T_b


def last(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no snapshot matches {pattern}")
    return files[-1]


def cells(path):
    """Cell centers (x, y), areas and arrays of a 2D snapshot."""
    pts, conn, offs, _, arrays = vtu.read_vtu_cells(path)
    starts = np.concatenate([[0], offs[:-1]])
    c = np.array([pts[conn[s:e], :2].mean(axis=0) for s, e in zip(starts, offs)])
    area = []
    for s, e in zip(starts, offs):
        x, y = pts[conn[s:e], 0], pts[conn[s:e], 1]
        area.append(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return c[:, 0], c[:, 1], np.array(area), arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prefix")
    args = ap.parse_args()
    air_path, wall_path = last(args.prefix + "_[0-9]*.vtu"), last(args.prefix + "_solid_[0-9]*.vtu")
    xa, _, area, a = cells(air_path)
    xw, yw, _, w = cells(wall_path)
    # The wall's columns of cells are the air's: each column gives a station
    columns = np.unique(np.round(xw / H, 6))
    dy = np.unique(np.round((yw - H) / H, 6))[:2] * H
    x, T_b, T_i, q = [], [], [], []
    for cx in columns:
        air_cells = np.abs(xa / H - cx) < 0.5 * (columns[1] - columns[0])
        flux = a["P"][air_cells] / (R_GAS * a["T"][air_cells]) * a["U"][air_cells, 0] * area[air_cells]
        T1, T2 = (w["T"][(np.abs(xw / H - cx) < 1e-6) & (np.abs(yw - H - d) < 1e-3 * H)][0] for d in dy)
        x.append(cx * H)
        T_b.append((flux * a["T"][air_cells]).sum() / flux.sum())
        T_i.append(T1 - (T2 - T1) * dy[0] / (dy[1] - dy[0]))
        q.append(K_W * (T1 - T2) / (dy[1] - dy[0]))
    x, T_b, T_i, q = map(np.array, (x, T_b, T_i, q))
    fit = (x >= FIT[0]) & (x <= FIT[1])
    decay = lambda x, a, beta, c: a * np.exp(-beta * (x - FIT[0])) + c  # noqa: E731
    (a_b, beta, _), _ = curve_fit(decay, x[fit], T_b[fit], p0=(T_b[fit][0] - 300.0, 0.1 / H, 300.0))
    amplitude = lambda values: curve_fit(lambda x, a, c: decay(x, a, beta, c), x[fit], values[fit])[0][0]  # noqa: E731
    a_i, a_q = amplitude(T_i), amplitude(q)
    Nu, share = 4.0 * H * a_q / (K_F * (a_b - a_i)), a_i / a_b
    beta_x, Nu_x, share_x = exact()
    print(f"air: {os.path.basename(air_path)}, wall: {os.path.basename(wall_path)}, t = {a['TIME']:.4g} s; "
          f"bulk T from {T_b.max():.2f} to {T_b.min():.2f} K, fitted over x/h = {FIT[0] / H:g} to {FIT[1] / H:g}")
    print(f"decay length 1/(beta h): {1.0 / (beta * H):.3f} (exact {1.0 / (beta_x * H):.3f}, {beta / beta_x - 1.0:+.2%} in beta)")
    print(f"Nusselt number:          {Nu:.3f} (exact {Nu_x:.3f}, {Nu / Nu_x - 1.0:+.2%})")
    print(f"interface share:         {share:.3f} (exact {share_x:.3f})")
    if abs(beta / beta_x - 1.0) > TOLERANCE or abs(Nu / Nu_x - 1.0) > TOLERANCE or abs(share - share_x) > TOLERANCE:
        print("FAIL")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
