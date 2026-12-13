#!/usr/bin/env python3
"""Initial state and measurements of the FPI flame (examples/premixed_flame/fpi/input.toml).

    python fpi_setup.py profile FULL.csv RUN_DIR [--cells 20]
        RUN_DIR/flame_profile.csv: x, T, the progress variable C = Y_H2O and the velocity u of
        Cantera's unity-Lewis flame (FULL.csv from tools/setup/flame_reference.py --single h2 1.0 300),
        with its largest dT/dx 6 thermal thicknesses from the inlet, the initial state of input.toml;
        prints the flame speed, thickness, mixture fraction and the mesh for --cells per thickness
    python fpi_setup.py speed RUN_DIR [--reference S_L] [--table TABLE.h5] [--hrr-reference PROFILE.csv]
        the displacement speed over the last two flame times (the fresh gas's velocity, the first
        cell's, minus the drift of the front, the place where C_NORM = 0.5) and, with the profile of
        Cantera's flame (examples/premixed_flame/reference/h2_phi1.0_unity.csv), the consumption speed of
        the last output, S_L times its heat release over Cantera's window about the largest dT/dx; against
        Cantera's grid-converged S_L and the table's SL at the run's Z
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tools"))
FUEL, OXIDIZER = "H2:1", "O2:0.21, N2:0.79"
UPSTREAM, LENGTH = 6.0, 15.0  # thermal thicknesses from the inlet to the flame, and of the domain


def cantera_flame(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    g = np.gradient(d["T"], d["x"])
    i = int(np.argmax(g))
    return d, d["u"][0], (d["T"].max() - d["T"][0]) / g[i], d["x"][i]


def profile(a):
    import cantera as ct
    d, s_L, delta, x_f = cantera_flame(a.full)
    gas = ct.Solution(os.path.join(HERE, "..", "..", "..", "mechanisms", "h2o2.yaml"), "ohmech")
    gas.TPY = d["T"][0], ct.one_atm, {k[2:]: d[k][0] for k in d.dtype.names if k.startswith("Y_")}
    Z = gas.mixture_fraction(FUEL, OXIDIZER, basis="mole", element="Bilger")
    x = d["x"] - x_f + UPSTREAM * delta
    out = os.path.join(a.run_dir, "flame_profile.csv")
    np.savetxt(out, np.c_[x, d["T"], d["Y_H2O"], d["u"]], delimiter=",", header="x,T,C,u", comments="", fmt="%.12e")
    n = int(round(LENGTH * a.cells))
    print(f"inflow u = {s_L:.8f} m/s (flame_reference.py's grid-converged S_L is slightly lower), delta_T = {delta:.9e} m, Z = {Z:.17g}, flame time {delta / s_L:.9e} s")
    print(f"mesh: Nx = {n}, Lx = {LENGTH * delta:.17g} m, Ly = {delta / a.cells:.17g} m; wrote {out}")


def front(x, c):
    k = int(np.argmax(c >= 0.5))
    return x[k - 1] + (0.5 - c[k - 1]) * (x[k] - x[k - 1]) / (c[k] - c[k - 1])


def speed(a):
    import glob

    from mallard.vtu import read_vtu_cells
    snaps = []
    for path in sorted(glob.glob(os.path.join(a.run_dir, "solut", "flame_*.vtu"))):
        pts, conn, offs, _, arrays = read_vtu_cells(path)
        starts = np.concatenate([[0], offs[:-1]])
        x = np.array([pts[conn[s:e], 0].mean() for s, e in zip(starts, offs)])
        o = np.argsort(x)
        snaps.append((float(np.asarray(arrays["TIME"]).ravel()[0]), x[o], {k: np.asarray(v)[o] for k, v in arrays.items()
                                                                          if np.ndim(v) == 1 and np.size(v) == x.size}))
    snaps.sort(key=lambda s: s[0])
    t = np.array([s[0] for s in snaps])
    xf = np.array([front(s[1], s[2]["C_NORM"]) for s in snaps])
    u_fresh = np.array([s[2]["U_X"][0] for s in snaps])  # the inlet's characteristic state, below the given u
    window = t >= t[-1] - 2.0 * a.flame_time
    drift = np.polyfit(t[window], xf[window], 1)[0]
    s_d = u_fresh[window].mean() - drift
    print(f"{len(t)} outputs to t = {t[-1] * 1e3:.4f} ms; fresh gas at {u_fresh[window].mean():.5f} m/s, "
          f"front drift {drift:+.5f} m/s over the last two flame times")
    results = [("displacement speed S_d", s_d)]
    if a.hrr_reference:
        ref = np.genfromtxt(a.hrr_reference, delimiter=",", names=True, skip_header=1)
        _, x, f = snaps[-1]
        xs = x - x[int(np.argmax(np.gradient(f["T"], x)))]
        m = (xs >= ref["x"][0]) & (xs <= ref["x"][-1])
        ratio = np.trapezoid(f["HRR"][m], xs[m]) / np.trapezoid(ref["hrr"], ref["x"])
        results.append(("consumption speed S_c (heat release against Cantera's over its window)", ratio * a.reference))
    SL = None
    if a.table:
        import h5py
        with h5py.File(a.table) as h5:
            SL = float(np.interp(a.Z, h5["axes/Z"][()], h5["fields/SL"][()][:, 0]))
    for name, v in results:
        line = f"{name} = {v:.5f} m/s: {100 * (v / a.reference - 1):+.2f}% against Cantera's S_L {a.reference:.5f}"
        print(line + (f", {100 * (v / SL - 1):+.2f}% against the table's SL {SL:.5f}" if SL else ""))
    with open(os.path.join(a.run_dir, "front.csv"), "w") as out:
        out.write("t,x_front,u_fresh\n")
        for row in zip(t, xf, u_fresh):
            out.write(",".join(f"{v:.9e}" for v in row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("full")
    p.add_argument("run_dir")
    p.add_argument("--cells", type=float, default=20.0)
    p = sub.add_parser("speed")
    p.add_argument("run_dir")
    p.add_argument("--flame-time", type=float, default=1.785e-4)
    p.add_argument("--reference", type=float, default=1.637007536)
    p.add_argument("--table")
    p.add_argument("--Z", type=float, default=0.028511625275782087)
    p.add_argument("--hrr-reference")
    a = ap.parse_args()
    {"profile": profile, "speed": speed}[a.cmd](a)


if __name__ == "__main__":
    main()
