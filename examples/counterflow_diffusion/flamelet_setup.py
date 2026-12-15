#!/usr/bin/env python3
"""Inputs of the flamelet counterflow flame (flamelet.toml) besides its mesh and table.

    python flamelet_setup.py profile reference/U4.csv RUN_DIR
        RUN_DIR/cantera_U4.csv: x, Bilger mixture fraction Z, u, V and T of Cantera's flame,
        the initial state of flamelet.toml
    python flamelet_setup.py scurve chemtab.toml RUN_DIR
        RUN_DIR/scurve.npz: chi_st, branch (0 burning, 1 unstable, 2 extinguished), temperature
        profiles and peak temperature of every flamelet of the table, and the extinction point
        (needs chemtab; run where its table is built, the same configuration)
"""
import argparse
import os

import numpy as np

FUEL, OXIDIZER = "H2:0.25, N2:0.75", "O2:0.21, N2:0.79"
MECHANISM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mechanisms", "h2o2.yaml")


def profile(a):
    import cantera as ct
    d = np.genfromtxt(a.reference, delimiter=",", names=True, skip_header=1)
    g = ct.Solution(MECHANISM, "ohmech")
    species = [n[2:] for n in d.dtype.names if n.startswith("Y_")]
    Z = []
    for row in d:
        g.TPY = row["T"], ct.one_atm, {s: row["Y_" + s] for s in species}
        Z.append(g.mixture_fraction(FUEL, OXIDIZER, basis="mole", element="Bilger"))
    g.TP = 300.0, ct.one_atm
    g.set_equivalence_ratio(1.0, FUEL, OXIDIZER)
    print(f"Z_st = {g.mixture_fraction(FUEL, OXIDIZER, basis='mole', element='Bilger'):.4f}")
    out = os.path.join(a.run_dir, "cantera_U4.csv")
    np.savetxt(out, np.c_[d["z"], np.clip(Z, 0, 1), d["u"], d["V"], d["T"]], delimiter=",", header="x,Z,u,V,T",
               comments="", fmt="%.9e")
    print(f"wrote {out}")


def scurve(a):
    from chemtab import api, config
    cv = api.build(config.load(a.config)).curve
    T = np.array([np.asarray(t) for t in cv.T])
    out = os.path.join(a.run_dir, "scurve.npz")
    np.savez(out, chi=np.array([p.chi_st for p in cv.points]), branch=np.array([p.branch for p in cv.points]),
             T=T, Tmax=T.max(axis=1), ext=np.array(api.extinction(cv)))
    print(f"extinction at chi_st, T_max = {api.extinction(cv)}; wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("profile")
    p.add_argument("reference")
    p.add_argument("run_dir")
    p = sub.add_parser("scurve")
    p.add_argument("config")
    p.add_argument("run_dir")
    a = ap.parse_args()
    {"profile": profile, "scurve": scurve}[a.cmd](a)


if __name__ == "__main__":
    main()
