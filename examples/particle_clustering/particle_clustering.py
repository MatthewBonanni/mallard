#!/usr/bin/env python3
"""Clustering of the particle_clustering run's particles against DNS.

    python particle_clustering.py RUN_DIR [--csv clustering.csv] [--plot clustering.png]

For each restart snapshot RUN_DIR/restart/clustering_*.restart (which carry the particles) and each
particle class (one injector, one diameter):

- the Kolmogorov scales at the snapshot's time, from the viscous dissipation of integrals.csv,
  eps = nu (<|omega|^2> + 4/3 <(div u)^2>): eta = (nu^3 / eps)^(1/4), tau_eta = (nu / eps)^(1/2), and the
  class's Stokes number St = tau_p / tau_eta, tau_p = rho_p d^2 / (18 mu);
- the radial distribution function g(r) of the class's particles in the periodic box (pairs closer
  than r, over those of as many uniformly random particles), and the power law g = c0 (eta / r)^c1
  fitted over 0.75 <= r / eta <= 2.75, as Ireland, Bragg & Collins (J. Fluid Mech. 796, 2016, 617)
  fit their DNS;
- the enstrophy the particles see, <|omega|^2> at their cells over its mean over the box: below one
  where they gather in low-vorticity regions.

c1 is compared with Ireland et al.'s DNS at the Stokes number of each class (reference/, interpolated
in log St), where the clustering has had time to form (t >= 2 tau, tau = lambda0 / u' the initial
eddy turnover time). Writes the table to --csv and, with --plot, c1 against St.
"""
import argparse
import glob
import math
import os
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
from mallard import restart  # noqa: E402

FIT = (0.75, 2.75)
REFERENCE = HERE / "reference" / "ireland2016_c1.csv"


def settings(run_dir):
    with open(Path(run_dir) / "input.toml", "rb") as f:
        inp = tomllib.load(f)
    m, ph, pa = inp["mesh"], inp["physics"], inp["particles"]
    u = inp["initialize"]["turbulence"]["intensity"]
    L = inp["initialize"]["turbulence"]["length_scale"]
    k0 = math.sqrt(2 * math.pi) / L  # Passot-Pouquet: L = sqrt(2 pi) / k0
    return dict(n=(m["Nx"], m["Ny"], m["Nz"]), L=m["Lx"], mu=ph["mu"], rho=ph["rho_ref"], rho_p=pa["density"],
                diameters=sorted({j["diameter"] for j in pa["injectors"]}), tau=(2 / k0) / u)


def read_csv(path):
    """{column: values} of a CSV file whose lines starting with # are comments."""
    lines = [ln for ln in open(path) if ln.strip() and not ln.startswith("#")]
    names = lines[0].strip().split(",")
    values = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])
    return {n: values[:, i] for i, n in enumerate(names)}


def dissipation(run_dir, s):
    data = read_csv(Path(run_dir) / "integrals.csv")
    V = s["L"] ** 3
    nu = s["mu"] / s["rho"]
    eps = nu * (data["VORTICITY_SQUARED"] + 4 / 3 * data["DILATATION_SQUARED"]) / V
    return data["t"], eps


def rdf(x, L, r_edges):
    """g(r) at the centers of r_edges' bins: pair counts of x in the periodic box against uniform."""
    tree = cKDTree(np.mod(x, L), boxsize=L)
    pairs = (tree.count_neighbors(tree, r_edges) - len(x)) / 2
    n = len(x)
    shell = np.diff(4 / 3 * np.pi * r_edges ** 3)
    expected = n * (n - 1) / 2 * shell / L ** 3
    return np.diff(pairs) / expected


def enstrophy_cells(r, s):
    """|omega|^2 of every cell of the Cartesian mesh (cell (i, j, k) at (i ny + j) nz + k), spectral."""
    nx, ny, nz = s["n"]
    rho = r["RHO"]
    u = [(r[f"RHOU_{c}"] / rho).reshape(nx, ny, nz) for c in "XYZ"]
    k = [np.fft.fftfreq(n, d=s["L"] / n) * 2 * np.pi for n in (nx, ny, nz)]
    K = np.meshgrid(*k, indexing="ij")
    U = [np.fft.fftn(c) for c in u]

    def d(i, a):
        return np.real(np.fft.ifftn(1j * K[a] * U[i]))
    w = [d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1)]
    return (w[0] ** 2 + w[1] ** 2 + w[2] ** 2).ravel()


def analyze(run_dir):
    s = settings(run_dir)
    t_eps, eps = dissipation(run_dir, s)
    nu = s["mu"] / s["rho"]
    rows, curves = [], []
    files = sorted(glob.glob(str(Path(run_dir) / "restart" / "clustering_*.restart")))
    if not files:
        raise SystemExit(f"{run_dir}: no restart/clustering_*.restart")
    for f in files:
        r = restart.read(f)
        e = float(np.interp(r.t, t_eps, eps))
        eta, tau_eta = (nu ** 3 / e) ** 0.25, (nu / e) ** 0.5
        x = r.arrays["PARTICLE_X"].reshape(-1, 3)
        d = r.arrays["PARTICLE_D"]
        cell = r.arrays["PARTICLE_CELL"].astype(np.int64)
        w2 = enstrophy_cells(r, s)
        edges = eta * np.geomspace(0.25, 16.0, 25)
        edges = edges[edges < s["L"] / 4]
        rc = np.sqrt(edges[1:] * edges[:-1]) / eta
        for dk in s["diameters"]:
            sel = np.isclose(d, dk, rtol=1e-6)
            tau_p = s["rho_p"] * dk ** 2 / (18 * s["mu"])
            g = rdf(x[sel], s["L"], edges)
            fit = (rc >= FIT[0]) & (rc <= FIT[1]) & (g > 0)
            slope, intercept = np.polyfit(np.log(rc[fit]), np.log(g[fit]), 1)
            rows.append(dict(t_over_tau=r.t / s["tau"], St=tau_p / tau_eta, d=dk, n=int(sel.sum()), eta=eta,
                             tau_eta=tau_eta, c0=math.exp(intercept), c1=-slope,
                             enstrophy_ratio=float(w2[cell[sel]].mean() / w2.mean())))
            curves.append(dict(t_over_tau=r.t / s["tau"], St=tau_p / tau_eta, r_over_eta=rc, g=g))
    return s, rows, curves


def reference():
    return read_csv(REFERENCE)


def compare(rows, t_min=2.0):
    ref = reference()
    out = []
    for row in rows:
        if row["t_over_tau"] < t_min - 1e-9 or not ref["St"][0] <= row["St"] <= ref["St"][-1]:
            continue
        dns = np.interp(np.log(row["St"]), np.log(ref["St"]), ref["Re_lambda_88"])
        out.append((row, dns))
    return out


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ref = reference()
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in list(ref)[1:]:
        ax.plot(ref["St"], ref[name], "-", lw=1, label=f"DNS, Re$_\\lambda$ = {name.split('_')[-1]}")
    t = np.array([r["t_over_tau"] for r in rows])
    for tk in np.unique(np.round(t, 3)):
        sel = [r for r in rows if abs(r["t_over_tau"] - tk) < 1e-3]
        ax.plot([r["St"] for r in sel], [r["c1"] for r in sel], "o", label=f"Mallard, t/τ = {tk:.1f}")
    ax.set_xscale("log")
    ax.set_xlabel("St = τ$_p$ / τ$_η$")
    ax.set_ylabel("$c_1$ of g(r) ≈ $c_0$ (η / r)$^{c_1}$")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.savefig(path, dpi=120, bbox_inches="tight")
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--csv", default="clustering.csv")
    ap.add_argument("--plot")
    args = ap.parse_args()
    s, rows, _ = analyze(args.run_dir)
    keys = list(rows[0])
    with open(args.csv, "w") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            f.write(",".join(f"{row[k]:.6g}" for k in keys) + "\n")
    print(f"{'t/tau':>6} {'St':>6} {'c1':>6} {'<w2>p/<w2>':>11}")
    for row in rows:
        print(f"{row['t_over_tau']:6.2f} {row['St']:6.3f} {row['c1']:6.3f} {row['enstrophy_ratio']:11.3f}")
    pairs = compare(rows)
    if pairs:
        diff = np.array([row["c1"] - dns for row, dns in pairs])
        print(f"c1 - DNS (Ireland et al. 2016, Re_lambda = 88) over {len(pairs)} class-snapshots at t >= 2 tau, "
              f"0.05 <= St <= 3: mean {diff.mean():+.3f}, RMS {np.sqrt((diff ** 2).mean()):.3f}, "
              f"largest {diff[np.argmax(np.abs(diff))]:+.3f}")
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
