"""Figures of the entropy-conservative two-point flux (docs/theory/fluxes.md),
from the formulas of src/numerics/riemann_solver.h:

- entropy_production: the rate of the entropy U = -rho s / (gamma - 1) that a
  face of KEEP causes, [v] . F - [rho u_n], for states that differ in density
  and pressure (positive is antidissipative); Ranocha's flux causes none;
- log_mean: the error of the logarithmic mean evaluated as (y - x) / ln(y / x)
  and as Mallard evaluates it (the series near y = x), in double and single
  precision;
- entropy_stable_shu_osher: the density of the Shu-Osher problem (TENO5, 200
  cells) with the Riemann and the entropy-stable dissipation, against TENO5 on
  3,200 cells, from runs of examples/shu_osher (entropy_flux.json, written by
  the runs in the pull request that added it).

    python tools/docs/entropy_flux.py
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm

import figstyle

OUT = figstyle.OUT.parent / "theory"
GAMMA = 1.4


def entropy_variables(rho, u, p):
    s = np.log(p) - GAMMA * np.log(rho)
    return np.stack([(GAMMA - s) / (GAMMA - 1.0) - 0.5 * rho * u * u / p, rho * u / p, -rho / p])


def keep(rho_l, u_l, p_l, rho_r, u_r, p_r):
    u = 0.5 * (u_l + u_r)
    C = 0.5 * (rho_l + rho_r) * u
    e = 0.5 * (p_l / rho_l + p_r / rho_r) / (GAMMA - 1.0)
    return np.stack([C, C * u + 0.5 * (p_l + p_r), C * (e + 0.5 * u_l * u_r) + 0.5 * (p_l * u_r + p_r * u_l)])


def face_entropy_production(flux, rho_r, p_r, u=0.5):
    """[v] . F - [rho u] of a one-dimensional face, left state (1, u, 1)."""
    one = np.ones_like(rho_r)
    F = flux(one, u * one, one, rho_r, u * one, p_r)
    dv = entropy_variables(rho_r, u * one, p_r) - entropy_variables(one, u * one, one)
    return np.sum(dv * F, axis=0) - (rho_r * u - u)


def series_ln_mean(x, y, dtype):
    x, y = dtype(x), dtype(y)
    f2_max = dtype(1e-4) if dtype == np.float64 else dtype(1e-2)
    f2 = (x * (x - dtype(2) * y) + y * y) / (x * (x + dtype(2) * y) + y * y)
    series = (x + y) / (dtype(2) + f2 * (dtype(2) / dtype(3) + f2 * (dtype(2) / dtype(5) + f2 * dtype(2) / dtype(7))))
    with np.errstate(divide="ignore", invalid="ignore"):
        direct = (y - x) / np.log(y / x)
    return np.where(f2 < f2_max, series, direct)


def entropy_production(P):
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    r = np.logspace(np.log10(0.2), np.log10(5.0), 241)
    rho_r, p_r = np.meshgrid(r, r)
    eta = face_entropy_production(keep, rho_r, p_r)
    limit = np.max(np.abs(eta))
    mesh = ax.pcolormesh(r, r, eta, cmap="RdBu_r", norm=SymLogNorm(1e-3, vmin=-limit, vmax=limit), shading="auto",
                         rasterized=True)
    ax.contour(r, r, eta, levels=[0.0], colors=[P["fg"]], linewidths=0.9)
    cb = fig.colorbar(mesh, ax=ax, pad=0.03)
    cb.set_label(r"$[\![\mathbf{v}]\!]\cdot\hat{\mathbf{F}} - [\![\rho u_n]\!]$")
    cb.outline.set_edgecolor(P["muted"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [0.2, 0.5, 1, 2, 5]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
        axis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel(r"$\rho_R/\rho_L$")
    ax.set_ylabel(r"$p_R/p_L$")
    ax.set_title("Entropy rate of a face of KEEP\n" + r"($u_L = u_R = 0.5$, $\rho_L = p_L = 1$); Ranocha's: none",
                 fontsize=12.5)
    figstyle.label(ax, 0.23, 4.0, "antidissipative", P, size=11, ha="left", box=True)
    figstyle.label(ax, 4.4, 0.24, "dissipative", P, size=11, ha="right", box=True)
    return fig


def exact_ln_mean(x, y):
    """(y - x) / ln(y / x) from its series in f = (y - x) / (y + x), in double, for |f| < 1/2."""
    f = (y - x) / (y + x)
    return (x + y) / (2.0 * sum(f ** (2 * k) / (2 * k + 1) for k in range(80)))


def log_mean(P):
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    d = np.logspace(-9, 0, 400)
    for dtype, color, name in ((np.float64, P["blue"], "double"), (np.float32, P["flame"], "single")):
        x = dtype(0.7)
        y = (x * (dtype(1) + d.astype(dtype))).astype(dtype)
        exact = exact_ln_mean(np.float64(x), y.astype(np.float64))
        with np.errstate(divide="ignore", invalid="ignore"):
            direct = (y - x) / np.log(y / x)
        floor = np.finfo(dtype).eps / 8
        for value, ls, lw, what in ((direct, (0, (4, 2)), 1.2, r"$(y - x)/\ln(y/x)$"),
                                    (series_ln_mean(x, y, dtype), "-", 1.8, "Mallard")):
            err = np.abs(value.astype(np.float64) - exact) / exact
            ax.plot(d, np.maximum(np.nan_to_num(err, nan=1.0), floor), color=color, ls=ls, lw=lw,
                    label=f"{what}, {name}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$y/x - 1$")
    ax.set_ylabel("relative error")
    ax.set_title(r"Logarithmic mean $(y - x)/\ln(y/x)$", fontsize=13)
    ax.legend(loc="upper right", fontsize=10.5)
    return fig


def entropy_stable_shu_osher(P):
    data = json.loads((Path(__file__).with_name("entropy_flux.json")).read_text())
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
    runs = (("reference", "TENO5, 3,200 cells", P["muted"], "-", 1.2),
            ("riemann", "Riemann solver", P["blue"], "-", 1.5),
            ("keep", "hybrid, Riemann dissipation", P["teal"], (0, (4, 2)), 1.5),
            ("es", "hybrid, entropy-stable dissipation", P["flame"], "-", 1.5))
    for a in (ax, zoom):
        for key, name, color, ls, lw in runs:
            a.plot(data[key]["x"], data[key]["rho"], color=color, ls=ls, lw=lw, label=name)
        a.set_xlabel(r"$x$")
    ax.set_ylabel(r"$\rho$")
    ax.set_xlim(0, 10)
    zoom.set_xlim(4.6, 7.6)
    zoom.set_ylim(2.9, 4.8)
    zoom.set_title("Behind the shock", fontsize=12)
    ax.set_title("Shu-Osher problem, TENO5 on 200 cells", fontsize=12)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
               fontsize=10.5)
    return fig


FIGURES = {"entropy_production": entropy_production, "log_mean": log_mean,
           "entropy_stable_shu_osher": entropy_stable_shu_osher}


# Computer Modern's fonts encode glyphs off their Unicode points, so the math is drawn as paths
RC = {"mathtext.fontset": "cm", "svg.fonttype": "path"}


# Computer Modern's fonts encode glyphs off their Unicode points, so the math is drawn as paths
RC = {"mathtext.fontset": "cm", "svg.fonttype": "path"}


def figures(names=None):
    for name, draw in FIGURES.items():
        if not names or name in names:
            figstyle.save(name, draw, OUT, RC)


if __name__ == "__main__":
    import sys
    figures(sys.argv[1:])
