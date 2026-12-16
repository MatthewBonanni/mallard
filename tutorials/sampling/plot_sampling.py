#!/usr/bin/env python3
"""Figures of the sampling tutorial, from the campaigns' own output.

    python plot_sampling.py WORK_DIR [--out DIR]

WORK_DIR holds sobol.toml and sobol_continued.toml after `mallard campaign results` of each:
sobol.results.csv, sobol_continued.results.csv and the point directories. Writes sampling_designs (the 16 points
of the Sobol design and of a Latin hypercube in the (M, gamma) plane), sampling_theory (the error of the pressure ratio
and Mach number behind the shock against the theta-beta-M relation) and sampling_continuation (the time steps each point
took to its steady state, from the uniform inflow and continued), and prints the numbers.
"""
import argparse
import copy
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "wedge"))
import matplotlib.pyplot as plt  # noqa: E402
from oblique_shock import solve  # noqa: E402
from tutfig import render  # noqa: E402

from mallard.campaign import spec  # noqa: E402

MATH = {"mathtext.fontset": "cm", "svg.fonttype": "path"}
RAMP = 8.0


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def steps(directory):
    """Time steps a point took to its steady state: those of its own run, not of the run it continued."""
    with open(os.path.join(directory, "mallard.jsonl")) as f:
        records = [json.loads(line) for line in f]
    return [r for r in records if r.get("type") == "end"][-1]["steps"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--out", help="output directory (default: docs/images/tutorials)")
    args = ap.parse_args()

    campaign = spec.load(os.path.join(args.work, "sobol.toml"))
    sobol = spec.combinations(campaign)
    lhs_campaign = copy.copy(campaign)
    lhs_campaign.design = spec.Design("latin-hypercube", campaign.design.n, 1)
    lhs = spec.combinations(lhs_campaign)
    (m_lo, m_hi), (g_lo, g_hi) = campaign.axis("M").range, campaign.axis("gamma").range
    n = campaign.design.n

    def designs(th):
        plt.rcParams.update(MATH)
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
        for ax, rows, title, color in zip(axes, (sobol, lhs), ("Sobol", "Latin hypercube, seed 1"), th["series"]):
            for k in range(n + 1):
                ax.axvline(m_lo + (m_hi - m_lo) * k / n, color=th["grid"], lw=0.6, zorder=0)
                ax.axhline(g_lo + (g_hi - g_lo) * k / n, color=th["grid"], lw=0.6, zorder=0)
            ax.plot([r["M"] for r in rows], [r["gamma"] for r in rows], "o", color=color, ms=7, zorder=3)
            for i, r in enumerate(rows):
                ax.annotate(str(i), (r["M"], r["gamma"]), xytext=(5, 4), textcoords="offset points", fontsize=8,
                            color=th["ink2"])
            ax.set_xlim(m_lo - 0.04 * (m_hi - m_lo), m_hi + 0.06 * (m_hi - m_lo))
            ax.set_ylim(g_lo - 0.04 * (g_hi - g_lo), g_hi + 0.06 * (g_hi - g_lo))
            ax.grid(False)
            ax.set_title(title, fontsize=11)
            ax.set_xlabel(r"$M$")
        axes[0].set_ylabel(r"$\gamma$")
        fig.tight_layout()
        return fig

    render(designs, args.out, "sampling_designs")

    rows = table(os.path.join(args.work, "sobol.results.csv"))
    m = np.array([number(r["M"]) for r in rows])
    g = np.array([number(r["gamma"]) for r in rows])
    p = np.array([number(r["p_ratio"]) for r in rows])
    m2 = np.array([number(r["M2"]) for r in rows])
    exact = [solve(a, RAMP, b) for a, b in zip(m, g)]
    p_exact = np.array([e["p"] for e in exact])
    m2_exact = np.array([e["mach2"] for e in exact])
    for r, pe, me in zip(rows, p_exact, m2_exact):
        print(f"{r['point']}: p2/p1 {number(r['p_ratio']):.4f} (theory {pe:.4f}, "
              f"{100 * (number(r['p_ratio']) / pe - 1):+.2f}%), M2 {number(r['M2']):.4f} (theory {me:.4f}, "
              f"{100 * (number(r['M2']) / me - 1):+.2f}%)")
    print(f"largest error: p2/p1 {100 * np.max(np.abs(p / p_exact - 1)):.2f}%, "
          f"M2 {100 * np.max(np.abs(m2 / m2_exact - 1)):.2f}%")

    def theory(th):
        plt.rcParams.update(MATH)
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
        for ax, sim, ref, label in zip(axes, (p, m2), (p_exact, m2_exact), (r"$p_2 / p_1$", r"$M_2$")):
            ax.axhline(0, color=th["ink2"], lw=1.2, ls="--", zorder=1)
            sc = ax.scatter(m, 100 * (sim / ref - 1), c=g, cmap="viridis", vmin=g_lo, vmax=g_hi, s=40, zorder=3,
                            edgecolors=th["surface"], linewidths=0.6)
            ax.set_xlim(m_lo - 0.05, m_hi + 0.05)
            ax.set_xlabel(r"$M$")
            ax.set_title(label + r": campaign against the $\theta$-$\beta$-$M$ relation", fontsize=11)
        axes[0].set_ylabel("error (%)")
        bar = fig.colorbar(sc, ax=axes, shrink=0.85, pad=0.02)
        bar.set_label(r"$\gamma$")
        return fig

    render(theory, args.out, "sampling_theory")

    continued = {r["point"]: r for r in table(os.path.join(args.work, "sobol_continued.results.csv"))}
    names = [r["point"] for r in rows]
    fresh = np.array([steps(os.path.join(args.work, r["directory"])) for r in rows])
    cont = np.array([steps(os.path.join(args.work, continued[k]["directory"])) for k in names])
    source_of = {}
    for k in names:
        with open(os.path.join(args.work, continued[k]["directory"], "point.json")) as f:
            source_of[k] = json.load(f).get("continue_from")
    for k, a, b in zip(names, fresh, cont):
        print(f"{k}: {a} steps from the inflow, {b} continued" + (f" from {source_of[k]}" if source_of[k] else ""))
    print(f"total: {fresh.sum()} steps from the inflow, {cont.sum()} continued ({100 * (cont.sum() / fresh.sum() - 1):+.0f}%)")

    def continuation(th):
        plt.rcParams.update(MATH)
        fig, ax = plt.subplots(figsize=(9.6, 3.6))
        x = np.arange(len(names))
        w = 0.4
        ax.bar(x - w / 2, fresh, w, color=th["series"][0], label="from the uniform inflow")
        ax.bar(x + w / 2, cont, w, color=th["series"][1], label="continued from the nearest point")
        ax.set_xticks(x, [str(i) for i in x])
        ax.set_xlabel("point")
        ax.set_ylabel("steps to the steady state")
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.set_ylim(0, max(fresh.max(), cont.max()) * 1.3)
        ax.legend(loc="upper right", ncols=2)
        fig.tight_layout()
        return fig

    render(continuation, args.out, "sampling_continuation")


if __name__ == "__main__":
    main()
