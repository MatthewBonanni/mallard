#!/usr/bin/env python3
"""Figures of the campaigns tutorial, from the campaigns' own output.

    python plot_campaign.py WORK_DIR [--out DIR]

WORK_DIR holds re_sweep.toml and mesh_study.toml after `python -m mallard.campaign results re_sweep.toml` and
`python -m mallard.campaign convergence mesh_study.toml`: re_sweep.results.csv and mesh_study.convergence/all.json.
Writes campaign_re_sweep (St and C_D against Re, with Williamson's fit of St) and campaign_mesh_study (St and C_D
against h^p, the line to the extrapolated value and the GCI band of the finest mesh), and prints the numbers.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import matplotlib.pyplot as plt  # noqa: E402
from tutfig import render  # noqa: E402

MATH = {"mathtext.fontset": "cm", "svg.fonttype": "path"}


def williamson(re):
    """Williamson (1988): St = -3.3265 / Re + 0.1816 + 1.6e-4 Re, parallel shedding, 49 < Re < 178."""
    return -3.3265 / re + 0.1816 + 1.6e-4 * re


def number(text):
    try:
        return float(text)
    except ValueError:
        return math.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work")
    ap.add_argument("--out", help="output directory (default: docs/images/tutorials)")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.work, "re_sweep.results.csv"))))
    re = np.array([number(r["Re"]) for r in rows])
    st = np.array([number(r["St"]) for r in rows])
    cd = np.array([number(r["Cd"]) for r in rows])
    cd_ci = np.array([number(r["Cd_ci"]) for r in rows])
    for r in rows:
        print(f"Re {r['Re']:>4}: St {number(r['St']):.4f} (Williamson {williamson(number(r['Re'])):.4f}), "
              f"Cd {number(r['Cd']):.4f} +- {number(r['Cd_ci']):.4f}, Cl' {number(r['Cl_amplitude']):.4f}")

    def sweep(th):
        plt.rcParams.update(MATH)
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 3.8))
        fine = np.linspace(50, 175, 200)
        ax.plot(fine, williamson(fine), color=th["ink2"], lw=1.4, ls="--", label="Williamson (1988)")
        ax.plot(re, st, "o", color=th["series"][0], ms=7, label="campaign")
        ax.set_xlabel(r"$Re$")
        ax.set_ylabel(r"$St = f D / U$")
        ax.legend(loc="lower right")
        bx.errorbar(re, cd, yerr=cd_ci, fmt="o", color=th["series"][1], ms=7, capsize=3)
        bx.set_xlabel(r"$Re$")
        bx.set_ylabel(r"mean $C_D$")
        for a in (ax, bx):
            a.set_xlim(50, 175)
        fig.tight_layout()
        return fig

    render(sweep, args.out, "campaign_re_sweep")

    report = json.load(open(os.path.join(args.work, "mesh_study.convergence", "all.json")))
    h = np.array([r["h"] for r in report["runs"]])
    cells = [r["cells"] for r in report["runs"]]
    quantities = {q["name"]: q for q in report["quantities"]}
    for name, q in quantities.items():
        e = q["estimate"]
        print(f"{name}: values {', '.join(f'{v:.4f}' for v in q['values'])} on {cells} cells; order {e['order']}, "
              f"extrapolated {e['extrapolated']}, GCI {e['gci']} ({q['behavior']}, {q['status']}): {q['verdict']}")

    def study(th):
        plt.rcParams.update(MATH)
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
        for ax, name, label, color in zip(axes, ("St", "Cd"), (r"$St$", r"mean $C_D$"), th["series"][:2]):
            q = quantities[name]
            e = q["estimate"]
            phi = np.array(q["values"])
            if e["order"] is None or e["extrapolated"] is None or e["gci"] is None:  # no order: the values alone
                ax.plot(h / h[-1], phi, "o", color=color, ms=7)
                ax.set_xlabel(r"$h / h_1$")
                ax.set_ylabel(label)
                ax.set_title(q["behavior"], fontsize=11)
                continue
            p = e["order"]
            x = (h / h[-1]) ** p
            xs = np.linspace(0, x.max() * 1.05, 50)
            ax.plot(xs, e["extrapolated"] + (phi[-1] - e["extrapolated"]) * xs, color=th["ink2"], lw=1.2, ls="--")
            ax.plot(x, phi, "o", color=color, ms=7)
            band = e["gci"] * abs(phi[-1])
            ax.errorbar([1.0], [phi[-1]], yerr=[band], fmt="none", ecolor=color, capsize=5, lw=1.6)
            ax.plot([0], [e["extrapolated"]], "s", color=th["ink"], ms=6)
            ax.set_xlabel(r"$(h / h_1)^p$" + f", $p$ = {p:.2f}")
            ax.set_ylabel(label)
            ax.set_xlim(-0.05 * x.max(), x.max() * 1.08)
            ax.set_title(f"GCI {100 * e['gci']:.2f}% on the finest mesh", fontsize=11)
        fig.tight_layout()
        return fig

    render(study, args.out, "campaign_mesh_study")


if __name__ == "__main__":
    main()
