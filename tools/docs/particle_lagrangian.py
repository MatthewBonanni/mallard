"""Figure of the Lagrangian statistics of particles, in the particles page of
the user guide (docs/images/guide/).

    python tools/docs/particle_lagrangian.py --mallard build/src/mallard

From a run of examples/tracer_statistics (a 2D build, about 2 minutes on 2 CPU
threads): the velocity autocorrelation coefficient RHO of
[[particles.autocorrelation]] and the pair dispersion R2 and DR2 of
[[particles.pairs]] of tracers in solid-body rotation, against the exact
cos(Omega tau), R0^2 and 2 R0^2 (1 - cos(Omega tau)) (particle_lagrangian).
The legends sit above the panels, and the script checks by machine that
neither touches the data.
"""
import argparse
import csv
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "tracer_statistics"


def read_rows(path):
    with open(path) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def run_example(binary):
    """The example's rows: (autocorrelation, pairs, Omega)."""
    toml = (EXAMPLE / "input.toml").read_text()
    omega = float(re.search(r'u = \["-\s*([0-9.eE+-]+)\s*\*\s*y"', toml).group(1))
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(EXAMPLE / "input.toml", Path(tmp) / "input.toml")
        subprocess.run([str(binary), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=tmp, check=True,
                       stdout=subprocess.DEVNULL)
        return (read_rows(Path(tmp) / "particle_autocorrelation_rotation.csv"),
                read_rows(Path(tmp) / "particle_pairs_neighbors.csv"), omega)


def legend_clear(fig, ax, legend):
    """Whether the legend's box overlaps none of the axis' lines and markers (display coordinates)."""
    fig.canvas.draw()
    box = legend.get_window_extent().expanded(1.02, 1.1)
    for line in ax.get_lines():
        xy = ax.transData.transform(np.column_stack(line.get_data()))
        if box.count_contains(xy) > 0:
            return False
        # The segments between the points too
        for a, b in zip(xy[:-1], xy[1:]):
            for s in np.linspace(0.0, 1.0, 20):
                if box.contains(*(a + s * (b - a))):
                    return False
    return True


def figure(binary):
    v, p, omega = run_example(binary)
    angle_v, angle_p = omega * v["TAU"], omega * p["TAU"]
    fine = np.linspace(0.0, max(angle_v.max(), angle_p.max()), 400)
    r0 = p["R2"][0]
    every = slice(None, None, 20)
    checks = []

    def draw(P):
        fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9))
        ax = axes[0]
        ax.plot(fine, np.cos(fine), color=P["muted"], lw=1.4, label=r"exact, $\cos\Omega\tau$")
        ax.plot(angle_v[every], v["RHO"][every], "o", ms=4.5, color=P["teal"], label="Mallard, RHO")
        ax.set_xlabel(r"$\Omega\tau$")
        ax.set_ylabel(r"$\rho(\tau)$")
        ax.set_ylim(-1.1, 1.1)
        ax.set_title("Velocity autocorrelation", pad=44)
        legends = [(ax, ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6,
                                  borderaxespad=0.3))]
        ax = axes[1]
        ax.plot(fine, 2.0 * (1.0 - np.cos(fine)), color=P["muted"], lw=1.4, label="exact")
        ax.plot(fine, np.ones_like(fine), color=P["muted"], lw=1.4)
        ax.plot(angle_p[every], p["DR2"][every] / r0, "o", ms=4.5, color=P["flame"],
                label=r"$\langle|\mathbf{r}-\mathbf{r}_0|^2\rangle/R_0^2$")
        ax.plot(angle_p[every], p["R2"][every] / r0, "s", ms=4.0, color=P["plum"],
                label=r"$\langle|\mathbf{r}|^2\rangle/R_0^2$")
        ax.set_xlabel(r"$\Omega\tau$")
        ax.set_ylim(-0.2, 4.4)
        ax.set_title("Pair dispersion", pad=44)
        legends.append((ax, ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.6,
                                      borderaxespad=0.3, columnspacing=1.0)))
        for a in axes:
            a.set_xlim(0.0, fine[-1])
            a.set_xticks([0, math.pi / 2, math.pi, 3 * math.pi / 2, 2 * math.pi])
            a.set_xticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        fig.tight_layout(w_pad=2.5)
        checks.extend(legend_clear(fig, a, leg) for a, leg in legends)
        return fig

    figstyle.save("particle_lagrangian", draw, rc={"mathtext.fontset": "cm"})
    if not all(checks):
        sys.exit("particle_lagrangian: a legend touches the data")
    rho = np.abs(v["RHO"] - np.cos(angle_v)).max()
    dr2 = np.abs(p["DR2"] / r0 - 2.0 * (1.0 - np.cos(angle_p))).max()
    print(f"  RHO within {rho:.1e} of cos(Omega tau), DR2 / R0^2 within {dr2:.1e}; legends clear of the data")


def figures(binary):
    figure(binary)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", required=True, help="a 2D build's mallard")
    figures(Path(ap.parse_args().mallard).resolve())
