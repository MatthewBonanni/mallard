"""Figures of the secondary breakup of droplets, in the particles pages of the user guide
(docs/images/guide/) and the theory manual (docs/images/theory/).

    python tools/docs/particle_breakup.py [--mallard build/src/mallard] [names...]

From the formulas of src/particles/particle_breakup.h: the distortion of the Taylor analogy
from rest and the wavelength and growth rate of Reitz's Kelvin-Helmholtz waves
(particle_breakup_models). From Mallard runs (a 2D build, about half a minute on 2 CPU
threads): a 200 um water droplet released at rest into air at 300 K and one atmosphere
streaming at 65 to 300 m/s, its TAB breakup time against the closed form of the damped
oscillator, and its diameter under TAB and KH-RT at 100 m/s (particle_breakup); a 500 um
water droplet at 357 to 440 K in still gas at half an atmosphere, the diameter it bursts into
and the time it takes against the bubbles' growth to the critical void fraction
(particle_flash_breakup). Prints each run's breakup time and the closed form's.
"""
import argparse
import csv
import functools
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
THEORY = figstyle.OUT.parent / "theory"
MECHANISM = ROOT / "mechanisms" / "h2o2.yaml"

# Water at room temperature (as test/particles_breakup_test.cpp), air at 300 K and one atmosphere
RHO_L, CP_L, L_B, T_B, MU_L, SIGMA = 997.0, 4180.0, 2.257e6, 373.15, 8.9e-4, 0.072
P_GAS, T_GAS = 101325.0, 300.0
D0 = 200e-6
SPEEDS = (65.0, 70.0, 80.0, 100.0, 130.0, 170.0, 220.0, 300.0)
DT = 1e-7
R_VAPOR = 461.52
P_FLASH = 0.5 * P_GAS
D_FLASH = 500e-6
T_FLASHES = (357.0, 360.0, 365.0, 372.0, 382.0, 395.0, 412.0, 440.0)
DT_FLASH = 2e-8


@functools.cache
def air_density():
    import cantera as ct
    gas = ct.Solution(str(MECHANISM))
    gas.TPX = T_GAS, P_GAS, {"O2": 0.21, "N2": 0.79}
    return gas.density


def tab_breakup_time(U, r=0.5 * D0):
    """The first time the TAB distortion from rest reaches 1 in a stream at U, or nan: y = We_c (1 - e^(-t / t_d)
    (cos wt + sin wt / (w t_d)))."""
    We_c = air_density() * U * U * r / SIGMA / 12.0
    inv_td = 2.5 * MU_L / (RHO_L * r * r)
    w = math.sqrt(8.0 * SIGMA / (RHO_L * r ** 3) - inv_td ** 2)
    y = lambda t: We_c * (1.0 - math.exp(-t * inv_td) * (math.cos(w * t) + inv_td / w * math.sin(w * t)))  # noqa: E731
    if y(math.pi / w) < 1.0:
        return float("nan")
    a, b = 0.0, math.pi / w
    for _ in range(100):
        m = 0.5 * (a + b)
        a, b = (m, b) if y(m) < 1.0 else (a, m)
    return a


def boiling_temperature(p):
    """Of the water of stream(): Clausius-Clapeyron through its normal boiling point."""
    return 1.0 / (1.0 / T_B - math.log(p / P_GAS) * R_VAPOR / L_B)


def burst_radius(dT, eps):
    """The bubbles' radius at the void fraction eps, n = 5.757e12 exp(-5.279 / dT) per m^3 (Senda et al. 1994)."""
    n = 5.757e12 * np.exp(-5.279 / dT)
    return np.cbrt(3.0 * eps / (4.0 * np.pi * n * (1.0 - eps)))


def burst_time(T, eps=0.55, p=P_FLASH):
    """The bubbles' radius at the burst over their inertial growth rate."""
    p_sat = P_GAS * math.exp(L_B / R_VAPOR * (1.0 / T_B - 1.0 / T))
    return burst_radius(T - boiling_temperature(p), eps) / math.sqrt(2.0 / 3.0 * (p_sat - p) / RHO_L)


def stream(U, breakup, n_steps, p=P_GAS, T=T_GAS, d0=D0, dt=DT, extra=""):
    """One droplet at temperature T at rest in air at p streaming at U along x."""
    return f"""[run]
n_steps = {n_steps}
dt = {dt!r}
[mesh]
type = "cartesian"
Nx = 4
Ny = 4
Lx = 1.0
Ly = 1.0
[[periodic]]
zones = ["left", "right"]
[[periodic]]
zones = ["bottom", "top"]
[initialize]
p = {p}
T = {T_GAS}
u = [{U}, 0.0]
X = {{ O2 = 0.21, N2 = 0.79 }}
[numerics]
preset = "first_order"
[physics]
type = "navier_stokes"
gas = "mixture"
mechanism = "{MECHANISM}"
transport = "mixture_averaged"
[output]
check_interval = 1000000
[particles]
type = "droplet"
diameter = {d0!r}
temperature = {T}
{extra}
velocity = [0.0, 0.0]
points = [[0.43, 0.56]]
[[particles.probes]]
name = "drop"
fields = ["D_P"]
interval = 1
[particles.liquid]
species = "H2O"
density = {RHO_L}
specific_heat = {CP_L}
latent_heat = {L_B}
boiling_temperature = {T_B}
critical_temperature = 647.1
critical_pressure = 22064000.0
viscosity = {MU_L}
surface_tension = {SIGMA}
[particles.breakup]
{breakup}
"""


@functools.cache
def history(binary, U, breakup, n_steps, column="MAX_D_P", **keys):
    """(t, d / d0) of a run, of the largest droplets of its parcels (column MAX_D_P) or the smallest (MIN_D_P)."""
    work = Path(tempfile.mkdtemp())
    (work / "input.toml").write_text(stream(U, breakup, n_steps, **keys))
    subprocess.run([str(binary), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    with open(work / "particle_probe_drop.csv") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    names = {name: k for k, name in enumerate(rows[0])}
    t = np.array([float(r[names["t"]]) for r in rows[1:]])
    d = np.array([float(r[names[column]]) for r in rows[1:]])
    return np.concatenate([[0.0], t]), np.concatenate([[1.0], d / keys.get("d0", D0)])


def particle_breakup(P, args):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw=dict(wspace=0.27))
    us = 1e6
    r = 0.5 * D0
    We = lambda U: air_density() * U * U * r / SIGMA  # noqa: E731
    closed = [(We(U), tab_breakup_time(U) * us) for U in np.geomspace(55.0, 320.0, 400)]
    closed = [(w, t) for w, t in closed if np.isfinite(t)]
    a.loglog(*zip(*closed), color=P["blue"], lw=1.8, label="damped oscillator, closed form")
    runs = []
    for U in SPEEDS:
        t_exact = tab_breakup_time(U)
        t, d = history(args.mallard, U, 'model = "tab"', int(3.0 * t_exact / DT))
        broken = np.nonzero(d < 0.999)[0]
        t_run = t[broken[0]] if broken.size else float("nan")
        print(f"particle_breakup: TAB at {U:g} m/s, We {We(U):.1f}: breakup at {t_run * us:.2f} us, "
              f"closed form {t_exact * us:.2f} us ({100 * (t_run / t_exact - 1):+.2f}%)")
        runs.append((We(U), t_run * us))
    a.loglog(*zip(*runs), "o", color=P["flame"], ms=6, mfc="none", label="Mallard runs")
    a.axvline(6.0, color=P["muted"], lw=0.9, ls=":")
    a.text(6.3, 300.0, "We = 6:\nno breakup\nbelow", color=P["muted"], fontsize=9.5, va="top")
    a.set_xlim(4.0, 200.0)
    a.set_ylim(8.0, 400.0)
    a.set_xlabel(r"Weber number $\rho_g U^2 r / \sigma$")
    a.set_ylabel("TAB breakup time (µs)")
    a.set_title("200 µm water droplet released into an air stream", fontsize=12)
    a.legend(fontsize=9.5, loc="lower left")
    n = 4000
    for breakup, label, color, ls in [('model = "tab"', "TAB", P["flame"], "-"),
                                      ('model = "kh_rt"', "KH-RT, B1 = 40", P["blue"], "-"),
                                      ('model = "kh_rt"\nB1 = 10.0', "KH-RT, B1 = 10", P["teal"], "--")]:
        t, d = history(args.mallard, 100.0, breakup, n)
        b.plot(t * us, d, color=color, lw=1.6, ls=ls, label=label)
        rt = np.nonzero(d < 0.5)[0]
        print(f"particle_breakup: {label} at 100 m/s: largest droplets broken up at {t[rt[0]] * us:.1f} us, "
              f"{d[-1]:.3f} d0 at the end")
    kh = 'model = "kh_rt"'
    t, d = history(args.mallard, 100.0, kh, n, "MIN_D_P")
    shed = np.nonzero(d < 0.999 * history(args.mallard, 100.0, kh, n)[1])[0]
    print(f"particle_breakup: KH-RT, B1 = 40: first child parcel at {t[shed[0]] * us:.1f} us, {d[shed[0]]:.3f} d0")
    b.plot(t[shed] * us, d[shed], color=P["blue"], lw=1.2, ls=":", label="KH-RT, B1 = 40: child parcels")
    b.set_xlim(0.0, n * DT * us)
    b.set_ylim(0.0, 1.45)
    b.set_yticks(np.linspace(0, 1, 6))
    b.set_xlabel("t (µs)")
    b.set_ylabel(r"droplet diameter $d / d_0$")
    b.set_title("at 100 m/s (We = 16)", fontsize=12)
    b.legend(fontsize=9.5, loc="upper center", ncol=2, handlelength=1.6, columnspacing=1.0)
    return fig


def particle_flash_breakup(P, args):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw=dict(wspace=0.27))
    us, um = 1e6, 1e6
    T_b = boiling_temperature(P_FLASH)
    dT = np.geomspace(1.0, 120.0, 300)
    for eps, color in [(0.55, P["blue"]), (0.7, P["teal"])]:
        a.semilogx(dT, 2.0 * burst_radius(dT, eps) * um, color=color, lw=1.8, label=f"bubble spacing, void fraction {eps:g}")
        b.loglog([T - T_b for T in np.linspace(T_b + 1.0, T_b + 120.0, 300)],
                 [burst_time(T, eps) * us for T in np.linspace(T_b + 1.0, T_b + 120.0, 300)], color=color, lw=1.8,
                 label=f"inertial growth, {eps:g}")
        runs = []
        for T in T_FLASHES:
            t_exact = burst_time(T, eps)
            keys = f'flash = "senda"\nvoid_fraction = {eps!r}'
            t, d = history(args.mallard, 0.0, keys, int(1.5 * t_exact / DT_FLASH), p=P_FLASH, T=T, d0=D_FLASH,
                           dt=DT_FLASH, extra='flash_boiling = "none"')
            burst = np.nonzero(d < 0.999)[0]
            t_run, d_run = (t[burst[0]], d[burst[0]] * D_FLASH) if burst.size else (float("nan"), float("nan"))
            d_exact = 2.0 * burst_radius(T - T_b, eps)
            print(f"particle_flash_breakup: {T:g} K, superheat {T - T_b:.1f} K, void fraction {eps:g}: burst at "
                  f"{t_run * us:.2f} us ({100 * (t_run / t_exact - 1):+.2f}%), into {d_run * um:.1f} um "
                  f"({100 * (d_run / d_exact - 1):+.4f}%)")
            runs.append((T - T_b, d_run * um, t_run * us))
        dTs, ds, ts = zip(*runs)
        label = "Mallard runs" if eps == 0.55 else None
        a.semilogx(dTs, ds, "o", color=P["flame"], ms=6, mfc="none", label=label)
        b.loglog(dTs, ts, "o", color=P["flame"], ms=6, mfc="none", label=label)
    a.set_xlim(1.0, 120.0)
    a.set_ylim(0.0, 600.0)
    a.set_xlabel(r"superheat $T_p - T_b(p)$ (K)")
    a.set_ylabel("fragment diameter (µm)")
    a.set_title("what a flashing droplet bursts into", fontsize=12)
    runs_last = lambda ax: sorted(zip(*ax.get_legend_handles_labels()), key=lambda hl: hl[1] == "Mallard runs")  # noqa: E731
    a.legend(*zip(*runs_last(a)), fontsize=9.5, loc="upper right")
    b.set_xlim(1.0, 120.0)
    b.set_xlabel(r"superheat $T_p - T_b(p)$ (K)")
    b.set_ylabel("time to the burst (µs)")
    b.set_title("500 µm water droplet in gas at 0.5 atm", fontsize=12)
    b.legend(*zip(*runs_last(b)), fontsize=9.5, loc="upper right")
    return fig


def particle_breakup_models(P):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw=dict(wspace=0.27))
    wt = np.linspace(0.0, 3.0 * math.pi, 400)
    for We_c, color in zip((0.3, 0.5, 0.7, 1.0), (P["teal"], P["blue"], P["plum"], P["flame"])):
        y = We_c * (1.0 - np.cos(wt))
        reached = np.nonzero(y >= 1.0)[0]
        end = reached[0] + 1 if reached.size else wt.size
        a.plot(wt[:end] / math.pi, y[:end], color=color, lw=1.6, label=f"{12 * We_c:g}")
        if reached.size:
            a.plot(wt[reached[0]] / math.pi, 1.0, "x", color=color, ms=8, mew=1.6)
    a.axhline(1.0, color=P["muted"], lw=0.9, ls=":")
    a.set_xlabel(r"$\omega t / \pi$")
    a.set_ylabel(r"distortion $y = x / (C_b r)$")
    a.set_xlim(0, 3)
    a.set_ylim(0, 1.75)
    a.set_title("TAB from rest, undamped: breakup (x) where y = 1", fontsize=12)
    a.legend(title="We", fontsize=9.5, title_fontsize=9.5, loc="upper center", ncol=4, handlelength=1.4,
             columnspacing=1.0)
    We = np.geomspace(0.1, 1e3, 300)
    for Oh, ls in [(0.0, "-"), (0.1, "--"), (1.0, ":")]:
        Ta = Oh * np.sqrt(We)
        lam = 9.02 * (1 + 0.45 * np.sqrt(Oh)) * (1 + 0.4 * Ta ** 0.7) / (1 + 0.87 * We ** 1.67) ** 0.6
        om = (0.34 + 0.38 * We ** 1.5) / ((1 + Oh) * (1 + 1.4 * Ta ** 0.6))
        b.loglog(We, 0.61 * lam, color=P["blue"], lw=1.6, ls=ls, label=f"Oh = {Oh:g}")
        b.loglog(We, om, color=P["flame"], lw=1.6, ls=ls)
    b.axhline(1.0, color=P["muted"], lw=0.9, ls=":")
    b.text(0.13, 3e3, r"blue: $B_0 \Lambda / r$, orange: $\Omega \sqrt{\rho_l r^3 / \sigma}$", fontsize=9.5,
           va="top", color=P["muted"])
    b.set_xlabel(r"gas Weber number $\rho_g U^2 r / \sigma$")
    b.set_ylabel("Kelvin-Helmholtz wave")
    b.set_xlim(0.1, 1e3)
    b.set_ylim(1e-2, 1e4)
    b.set_title("Reitz's fastest wave", fontsize=12)
    b.legend(fontsize=9.5, loc="upper left", bbox_to_anchor=(0.0, 0.86))
    return fig


GUIDE_RUNS = {"particle_breakup": particle_breakup, "particle_flash_breakup": particle_flash_breakup}
THEORY_FIGURES = {"particle_breakup_models": particle_breakup_models}


def figures(mallard=None, names=None):
    args = argparse.Namespace(mallard=str(Path(mallard).resolve()) if mallard else None)
    want = lambda name: not names or name in names  # noqa: E731
    for name, draw in THEORY_FIGURES.items():
        if want(name):
            figstyle.save(name, draw, THEORY)
    if args.mallard:
        for name, draw in GUIDE_RUNS.items():
            if want(name):
                figstyle.save(name, lambda P, draw=draw: draw(P, args))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", help="2D Mallard executable, for the figures from runs")
    ap.add_argument("names", nargs="*")
    args = ap.parse_args()
    figures(args.mallard, args.names)


if __name__ == "__main__":
    main()
