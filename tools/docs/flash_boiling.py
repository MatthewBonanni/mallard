"""Figures of flash boiling of superheated droplets, in the particles pages of the user guide
(docs/images/guide/) and the theory manual (docs/images/theory/).

    python tools/docs/flash_boiling.py [--mallard build/src/mallard] [names...]

From the formulas of src/particles/particle_evaporation.h: Adachi et al.'s flash-boiling
heat transfer coefficient against the gas-side coefficient of droplets at rest, and the
adiabatic flash fraction of four liquids (flash_boiling_coefficient). From Mallard runs (a
2D build, about a minute on 2 CPU threads): a 50 um water droplet released 10 to 80 K
superheated into nitrogen at 5 kPa and at its boiling temperature, with and without flash
boiling, against the model's equations integrated here with SciPy and the exact adiabatic
flash fraction, from the mechanism's vapor enthalpy computed with Cantera (flash_boiling).
Prints the largest difference of each run from the exact flash fraction.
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

# Water as in tools/docs/particle_evaporation.py, with Antoine's saturation pressure
RHO_L, CP_L, L_B, T_B, T_C, P_C = 958.0, 4216.0, 2.257e6, 373.15, 647.1, 22.064e6
ANTOINE = (10.19621, 1730.63, -39.724)
P_GAS = 5000.0
D0 = 50e-6
SUPERHEATS = (10.0, 20.0, 40.0, 80.0)
DT, N_STEPS, INTERVAL = 1e-5, 20000, 10


def flash_coefficient(dT):
    """Adachi et al.'s coefficient joined continuously (particles::flash_coefficient), W/m^2/K."""
    dT = np.asarray(dT, dtype=float)
    return np.maximum(760.0 * dT ** 0.26, np.minimum(27.0 * dT ** 2.33, 13800.0 * dT ** 0.39))


def boiling_temperature(p):
    A, B, C = ANTOINE
    return B / (A - math.log10(p)) - C


T_SAT = boiling_temperature(P_GAS)


class Film:
    """The water of the runs in nitrogen at P_GAS and T_SAT: Kirchhoff's latent heat, and the boiling droplet's
    film (Y_f = 2/3 of vapor by the 1/3 rule, at T_SAT) by Cantera."""

    def __init__(self):
        import cantera as ct
        gas = ct.Solution(str(MECHANISM), transport_model="mixture-averaged")
        k_v = gas.species_index("H2O")
        W_v = gas.molecular_weights[k_v]
        vapor = gas.species("H2O").thermo
        h_v = lambda T: vapor.h(T) / W_v  # noqa: E731
        self.latent = h_v(T_SAT) - (h_v(T_B) - L_B) - CP_L * (T_SAT - T_B)
        Y = np.zeros(gas.n_species)
        Y[k_v] = 2.0 / 3.0
        Y[gas.species_index("N2")] = 1.0 / 3.0
        gas.TPY = T_SAT, P_GAS, Y
        self.k = gas.thermal_conductivity


@functools.cache
def film():
    return Film()


def reference(dT0, flash, t):
    """T_p - T_b and M / M0 of the model's equations at times t, integrated with SciPy: in gas at the boiling
    temperature, M c dT/dt = -(M c / tau_h + pi d^2 h) dT and M = M0 exp(-c (T0 - T) / L)."""
    from scipy.integrate import solve_ivp
    f = film()
    M0 = RHO_L * math.pi / 6.0 * D0 ** 3

    def rate(_, y):
        x = max(y[0], 0.0)
        M = M0 * math.exp(-CP_L * (dT0 - x) / f.latent)
        d = (6.0 * M / (math.pi * RHO_L)) ** (1.0 / 3.0)
        loss = 6.0 * f.k * 2.0 / (RHO_L * CP_L * d * d)
        if flash:
            loss += math.pi * d * d * float(flash_coefficient(x)) / (M * CP_L)
        return [-loss * x]

    s = solve_ivp(rate, (0.0, t[-1]), [dT0], t_eval=t, rtol=1e-10, atol=1e-12, method="LSODA")
    return s.y[0], np.exp(-CP_L * (dT0 - s.y[0]) / film().latent)


def chamber(dT0, flash):
    """One droplet at rest, dT0 superheated, in nitrogen at rest at P_GAS and its boiling temperature."""
    A, B, C = ANTOINE
    return f"""[run]
n_steps = {N_STEPS}
dt = {DT!r}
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
p = {P_GAS}
T = {T_SAT!r}
u = [0.0, 0.0]
X = {{ N2 = 1.0 }}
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
diameter = {D0!r}
temperature = {T_SAT + dT0!r}
flash_boiling = "{"adachi" if flash else "none"}"
velocity = [0.0, 0.0]
points = [[0.43, 0.56]]
[[particles.probes]]
name = "drop"
fields = ["D_P", "T_P"]
interval = {INTERVAL}
[particles.liquid]
species = "H2O"
density = {RHO_L}
specific_heat = {CP_L}
latent_heat = {L_B}
boiling_temperature = {T_B}
critical_temperature = {T_C}
critical_pressure = {P_C}
antoine = [{A}, {B}, {C}]
"""


@functools.cache
def history(binary, dT0, flash):
    """(t, T_p - T_b, M / M0) of a run."""
    work = Path(tempfile.mkdtemp())
    (work / "input.toml").write_text(chamber(dT0, flash))
    subprocess.run([str(binary), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    with open(work / "particle_probe_drop.csv") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    names = {name: k for k, name in enumerate(rows[0])}
    out = np.array([[float(r[names["t"]]), float(r[names["MEAN_T_P"]]), float(r[names["MEAN_D_P"]])]
                    for r in rows[1:] if int(r[names["COUNT"]]) > 0])
    t, T, d = out.T
    return np.concatenate([[0.0], t]), np.concatenate([[dT0], T - T_SAT]), np.concatenate([[1.0], (d / D0) ** 3])


def flash_boiling(P, args):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw=dict(wspace=0.27))
    colors = [P["teal"], P["blue"], P["plum"], P["flame"]]
    ms = 1e3
    for dT0, color in zip(SUPERHEATS, colors):
        exact = lambda dT: np.exp(-CP_L * (dT0 - dT) / film().latent)  # noqa: E731
        for flash in (True, False):
            t, dT, m = history(args.mallard, dT0, flash)
            error = np.max(np.abs(m - exact(dT)))
            print(f"flash_boiling: {dT0:g} K, flash {flash}: |M/M0 - exp(-c (T0 - T) / L)| <= {error:.2e}")
            ls = "-" if flash else "--"
            label = f"{dT0:g} K" if flash else None
            a.semilogx(t[1:] * ms, dT[1:] / dT0, color=color, ls=ls, lw=1.6, label=label)
            b.semilogx(t[1:] * ms, 100.0 * (1.0 - m[1:]), color=color, ls=ls, lw=1.6, label=label)
            if flash:
                tr = np.geomspace(t[2], t[-1], 14)
                dTr, mr = reference(dT0, True, tr)
                a.semilogx(tr * ms, dTr / dT0, "o", color=color, ms=4, mfc="none")
                b.semilogx(tr * ms, 100.0 * (1.0 - mr), "o", color=color, ms=4, mfc="none")
        b.axhline(100.0 * (1.0 - exact(0.0)), color=color, lw=0.9, ls=":")
    a.set_xlabel("t (ms)")
    a.set_ylabel(r"superheat $(T_p - T_b) / \Delta T_0$")
    a.set_ylim(0, 1.32)
    a.set_yticks(np.linspace(0, 1, 6))
    a.set_title(f"50 µm water droplet, nitrogen at {P_GAS / 1e3:g} kPa, {T_SAT:.1f} K", fontsize=12)
    a.legend(title=r"initial superheat $\Delta T_0$", fontsize=9.5, title_fontsize=9.5, loc="upper center", ncol=4,
             handlelength=1.4, columnspacing=1.0)
    b.set_xlabel("t (ms)")
    b.set_ylabel("mass evaporated (%)")
    b.set_ylim(0, 17.5)
    b.set_title("solid: flash boiling, dashed: none", fontsize=12)
    b.text(0.02, 0.97, "markers: the model's equations (SciPy)\ndotted: adiabatic flash fraction "
           r"$1 - e^{-c_l \Delta T_0 / L}$", transform=b.transAxes, ha="left", va="top", fontsize=9.5,
           color=P["muted"])
    for ax in (a, b):
        ax.set_xlim(DT * INTERVAL * ms, DT * N_STEPS * ms)
    return fig


# c_l and L at the normal boiling point (NIST Chemistry WebBook, saturated liquid)
LIQUIDS = [("water", 4216.0, 2.257e6), ("n-heptane", 2510.0, 3.17e5), ("liquid methane", 3480.0, 5.10e5),
           ("liquid oxygen", 1700.0, 2.13e5)]


def flash_boiling_coefficient(P):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw=dict(wspace=0.27))
    dT = np.geomspace(0.1, 200.0, 400)
    a.loglog(dT, flash_coefficient(dT), color=P["blue"], lw=2.0, label="flash boiling $h(\\Delta T)$")
    for (c, e, lo, hi), ls in zip([(760.0, 0.26, 0.1, 5.0), (27.0, 2.33, 5.0, 25.0), (13800.0, 0.39, 25.0, 200.0)],
                                  [":", "--", "-."]):
        x = np.geomspace(max(lo / 2.0, 0.1), min(2.0 * hi, 200.0), 200)
        a.loglog(x, c * x ** e, color=P["muted"], lw=0.9, ls=ls)
    k = 0.026  # W/m/K, the film of a boiling water droplet near 300 K
    for d, color in [(5e-6, P["flame"]), (50e-6, P["plum"]), (500e-6, P["teal"])]:
        h = 2.0 * k / d
        a.axhline(h, color=color, lw=1.0, ls="--")
        a.text(0.12, h * 1.15, f"gas side, {d * 1e6:g} µm at rest", color=color, fontsize=9.5, va="bottom")
    a.text(0.12, 2.4e5, "gray: Adachi et al.'s branches,\neach to twice beyond its range", color=P["muted"],
           fontsize=9.5, va="top")
    a.set_xlabel(r"superheat $\Delta T = T_p - T_b(p)$ (K)")
    a.set_ylabel("heat transfer coefficient (W/m²/K)")
    a.set_ylim(30, 3e5)
    a.set_xlim(0.1, 200)
    a.set_title("heat into the bubbles against heat from the gas", fontsize=12)
    a.legend(fontsize=9.5, loc="lower right")
    x = np.linspace(0.0, 60.0, 200)
    for (name, c, L), color in zip(LIQUIDS, [P["blue"], P["flame"], P["teal"], P["plum"]]):
        b.plot(x, 100.0 * (1.0 - np.exp(-c * x / L)), color=color, lw=1.6, label=name)
    b.set_xlabel(r"initial superheat $\Delta T_0$ (K)")
    b.set_ylabel("adiabatic flash fraction (%)")
    b.set_xlim(0, 60)
    b.set_ylim(0, 45)
    b.set_title(r"$1 - e^{-c_l \Delta T_0 / L}$, at the normal boiling point", fontsize=12)
    b.legend(fontsize=9.5, loc="upper left")
    return fig


GUIDE_RUNS = {"flash_boiling": flash_boiling}
THEORY_FIGURES = {"flash_boiling_coefficient": flash_boiling_coefficient}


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
