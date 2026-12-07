#!/usr/bin/env python3
"""Checks and figures of the single-droplet evaporation tutorial.

    python plot_droplet.py RUN_DIR [--cold COLD_RUN_DIR] [--out DIR] [--check]

RUN_DIR holds a run of input.toml, COLD_RUN_DIR one of the same droplet
released colder. From the gas, the liquid and the droplet of each, and the
mechanism's thermodynamics and transport through Cantera, this computes
independently of Mallard
- the wet-bulb temperature, where the heat from the gas just evaporates the
  droplet, and the rate K of the d^2 law there, d^2 = d0^2 - K t;
- the droplet's history under the same model, by integrating its mass and
  energy in time (scipy);
and prints Mallard's against them: the droplet released at the wet bulb (its
temperature and the slope of its d^2), the colder droplet's heat-up, and the
slope and d^2 against the measurements of Ranz & Marshall (1952,
ranz_marshall_1952.csv). With --check, exits with an error when one is off by
more than its tolerance. Writes the figures droplet_evaporation_diameter (d^2
against time) and, with --cold, droplet_evaporation_heat_up (the droplets'
temperatures over the first two minutes).
"""
import argparse
import csv
import math
import os
import sys
import tomllib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import matplotlib.pyplot as plt  # noqa: E402
from tutfig import check_legends, render  # noqa: E402

# Tolerances of --check: Mallard against the model computed here, and against the experiment
TOLERANCES = {"wet-bulb temperature (K)": 0.05, "d^2 slope against the model": 0.005,
              "heat-up time against the model": 0.02, "temperature against the model (K)": 0.1,
              "lifetime against the model": 0.005, "cold lifetime against the model": 0.005, "d^2 slope against the experiment": 0.05,
              "RMS d^2 against the experiment (mm^2)": 0.025}


class Model:
    """The d^2 law of a droplet at rest (Sh = Nu = 2), as src/particles/particle_evaporation.h writes it."""

    def __init__(self, run):
        import cantera as ct
        with open(os.path.join(run, "input.toml"), "rb") as f:
            inp = tomllib.load(f)
        init, drops, liquid = inp["initialize"], inp["particles"], inp["particles"]["liquid"]
        self.T0 = float(drops["temperature"])
        self.gas = ct.Solution(os.path.join(run, inp["physics"]["mechanism"]), transport_model="mixture-averaged")
        self.p, self.T_gas = float(init["p"]), float(init["T"])
        self.gas.TPX = self.T_gas, self.p, init["X"]
        self.Y_dry = self.gas.Y.copy()
        self.W_dry = self.gas.mean_molecular_weight
        self.k_v = self.gas.species_index(liquid["species"])
        self.W_v = self.gas.molecular_weights[self.k_v]
        self.vapor = self.gas.species(self.k_v).thermo
        self.rho_l, self.c_l = float(liquid["density"]), float(liquid["specific_heat"])
        self.L_b, self.T_b = float(liquid["latent_heat"]), float(liquid["boiling_temperature"])
        self.antoine = liquid["antoine"]
        self.d0 = float(drops["diameter"])

    def latent(self, T):
        """Kirchhoff's latent heat: the vapor's enthalpy less the liquid's, h_l(T_b) = h_v(T_b) - L_b."""
        h_v = lambda T: self.vapor.h(T) / self.W_v  # noqa: E731
        return h_v(T) - (h_v(self.T_b) - self.L_b) - self.c_l * (T - self.T_b)

    def film(self, Ts):
        """Density, vapor diffusivity, conductivity and B_M of the film by the 1/3 rule, in dry air."""
        A, B, C = self.antoine
        X_s = 10.0 ** (A - B / (Ts + C)) / self.p
        Y_s = X_s * self.W_v / (X_s * self.W_v + (1.0 - X_s) * self.W_dry)
        Y = self.Y_dry * (1.0 - 2.0 / 3.0 * Y_s)
        Y[self.k_v] = 2.0 / 3.0 * Y_s
        self.gas.TPY = Ts + (self.T_gas - Ts) / 3.0, self.p, Y
        return self.gas.density, self.gas.mix_diff_coeffs[self.k_v], self.gas.thermal_conductivity, Y_s / (1.0 - Y_s)

    def rates(self, d, T):
        """Evaporation rate mdot and heat into the liquid Q - mdot L of a droplet of diameter d at T."""
        rho, D, k, B_M = self.film(T)
        mdot = 2.0 * math.pi * d * rho * D * math.log1p(B_M)
        return mdot, 2.0 * math.pi * d * k * (self.T_gas - T) - mdot * self.latent(T)

    def wet_bulb(self):
        """The wet-bulb temperature, where the heat into the liquid vanishes, and K = 8 rho_f D_f ln(1 + B_M) / rho_l."""
        from scipy.optimize import brentq
        T = brentq(lambda T: self.rates(1.0, T)[1], 274.0, self.T_gas, xtol=1e-10)
        rho, D, _, B_M = self.film(T)
        return T, 8.0 * rho * D * math.log1p(B_M) / self.rho_l

    def history(self, t):
        """(d, T, lifetime) at times t of the droplet: dm/dt = -mdot, m c_l dT/dt = Q - mdot L."""
        from scipy.integrate import solve_ivp

        def rhs(_, y):
            m, T = y
            d = (6.0 * max(m, 0.0) / (math.pi * self.rho_l)) ** (1.0 / 3.0)
            mdot, heat = self.rates(d, T)
            return [-mdot, heat / (max(m, 1e-30) * self.c_l)]

        gone = lambda _, y: y[0] - 1e-6 * m0  # noqa: E731
        gone.terminal = True
        m0 = math.pi / 6.0 * self.rho_l * self.d0 ** 3
        s = solve_ivp(rhs, (0.0, 2.0 * t[-1]), [m0, self.T0], method="LSODA", rtol=1e-9, atol=[1e-6 * m0, 1e-9],
                      dense_output=True, events=gone)
        m, T = s.sol(np.minimum(t, s.t[-1]))
        return (6.0 * np.maximum(m, 0.0) / (math.pi * self.rho_l)) ** (1.0 / 3.0), T, s.t[-1]


def probe(model, run):
    """(t, d, T) of the droplet's probe while the droplet lives, from its release."""
    with open(os.path.join(run, "particle_probe_drop.csv")) as f:
        rows = list(csv.reader(line for line in f if line.strip() and not line.startswith("#")))
    col = {name: k for k, name in enumerate(rows[0])}
    a = np.array(rows[1:], dtype=float)
    a = a[a[:, col["COUNT"]] > 0]
    t, d, T = a[:, col["t"]], a[:, col["MEAN_D_P"]], a[:, col["MEAN_T_P"]]
    return np.r_[0.0, t], np.r_[model.d0, d], np.r_[model.T0, T]


def slope(t, d2, d0):
    """Least-squares slope of d^2(t) over 0.2 < d^2 / d0^2 < 0.9, away from the heat-up and the end."""
    sel = (d2 > 0.2 * d0 ** 2) & (d2 < 0.9 * d0 ** 2)
    return -np.polyfit(t[sel], d2[sel], 1)[0]


def settle(t, T, T_wb, within=0.1):
    """The first time after which T stays within `within` of T_wb, interpolated."""
    off = np.abs(T - T_wb) > within
    i = np.nonzero(off)[0][-1]
    return t[i] + (t[i + 1] - t[i]) * (abs(T[i] - T_wb) - within) / (abs(T[i] - T_wb) - abs(T[i + 1] - T_wb))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--cold", help="a run of the droplet released colder, for its heat-up")
    ap.add_argument("--out", help="output directory (default: docs/images/tutorials)")
    ap.add_argument("--check", action="store_true", help="exit with an error when a comparison is off")
    args = ap.parse_args()

    model = Model(args.run)
    cold = Model(args.cold) if args.cold else None
    d0, mm2 = model.d0, 1e6
    T_wb, K = model.wet_bulb()
    t, d, T = probe(model, args.run)
    _, T_ref, life_ref = model.history(t)
    exp = np.loadtxt(os.path.join(HERE, "ranz_marshall_1952.csv"), delimiter=",", comments="#", skiprows=6,
                     dtype=[("t_s", float), ("d2_mm2", float)])

    K_mallard = slope(t, d ** 2, d0)
    fit = np.polyfit(exp["t_s"], exp["d2_mm2"], 1)
    K_exp = -fit[0] / mm2
    scatter = float(np.sqrt(np.mean((exp["d2_mm2"] - np.polyval(fit, exp["t_s"])) ** 2)))
    sel = (d ** 2 > 0.2 * d0 ** 2) & (d ** 2 < 0.9 * d0 ** 2)
    T_plateau = float(np.median(T[sel]))
    rms_exp = float(np.sqrt(np.mean((np.interp(exp["t_s"], t, d ** 2) * mm2 - exp["d2_mm2"]) ** 2)))
    dT = float(np.abs(T - T_ref).max())
    results = [
        ("wet-bulb temperature (K)", T_plateau, T_wb, abs(T_plateau - T_wb)),
        ("d^2 slope against the model", K_mallard * mm2, K * mm2, abs(K_mallard / K - 1)),
        ("lifetime against the model", t[-1], life_ref, abs(t[-1] / life_ref - 1)),
        ("d^2 slope against the experiment", K_mallard * mm2, K_exp * mm2, abs(K_mallard / K_exp - 1)),
        ("RMS d^2 against the experiment (mm^2)", rms_exp, 0.0, rms_exp),
    ]
    if cold:
        tc, dc, Tc = probe(cold, args.cold)
        _, Tc_ref, life_cold_ref = cold.history(tc)
        heat_up, heat_up_ref = settle(tc, Tc, T_wb), settle(tc, Tc_ref, T_wb)
        dT = max(dT, float(np.abs(Tc - Tc_ref).max()))
        results += [("heat-up time against the model", heat_up, heat_up_ref, abs(heat_up / heat_up_ref - 1)),
                    ("cold lifetime against the model", tc[-1], life_cold_ref, abs(tc[-1] / life_cold_ref - 1))]
    results.append(("temperature against the model (K)", dT, 0.0, dT))

    print(f"model: wet bulb {T_wb:.3f} K, K = {K * mm2:.4e} mm^2/s; experiment: K = {K_exp * mm2:.4e} mm^2/s, "
          f"RMS scatter about its own line {scatter:.4f} mm^2")
    failed = []
    for name, mallard, reference, error in results:
        ok = error <= TOLERANCES[name]
        failed += [] if ok else [name]
        print(f"{name:38s} Mallard {mallard:<10.5g} reference {reference:<10.5g} off by {error:<9.3g} "
              f"(tolerance {TOLERANCES[name]:g}) {'ok' if ok else 'FAILED'}")
    if cold:
        print(f"released at {cold.T0:g} K: within 0.1 K of the wet bulb after {heat_up:.1f} s, "
              f"evaporated after {tc[-1]:.1f} s against {t[-1]:.1f} s")

    tt = np.linspace(0.0, d0 ** 2 / K, 50)

    def diameter(th):
        fig, (ax, bx) = plt.subplots(2, 1, figsize=(7.5, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
        line = lambda tm: (d0 ** 2 - K * tm) * mm2  # noqa: E731
        ax.plot(exp["t_s"], exp["d2_mm2"], "o", color=th["ink2"], ms=5, mfc="none",
                label="Ranz & Marshall (1952), experiment")
        ax.plot(t, d ** 2 * mm2, color=th["series"][0], lw=2.2, label=f"Mallard, released at {model.T0:g} K")
        ax.plot(tt, line(tt), color=th["series"][1], lw=1.2, ls="--",
                label=f"$d^2$ law at the wet bulb, K = {K * 1e9:.3f}×10⁻³ mm²/s")
        bx.axhline(0.0, color=th["series"][1], lw=1.2, ls="--")
        bx.plot(exp["t_s"], exp["d2_mm2"] - line(exp["t_s"]), "o", color=th["ink2"], ms=5, mfc="none")
        bx.plot(t, d ** 2 * mm2 - line(t), color=th["series"][0], lw=2.2)
        if cold:
            ax.plot(tc, dc ** 2 * mm2, color=th["series"][2], lw=1.2, ls=":",
                    label=f"Mallard, released at {cold.T0:g} K")
            bx.plot(tc, dc ** 2 * mm2 - line(tc), color=th["series"][2], lw=1.4, ls=":")
        ax.set_xlim(0, 850)
        ax.set_ylim(0, 1.6)
        ax.set_ylabel("$d^2$ (mm²)")
        ax.set_title(f"{d0 * 1e3:g} mm water droplet at rest in dry air at {model.T_gas:g} K, 1 atm", fontsize=11)
        ax.legend(loc="upper right", fontsize=9)
        bx.set_ylim(-0.05, 0.05)
        bx.set_xlabel("t (s)")
        bx.set_ylabel("$d^2$ − law (mm²)")
        check_legends(fig)
        return fig

    def heat(th):
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        ax.axhline(T_wb, color=th["ink2"], lw=0.9, ls=":", label=f"wet bulb, {T_wb:.2f} K")
        for (tm, Tm, Tr), color, T0 in [((t, T, T_ref), th["series"][0], model.T0),
                                         ((tc, Tc, Tc_ref), th["series"][2], cold.T0)]:
            n = tm <= 120.0
            ax.plot(tm[n], Tm[n], color=color, lw=1.8, label=f"Mallard, released at {T0:g} K")
            ax.plot(tm[n][::8], Tr[n][::8], "o", color=color, ms=4, mfc="none", label=f"model, from {T0:g} K")
        ax.axvline(heat_up, color=th["series"][2], lw=0.9, ls="--")
        ax.text(heat_up + 2, 276.0, f"within 0.1 K\nafter {heat_up:.0f} s", color=th["series"][2], fontsize=9,
                va="bottom")
        ax.set_xlim(0, 120)
        ax.set_ylim(274, 286)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("droplet temperature $T_p$ (K)")
        ax.legend(loc="upper right", fontsize=9, ncol=2)
        check_legends(fig)
        return fig

    render(diameter, args.out, "droplet_evaporation_diameter")
    if cold:
        render(heat, args.out, "droplet_evaporation_heat_up")
    if args.check and failed:
        sys.exit("off by more than the tolerance: " + ", ".join(failed))


if __name__ == "__main__":
    main()
