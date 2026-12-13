#!/usr/bin/env python3
"""References and plots of the evaporating droplets in turbulence (input.toml).

    python droplet_turbulence.py RUN_DIR OUTPUT_BASE

From the run's particle_probe_box.csv and integrals.csv: the droplets' mean d^2
and their number, and the gas's mean temperature, against three references
computed here, independently of Mallard, with Cantera's thermodynamics and
mixture-averaged transport of the same mechanism and CoolProp's saturated
water (the liquid's enthalpy, as Mallard's, the vapor's at the boiling point
less the latent heat there, plus the integral of its specific heat):

- an isolated droplet in the box's initial air, at rest (Abramzon and
  Sirignano's film model at Re = 0, the droplet's temperature from its heat
  balance): how fast one droplet would evaporate if the gas stayed hot and dry;
- the well-mixed box: every droplet the same, in gas of the box's mean state,
  closed and at constant volume, the gas cooling and humidifying as the
  droplets evaporate: the dilute, unclustered limit of the run;
- the end state: the uniform gas at constant volume once every droplet has
  evaporated, which mass and energy conservation fix exactly.

Writes OUTPUT_BASE-{light,dark}.svg and prints the comparisons.
"""
import argparse
import math
import os
import sys
from pathlib import Path

import cantera as ct
import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.integrate import quad, solve_ivp

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
MECHANISM = HERE.parents[1] / "mechanisms" / "h2o2.yaml"
# input.toml
L_BOX, T_GAS, P_GAS, D0, T0, N_DROPS = 0.02, 800.0, 101325.0, 15.0e-6, 300.0, 60 ** 3
AIR = {"O2": 0.21, "N2": 0.79}
P_BOIL = 101325.0


class Water:
    def __init__(self):
        self.gas = ct.Solution(str(MECHANISM), "ohmech", transport_model="mixture-averaged")
        self.k = self.gas.species_index("H2O")
        self.W = self.gas.molecular_weights[self.k]
        self.vapor = self.gas.species("H2O").thermo
        self.T_b = PropsSI("T", "P", P_BOIL, "Q", 0, "Water")
        self.h_ref = self.h_vapor(self.T_b) - self.latent(self.T_b)

    def h_vapor(self, T):
        return self.vapor.h(T) / self.W

    @staticmethod
    def latent(T):
        return PropsSI("H", "T", T, "Q", 1, "Water") - PropsSI("H", "T", T, "Q", 0, "Water")

    @staticmethod
    def cp(T):
        return PropsSI("C", "T", T, "Q", 0, "Water")

    @staticmethod
    def rho(T):
        return PropsSI("D", "T", T, "Q", 0, "Water")

    @staticmethod
    def p_sat(T):
        return PropsSI("P", "T", T, "Q", 0, "Water")

    def h_liquid(self, T):
        return self.h_ref + quad(self.cp, self.T_b, T)[0]

    def transfer(self, M, Tp, T, Y, p):
        """mdot and heat Q of a droplet of mass M at Tp at rest in gas (T, Y, p), Abramzon-Sirignano at Re = 0."""
        g = self.gas
        Ts = min(Tp, self.T_b)
        X_s = min(self.p_sat(Ts) / p, 1.0)
        Y_v = Y[self.k]
        g.TPY = T, p, Y
        n_dry = sum(Y[i] / g.molecular_weights[i] for i in range(g.n_species) if i != self.k)
        W_dry = (1.0 - Y_v) / n_dry
        Y_s = X_s * self.W / (X_s * self.W + (1.0 - X_s) * W_dry)
        T_f = Ts + (T - Ts) / 3.0
        Y_f = Y_s + (Y_v - Y_s) / 3.0
        Yf = np.array(Y) * (1.0 - Y_f) / (1.0 - Y_v)
        Yf[self.k] = Y_f
        g.TPY = T_f, p, Yf
        rho_f, D_f, k_f, cp_f = g.density, g.mix_diff_coeffs[self.k], g.thermal_conductivity, g.cp_mass
        cp_v = self.vapor.cp(T_f) / self.W
        d = (6.0 * M / (math.pi * self.rho(Tp))) ** (1.0 / 3.0)
        B_M = (Y_s - Y_v) / (1.0 - Y_s)
        mdot = math.pi * d * rho_f * D_f * 2.0 * math.log1p(B_M)
        Le = k_f / (rho_f * cp_f * D_f)
        B_T = (1.0 + B_M) ** (cp_v / cp_f / Le) - 1.0
        G = math.log1p(B_T) / B_T if B_T > 1e-9 else 1.0
        Q = math.pi * d * k_f * 2.0 * G * (T - Ts)
        return mdot, Q, d, Ts


def isolated(w, t_end):
    Y = ct.Solution(str(MECHANISM), "ohmech")
    Y.TPX = T_GAS, P_GAS, AIR
    Y = Y.Y.copy()
    M0 = w.rho(T0) * math.pi / 6.0 * D0 ** 3

    def rhs(t, y):
        M, Tp = y
        mdot, Q, d, Ts = w.transfer(max(M, 1e-30), Tp, T_GAS, Y, P_GAS)
        return [-mdot, (Q - mdot * w.latent(Ts)) / (M * w.cp(Tp))]

    gone = lambda t, y: y[0] - 1e-6 * M0  # noqa: E731
    gone.terminal = True
    s = solve_ivp(rhs, (0, t_end), [M0, T0], events=gone, max_step=2e-5, rtol=1e-7, atol=[1e-6 * M0, 1e-6])
    d = (6.0 * s.y[0] / (math.pi * np.array([w.rho(T) for T in s.y[1]]))) ** (1.0 / 3.0)
    return s.t, (d / D0) ** 2, s.y[1]


def gas_state(m_air, Y_air, m_v, U, V, g, k):
    m = m_air + m_v
    Y = Y_air * m_air / m
    Y[k] += m_v / m
    g.Y = Y
    g.UV = U / m, V / m
    return g.T, g.P, g.Y.copy()


def well_mixed(w, t_end):
    V = L_BOX ** 3
    g = ct.Solution(str(MECHANISM), "ohmech")
    g.TPX = T_GAS, P_GAS, AIR
    m_air, Y_air, U0 = g.density * V, g.Y.copy(), g.int_energy_mass * g.density * V
    M0 = w.rho(T0) * math.pi / 6.0 * D0 ** 3
    k = w.k

    def rhs(t, y):
        M, Tp, m_v, U = y
        T, p, Y = gas_state(m_air, Y_air, m_v, U, V, g, k)
        mdot, Q, d, Ts = w.transfer(max(M, 1e-30), Tp, T, Y, p)
        return [-mdot, (Q - mdot * w.latent(Ts)) / (M * w.cp(Tp)), N_DROPS * mdot,
                N_DROPS * (mdot * (w.h_liquid(Ts) + w.latent(Ts)) - Q)]

    gone = lambda t, y: y[0] - 1e-6 * M0  # noqa: E731
    gone.terminal = True
    s = solve_ivp(rhs, (0, t_end), [M0, T0, 0.0, U0], events=gone, max_step=2e-5, rtol=1e-7,
                  atol=[1e-6 * M0, 1e-6, 1e-6 * M0, 1e-9 * abs(U0) + 1e-12])
    d = (6.0 * s.y[0] / (math.pi * np.array([w.rho(T) for T in s.y[1]]))) ** (1.0 / 3.0)
    Tg = np.array([gas_state(m_air, Y_air, s.y[2][i], s.y[3][i], V, g, k)[0] for i in range(len(s.t))])
    return s.t, (d / D0) ** 2, s.y[1], Tg


def end_state(w):
    """Uniform gas at constant volume once all the liquid has evaporated: (T, p, Y_H2O)."""
    V = L_BOX ** 3
    g = ct.Solution(str(MECHANISM), "ohmech")
    g.TPX = T_GAS, P_GAS, AIR
    m_air, Y_air = g.density * V, g.Y.copy()
    m_l = N_DROPS * w.rho(T0) * math.pi / 6.0 * D0 ** 3
    U = g.int_energy_mass * m_air + m_l * w.h_liquid(T0)
    T, p, Y = gas_state(m_air, Y_air, m_l, U, V, g, w.k)
    return T, p, Y[w.k], m_l / m_air


def read_csv(path):
    with open(path) as f:
        lines = [ln for ln in f if not ln.startswith("#")]
    names = [n.strip().strip('"') for n in lines[0].split(",")]
    rows = [ln.split(",") for ln in lines[1:] if ln.strip() and ln.split(",")[0].strip().isdigit()]
    data = np.array(rows, dtype=float)
    return {n: data[:, i] for i, n in enumerate(names)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("output_base")
    a = ap.parse_args()
    probe = read_csv(os.path.join(a.run_dir, "particle_probe_box.csv"))
    integ = read_csv(os.path.join(a.run_dir, "integrals.csv"))
    t_end = max(probe["t"].max(), integ["t"].max())
    w = Water()
    T_end, p_end, Y_end, loading = end_state(w)
    ti, d2i, Tpi = isolated(w, t_end)
    tm, d2m, Tpm, Tgm = well_mixed(w, t_end)
    t_run, d2_run, n_run = probe["t"], probe["MEAN_D_P * D_P"] / D0 ** 2, probe["COUNT"] / N_DROPS
    Tg_run = integ["TEMPERATURE"] / L_BOX ** 3
    print(f"liquid loading {loading:.4f}")
    print(f"isolated droplet: lifetime {ti[-1] * 1e3:.3f} ms, wet bulb {Tpi.max():.1f} K")
    print(f"well-mixed box: lifetime {tm[-1] * 1e3:.3f} ms, gas at {Tgm[-1]:.1f} K at the end")
    print(f"end state (constant volume, all evaporated): T = {T_end:.2f} K, p = {p_end:.0f} Pa, Y_H2O = {Y_end:.5f}")
    print(f"run: last t = {integ['t'][-1] * 1e3:.3f} ms, mean gas T = {Tg_run[-1]:.2f} K "
          f"({Tg_run[-1] - T_end:+.2f} K from the end state), droplets left {probe['COUNT'][-1]:.0f}")
    inside = integ["t"] <= tm[-1]
    dT = np.abs(Tg_run[inside] - np.interp(integ["t"][inside], tm, Tgm))
    print(f"run: mean gas T within {dT.max():.2f} K of the well-mixed box while it has liquid")
    for i, frac in enumerate((0.5, 0.1)):
        k = np.argmax(n_run < frac) if np.any(n_run < frac) else None
        if k:
            print(f"run: {1 - frac:.0%} of the droplets gone at t = {t_run[k] * 1e3:.3f} ms")

    plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "mathtext.fontset": "cm",
                         "svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 12})
    for theme, fg, muted, c_run, c_iso, c_mix in (("light", "#1f1a1d", "#6b6166", "#d9730d", "#2f6db5", "#12655f"),
                                                  ("dark", "#ece4e7", "#a99ea3", "#f2a04d", "#7fb0ea", "#5fcfc1")):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw=dict(wspace=0.28))
        fig.patch.set_alpha(0)
        ax1.plot(ti * 1e3, d2i, color=c_iso, lw=1.8, ls="--", label="isolated droplet, 800 K dry air")
        ax1.plot(tm * 1e3, d2m, color=c_mix, lw=1.8, ls="-.", label="well-mixed box")
        ax1.plot(t_run * 1e3, d2_run, color=c_run, lw=2.2, label=r"Mallard, mean $d^2$ of the droplets left")
        ax1.plot(t_run * 1e3, n_run, color=c_run, lw=1.4, ls=":", label="Mallard, fraction of droplets left")
        ax1.set_xlabel("t [ms]")
        ax1.set_ylabel(r"$d^2 / d_0^2$")
        ax1.set_ylim(0, 1.15)
        ax1.set_xlim(0, t_end * 1e3)
        ax2.plot(tm * 1e3, Tgm, color=c_mix, lw=1.8, ls="-.", label="well-mixed box")
        ax2.plot(integ["t"] * 1e3, Tg_run, color=c_run, lw=2.2, label="Mallard, mean gas temperature")
        ax2.axhline(T_end, color=muted, lw=1.2, ls=":", label=f"end state, all evaporated: {T_end:.1f} K")
        ax2.set_xlabel("t [ms]")
        ax2.set_ylabel("T [K]")
        ax2.set_xlim(0, t_end * 1e3)
        for ax in (ax1, ax2):
            ax.legend(frameon=False, fontsize=10, labelcolor=fg, loc="lower left", bbox_to_anchor=(0, 1.02),
                      borderaxespad=0)
            ax.set_facecolor("none")
            for s in ("left", "bottom"):
                ax.spines[s].set_color(muted)
            ax.tick_params(colors=muted, labelcolor=fg)
            ax.xaxis.label.set_color(fg)
            ax.yaxis.label.set_color(fg)
        fig.savefig(f"{a.output_base}-{theme}.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
