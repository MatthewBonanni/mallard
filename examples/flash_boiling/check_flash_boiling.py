#!/usr/bin/env python3
"""The flash-boiling example (examples/flash_boiling): the superheated droplet's mass and
temperature against the exact adiabatic flash and the model's equations.

    check_flash_boiling.py [RUN_DIR] [--input input.toml]

Reads the liquid, the droplet and the chamber from the input (by default the input.toml
next to this script) and the run's particle_probe_drop.csv (in RUN_DIR, by default the
current directory). With Cantera's vapor enthalpy of the same mechanism, it computes the
latent heat at the boiling temperature by Kirchhoff's law, L = h_v(T_b) - h_l(T_b), as
Mallard does, and checks:

- the energy balance: in gas at the boiling temperature, which gives no heat, the droplet
  loses M / M0 = exp(-c (T0 - T) / L) at every temperature T, whatever the rate; every
  sample within 1e-6;
- the flash: at the end the superheat is under 1% of its start, and the droplet has lost
  the adiabatic flash fraction 1 - exp(-c dT0 / L) to within that remaining superheat;
- the rate: the times the superheat takes to fall to a half and a tenth of its start, within
  1% of the model's equations (Adachi et al.'s flash rate and the heating rate of a droplet
  at rest, the film's conductivity from Cantera) integrated with SciPy.

Exits 1 on any failure.
"""
import argparse
import csv
import math
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def flash_coefficient(dT):
    """Adachi et al.'s coefficient, W/m^2/K, its branches joined where they cross."""
    return max(760.0 * dT ** 0.26, min(27.0 * dT ** 2.33, 13800.0 * dT ** 0.39))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", nargs="?", default=".")
    ap.add_argument("--input", default=str(HERE / "input.toml"))
    args = ap.parse_args()
    import cantera as ct
    import numpy as np
    from scipy.integrate import solve_ivp

    cfg = tomllib.loads(Path(args.input).read_text())
    liquid, drops, init = cfg["particles"]["liquid"], cfg["particles"], cfg["initialize"]
    rho_l, c_l = liquid["density"], liquid["specific_heat"]
    A, B, C = liquid["antoine"]
    p, T_gas = init["p"], init["T"]
    T_b = B / (A - math.log10(p)) - C
    T0, d0 = drops["temperature"], drops["diameter"]
    dT0 = T0 - T_b
    gas = ct.Solution(str((Path(args.input).parent / cfg["physics"]["mechanism"]).resolve()),
                      transport_model="mixture-averaged")
    k_v = gas.species_index(liquid["species"])
    W_v = gas.molecular_weights[k_v]
    h_v = lambda T: gas.species(k_v).thermo.h(T) / W_v  # noqa: E731
    L = h_v(T_b) - (h_v(liquid["boiling_temperature"]) - liquid["latent_heat"]) - c_l * (T_b - liquid["boiling_temperature"])
    # The boiling droplet's film by the 1/3 rule: at T_b (the gas is at T_b), two thirds vapor
    Y = np.zeros(gas.n_species)
    Y[k_v] = 2.0 / 3.0
    Y[gas.species_index("N2")] = 1.0 / 3.0
    gas.TPY = T_b, p, Y
    k_f = gas.thermal_conductivity

    with open(Path(args.run_dir) / "particle_probe_drop.csv") as f:
        rows = [r for r in csv.reader(f) if r and not r[0].startswith("#")]
    col = {name: k for k, name in enumerate(rows[0])}
    t = np.array([float(r[col["t"]]) for r in rows[1:]])
    T = np.array([float(r[col["MEAN_T_P"]]) for r in rows[1:]])
    m = (np.array([float(r[col["MEAN_D_P"]]) for r in rows[1:]]) / d0) ** 3

    failures = []
    exact = np.exp(-c_l * (T0 - T) / L)
    error = float(np.max(np.abs(m - exact)))
    print(f"gas at {T_gas:.4f} K, boiling temperature {T_b:.4f} K at {p:g} Pa, superheat {dT0:.3f} K, L(T_b) = {L:.6g} J/kg")
    print(f"energy balance: largest |M/M0 - exp(-c (T0 - T) / L)| = {error:.2e}")
    if error > 1e-6:
        failures.append("energy balance")
    flash = 1.0 - math.exp(-c_l * dT0 / L)
    left = (T[-1] - T_b) / dT0
    print(f"end, t = {t[-1]:g} s: superheat {T[-1] - T_b:.3g} K ({100 * left:.3g}% of its start), "
          f"evaporated {100 * (1 - m[-1]):.4f}%, adiabatic flash fraction {100 * flash:.4f}%")
    if left > 0.01 or abs((1 - m[-1]) - flash) > 0.01 * flash:
        failures.append("flash fraction")

    M0 = rho_l * math.pi / 6.0 * d0 ** 3

    def rate(_, y):
        x = max(y[0], 0.0)
        M = M0 * math.exp(-c_l * (dT0 - x) / L)
        d = (6.0 * M / (math.pi * rho_l)) ** (1.0 / 3.0)
        return [-x * (12.0 * k_f / (rho_l * c_l * d * d) + math.pi * d * d * flash_coefficient(x) / (M * c_l))]

    ref = solve_ivp(rate, (0.0, t[-1]), [dT0], dense_output=True, rtol=1e-10, atol=1e-12, method="LSODA")
    tt = np.linspace(0.0, t[-1], 200001)
    x_ref = ref.sol(tt)[0]
    for fraction in (0.5, 0.1):
        t_run = float(np.interp(-fraction, -(T - T_b) / dT0, t))
        t_ref = float(np.interp(-fraction, -x_ref / dT0, tt))
        print(f"superheat to {fraction:g} of its start: {1e3 * t_run:.4f} ms, the model's equations {1e3 * t_ref:.4f} ms "
              f"({100 * (t_run / t_ref - 1):+.2f}%)")
        if abs(t_run / t_ref - 1.0) > 0.01:
            failures.append(f"time to {fraction:g}")
    if failures:
        print("FAILED: " + ", ".join(failures))
        sys.exit(1)
    print("passed")


if __name__ == "__main__":
    main()
