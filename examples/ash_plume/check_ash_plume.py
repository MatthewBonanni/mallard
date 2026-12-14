#!/usr/bin/env python3
"""The ash-plume example (examples/ash_plume): where the ash went, and how fast
it landed.

    check_ash_plume.py RUN_DIR [--input input.toml]

From the run's particle crossings (particle_crossings_<zone>.csv) and its
airborne probe (particle_probe_airborne.csv):

- balance: every parcel the vent injected up to the probe's last sample is
  airborne at that sample, on the floor, or out through a side or the top.
  The injector releases rate x t parcels less the fraction of a parcel it
  carries over (below one), so the metric is rate x t less the parcels
  accounted for, in [0, 1);
- impact: the ash landing farther than --far downwind of the vent (2 by
  default) fell out of the plume through the uniform wind, at its terminal
  velocity in the floor's air, v_t = tau g (1 - rho / rho_p) / f(Re(v_t))
  with Schiller-Naumann's f (Re below 10 here): the metric is the median of -V_Y / v_t(d) over those parcels.

Prints the deposit by diameter (the median distance downwind of the vent of
each fifth of the diameters) and exits 1 if a metric is beyond its tolerance in
validate.toml (`mallard validate ash_plume` runs the case and this script).
"""
import argparse
import csv
import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

ZONES = ["floor", "left", "right", "top"]


def read_csv(path):
    """The rows of a Mallard CSV file as {column: array}, comment lines skipped."""
    with open(path) as f:
        rows = [r for r in csv.reader(line for line in f if not line.startswith("#"))]
    if not rows:
        return {}
    header, data = rows[0], np.array(rows[1:], dtype=float).reshape(-1, len(rows[0]))
    return {name: data[:, k] for k, name in enumerate(header)}


def terminal_velocity(d, rho_p, rho, mu, g):
    """|v_t| = tau g (1 - rho / rho_p) / f(Re(v_t)) with Schiller-Naumann's f, by fixed-point iteration."""
    v0 = rho_p * d * d / (18.0 * mu) * g * (1.0 - rho / rho_p)
    v = v0
    for _ in range(200):
        v = v0 / (1.0 + 0.15 * (rho * v * d / mu) ** 0.687)
    return v


def setup(input_path):
    with open(input_path, "rb") as f:
        cfg = tomllib.load(f)
    p, phys = cfg["particles"], cfg["physics"]
    inj = p["injectors"][0]
    center = inj["region"]["center"][0]
    return {
        "rate": float(inj["rate"]), "x_vent": float(center), "rho_p": float(p["density"]),
        "mu": float(phys["mu"]), "g": -float(cfg["source"]["gravity"][1]), "rho_floor": float(phys["rho_ref"]),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--input", help="the run's input (default RUN_DIR/input.toml)")
    ap.add_argument("--far", type=float, default=2.0, help="distance downwind of the vent beyond which to compare")
    a = ap.parse_args()
    run = Path(a.run_dir)
    s = setup(a.input or run / "input.toml")

    probe = read_csv(run / "particle_probe_airborne.csv")
    step_end, t_end, airborne = int(probe["step"][-1]), float(probe["t"][-1]), int(probe["COUNT"][-1])
    crossed = {z: read_csv(run / f"particle_crossings_{z}.csv") for z in ZONES}
    counts = {z: int(np.sum(c["step"] <= step_end)) if c else 0 for z, c in crossed.items()}
    balance = s["rate"] * t_end - airborne - sum(counts.values())
    print(f"t = {t_end:g}: {s['rate'] * t_end:.1f} parcels injected (rate x t), {airborne} airborne, "
          + ", ".join(f"{n} {z}" for z, n in counts.items()) + f"; unaccounted {balance:.3f}")

    floor = crossed["floor"]
    dist = floor["x"] - s["x_vent"]
    d = floor["D_P"]
    far = dist > a.far
    vt = np.array([terminal_velocity(di, s["rho_p"], s["rho_floor"], s["mu"], s["g"]) for di in d[far]])
    ratio = -floor["V_Y"][far] / vt
    impact = float(np.median(ratio)) if ratio.size else float("nan")
    if ratio.size:
        print(f"{far.sum()} parcels landed more than {a.far:g} downwind of the vent: -V_Y / v_t median {impact:.4f}, "
              f"10-90% [{np.percentile(ratio, 10):.4f}, {np.percentile(ratio, 90):.4f}]")
    edges = np.quantile(d, np.linspace(0, 1, 6))
    print("deposit by diameter (each fifth of the parcels on the floor): median distance downwind of the vent")
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (d >= lo) & (d <= hi)
        print(f"  d in [{lo:.2e}, {hi:.2e}]: {sel.sum():6d} parcels, median {np.median(dist[sel]):.3f}")

    sys.path.insert(0, str(HERE / "../../tools"))
    from mallard import validate

    return validate.verdict(str(HERE), {"balance": balance, "impact": impact})


if __name__ == "__main__":
    sys.exit(main())
