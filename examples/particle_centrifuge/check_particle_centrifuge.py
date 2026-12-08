#!/usr/bin/env python3
"""The particle-centrifuge example (examples/particle_centrifuge): the particles
at the end of the run against their exact spirals in solid-body rotation.

    check_particle_centrifuge.py centrifuge [--input input.toml]

In gas rotating at Omega, a particle with Stokes drag and no gravity moves by
tau z'' + z' = i Omega z (z = x + i y), so z(t) = a e^(l1 t) + b e^(l2 t), with
l1, l2 the roots of tau l^2 + l - i Omega = 0 and a + b = z0, a l1 + b l2 =
i Omega z0 (released at the gas velocity). spiral() returns z(t) and the first
time |z| reaches the outer radius, where the wall catches it. Omega and the
radii are read from the input: Omega from u, the outer radius from [mesh]. The
metrics are the largest distance of a particle its spiral keeps inside from its
exact position (position), and the particles the wall caught that are still in
the file or that are missing though their spirals stay inside (catch_mismatches);
exits 1 if one is beyond its tolerance in validate.toml (`mallard validate
particle_centrifuge` runs the case and this script).
"""
import argparse
import cmath
import math
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".." / ".." / "tools"))
from mallard import validate  # noqa: E402


def read_particles(prefix):
    """id, x, y, V_X, V_Y of the particles of the run's last snapshot, PREFIX_particles_<n>.vtkhdf."""
    import h5py

    path = Path(prefix)
    files = sorted(path.parent.glob(path.name + "_particles_*.vtkhdf"), key=lambda f: int(f.stem.rsplit("_", 1)[1]))
    if not files:
        sys.exit(f"no {prefix}_particles_<n>.vtkhdf: run the example first")
    with h5py.File(files[-1], "r") as f:
        g = f["VTKHDF"]
        points, ids, v = g["Points"][:], g["PointData/ID"][:], g["PointData/V"][:]
    return [{"id": int(i), "x": float(p[0]), "y": float(p[1]), "V_X": float(u[0]), "V_Y": float(u[1])}
            for i, p, u in zip(ids, points, v)]


def roots(omega, tau):
    s = cmath.sqrt(1.0 + 4j * omega * tau)
    return (-1.0 + s) / (2.0 * tau), (-1.0 - s) / (2.0 * tau)


def spiral(z0, omega, tau, t):
    """z(t) of a particle released at z0 with the gas velocity i Omega z0."""
    l1, l2 = roots(omega, tau)
    a = z0 * (1j * omega - l2) / (l1 - l2)
    b = z0 - a
    return a * cmath.exp(l1 * t) + b * cmath.exp(l2 * t)


def arrival(z0, omega, tau, r_outer, t_end, dt=1e-3):
    """The first time |z| reaches r_outer before t_end, or None."""
    t = 0.0
    while t < t_end:
        t += dt
        if abs(spiral(z0, omega, tau, t)) >= r_outer:
            return t
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prefix", help="the prefix of the run's particle snapshots ([[write_data]] prefix)")
    ap.add_argument("--input", default=str(HERE / "input.toml"), help="the run's input file")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.input).read_text())
    p, ph = cfg["particles"], cfg["physics"]
    omega = float(re.match(r"-\s*([0-9.eE+-]+)\s*\*\s*y", cfg["initialize"]["u"][0]).group(1))
    tau = p["density"] * p["diameter"] ** 2 / (18.0 * ph["mu"])
    r_outer, t = cfg["mesh"]["r_outer"], cfg["run"]["t_stop"]
    l1, _ = roots(omega, tau)
    print(f"Omega tau = {omega * tau:g}: the spirals grow at {l1.real:.4f} and turn at {l1.imag:.4f} "
          f"({l1.imag / omega:.3f} Omega)")
    rows = {int(r["id"]): r for r in read_particles(args.prefix)}
    worst, mismatches = 0.0, 0
    for k, (x0, y0) in enumerate(p["points"]):
        z0 = complex(x0, y0)
        hit = arrival(z0, omega, tau, r_outer, t)
        if hit is not None:
            ok = k not in rows
            print(f"  particle {k} (r0 = {abs(z0):g}): caught by the outer wall at t = {hit:.2f}"
                  f"{'' if ok else ', but still in the file'}")
            mismatches += not ok
        elif k not in rows:
            print(f"  particle {k} (r0 = {abs(z0):g}): missing, but its spiral stays inside")
            mismatches += 1
        else:
            z = spiral(z0, omega, tau, t)
            err = abs(complex(rows[k]["x"], rows[k]["y"]) - z)
            worst = max(worst, err)
            print(f"  particle {k} (r0 = {abs(z0):g}): r = {abs(z):.4f}, {err:.1e} from its spiral")
    return validate.verdict(HERE, {"position": worst, "catch_mismatches": mismatches})

if __name__ == "__main__":
    sys.exit(main())
