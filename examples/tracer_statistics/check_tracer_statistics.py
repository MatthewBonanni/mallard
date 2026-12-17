#!/usr/bin/env python3
"""The tracer-statistics example (examples/tracer_statistics): the velocity
autocorrelation and the pair dispersion of tracers in solid-body rotation
against their exact values, and their single-particle dispersion.

    check_tracer_statistics.py [--dir .] [--input input.toml]

A rigid rotation at Omega turns every velocity and every separation by
Omega tau, so the autocorrelation coefficient is RHO = cos(Omega tau), the
mean squared separation R2 of the pairs keeps its value at the origin, and
DR2 = <|r - r0|^2> = 2 R2 (1 - cos(Omega tau)); every position turns about
the axis too, so the mean squared displacement is X2 = 2 <|x|^2> (1 - cos(Omega
tau)), with <|x|^2> that of the input's lattice. Omega is read from the
input's u. The metrics are the largest differences, over the rows, of RHO from
cos(Omega tau) (rho), of DR2 / R2(0) from 2 (1 - cos(Omega tau)) (dr2), of
R2 / R2(0) from 1 (r2) and of X2 / <|x|^2> from 2 (1 - cos(Omega tau)) (x2); exits 1 if one is beyond its tolerance in validate.toml
(`mallard validate tracer_statistics` runs the case and this script).
"""
import argparse
import csv
import math
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / ".." / ".." / "tools"))
from mallard import validate  # noqa: E402


def read_rows(path):
    """The rows of a statistics file as {column: float}, without its comment lines."""
    if not path.exists():
        sys.exit(f"no {path}: run the example first")
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(line for line in f if not line.startswith("#"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default=".", help="the run's directory")
    ap.add_argument("--input", default=str(HERE / "input.toml"), help="the run's input file")
    args = ap.parse_args()
    cfg = tomllib.loads(Path(args.input).read_text())
    omega = float(re.match(r"-\s*([0-9.eE+-]+)\s*\*\s*y", cfg["initialize"]["u"][0]).group(1))
    auto = cfg["particles"]["autocorrelation"][0]
    pairs = cfg["particles"]["pairs"][0]
    v = read_rows(Path(args.dir) / auto.get("file", f"particle_autocorrelation_{auto['name']}.csv"))
    p = read_rows(Path(args.dir) / pairs.get("file", f"particle_pairs_{pairs['name']}.csv"))
    rho = max(abs(r["RHO"] - math.cos(omega * r["TAU"])) for r in v)
    r0 = p[0]["R2"]
    dr2 = max(abs(r["DR2"] / r0 - 2.0 * (1.0 - math.cos(omega * r["TAU"]))) for r in p)
    r2 = max(abs(r["R2"] / r0 - 1.0) for r in p)
    lattice = cfg["particles"]["lattice"]
    axes = [[lo + (hi - lo) * i / (n - 1) for i in range(n)]
            for lo, hi, n in zip(lattice["lo"], lattice["hi"], lattice["n"])]
    x0 = sum(c * c for c in axes[0]) / len(axes[0]) + sum(c * c for c in axes[1]) / len(axes[1])
    x2 = max(abs(r["X2"] / x0 - 2.0 * (1.0 - math.cos(omega * r["TAU"]))) for r in v)
    print(f"{len(v)} rows to Omega tau = {omega * v[-1]['TAU']:.3f}, {int(v[0]['COUNT'])} tracers, "
          f"{int(p[0]['COUNT'])} pairs")
    return validate.verdict(HERE, {"rho": rho, "dr2": dr2, "r2": r2, "x2": x2})


if __name__ == "__main__":
    sys.exit(main())
