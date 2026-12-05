#!/usr/bin/env python3
"""Compare the circular Couette flow of examples/taylor_couette_rotating with the
exact profile, in both frames.

    python check_taylor_couette.py probe_rotating.csv probe_inertial.csv [--tol 0.01]

The first file is the run in the frame of the inner cylinder (velocities relative to
it, made absolute by adding Omega z x r), the second the run in the laboratory
frame. Each one's azimuthal velocity along the radius, at the last time, is compared
with u_theta = A r + B / r; the largest errors, relative to the inner wall's speed
Omega R1, are printed, and the exit status is 1 if either exceeds --tol.
"""
import argparse
import csv
import math
import sys

OMEGA, R1, R2 = 0.1, 1.0, 2.0


def exact(r):
    A = -OMEGA * R1**2 / (R2**2 - R1**2)
    B = OMEGA * R1**2 * R2**2 / (R2**2 - R1**2)
    return A * r + B / r


def errors(path, w):
    rows = list(csv.DictReader(line for line in open(path) if not line.startswith("#")))
    t_end = max(float(r["t"]) for r in rows)
    out = []
    for row in rows:
        if float(row["t"]) != t_end:
            continue
        x, y = float(row["x"]), float(row["y"])
        r = math.hypot(x, y)
        ux, uy = float(row["U_X"]) - w * y, float(row["U_Y"]) + w * x
        out.append((r, (-y * ux + x * uy) / r - exact(r)))
    return t_end, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rotating")
    ap.add_argument("inertial")
    ap.add_argument("--tol", type=float, default=0.01)
    args = ap.parse_args()
    worst = 0.0
    for name, path, w in (("frame of the inner cylinder", args.rotating, OMEGA), ("laboratory frame", args.inertial, 0.0)):
        t, e = errors(path, w)
        largest = max(abs(d) for _, d in e) / (OMEGA * R1)
        worst = max(worst, largest)
        print(f"{name}: t = {t:g}, largest error of u_theta {largest:.2e} of Omega R1 over {len(e)} points")
    sys.exit(0 if worst <= args.tol else 1)


if __name__ == "__main__":
    main()
