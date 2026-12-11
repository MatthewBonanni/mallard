#!/usr/bin/env python3
"""Compare the circular Couette flow of examples/taylor_couette_rotating with the
exact profile, in both frames.

    python check_taylor_couette.py probe_rotating.csv probe_inertial.csv

The first file is the run in the frame of the inner cylinder (velocities relative to
it, made absolute by adding Omega z x r), the second the run in the laboratory
frame. Each one's azimuthal velocity along the radius, at the last time, is compared
with u_theta = A r + B / r. The metrics, relative to the inner wall's speed Omega R1,
are the largest errors of the two (rotating_error, inertial_error) and the largest
difference between them (frames_difference); the exit status is 1 if one is beyond
its tolerance in validate.toml (`mallard validate taylor_couette_rotating` runs the
case and this script).
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from mallard import validate  # noqa: E402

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
    args = ap.parse_args()
    metrics, profiles = {}, []
    for key, name, path, w in (("rotating", "frame of the inner cylinder", args.rotating, OMEGA),
                               ("inertial", "laboratory frame", args.inertial, 0.0)):
        t, e = errors(path, w)
        metrics[f"{key}_error"] = max(abs(d) for _, d in e) / (OMEGA * R1)
        profiles.append(sorted(e))
        print(f"{name}: t = {t:g}, largest error of u_theta {metrics[key + '_error']:.2e} of Omega R1 over "
              f"{len(e)} points")
    if len(profiles[0]) != len(profiles[1]) or any(abs(a - b) > 1e-9 for (a, _), (b, _) in zip(*profiles)):
        sys.exit("the two probes sample different points")
    metrics["frames_difference"] = max(abs(a - b) for (_, a), (_, b) in zip(*profiles)) / (OMEGA * R1)
    print(f"largest difference between the frames {metrics['frames_difference']:.2e} of Omega R1")
    sys.exit(validate.verdict(os.path.dirname(os.path.abspath(__file__)), metrics))

if __name__ == "__main__":
    main()
