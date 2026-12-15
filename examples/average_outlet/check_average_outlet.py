#!/usr/bin/env python3
"""The area-averaged outlet example (examples/average_outlet): the outlet's
area-averaged pressure against the 0.9 bar target, with and without average.

    check_average_outlet.py AVERAGE_PREFIX [LOCAL_PREFIX]   (e.g. solut/outlet solut/local)

Prints, for each snapshot from t = 2.5 ms on, the area average of the
pressure over the outlet's cells, its range and the outlet's Mach range. The
metrics are the average outlet's largest departure of the mean from the target
(average_departure) and the local outlet's departure at the end (local_end);
exits 1 if one is beyond its tolerance in validate.toml (`mallard validate
average_outlet` runs the case and this script).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../tools"))
from mallard import validate, vtu  # noqa: E402

TARGET, T_START, GAMMA, R = 0.9e5, 2.5e-3, 1.4, 287.0


def outlet(path):
    pts, conn, offs, _, a = vtu.read_vtu_cells(path)
    starts = np.concatenate([[0], offs[:-1]])
    quads = np.array([conn[s:e] for s, e in zip(starts, offs)])
    x, y = pts[quads][..., 0], pts[quads][..., 1]
    area = 0.5 * (x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y).sum(axis=1)
    last = x.mean(axis=1) > x.max() - 0.6 * (x.max(axis=1) - x.min(axis=1)).max()
    height = (y.max(axis=1) - y.min(axis=1))[last]   # face length of each outlet cell
    p, mach = a["P"][last], a["U_X"][last] / np.sqrt(GAMMA * R * a["T"][last])
    return a["TIME"], np.sum(p * height) / np.sum(height), p, mach


def report(prefix):
    files = vtu.series(os.path.dirname(prefix) or ".", os.path.basename(prefix) + "_[0-9]*")
    worst, last = 0.0, 0.0
    for f in files:
        t, mean, p, mach = outlet(f)
        if t < T_START:
            continue
        last = mean / TARGET - 1.0
        worst = max(worst, abs(last))
        print(f"{prefix} t = {1e3 * t:.2f} ms: mean p {mean:.1f} Pa ({100 * (mean / TARGET - 1):+.3f}%), "
              f"p {p.min():.0f}-{p.max():.0f} Pa, Mach {mach.min():.2f}-{mach.max():.2f}")
    return worst, last


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("average")
    ap.add_argument("local", nargs="?")
    args = ap.parse_args()
    worst, _ = report(args.average)
    print(f"average: largest departure of the mean from the target {100 * worst:.3f}%")
    metrics = {"average_departure": worst}
    if args.local:
        local_worst, metrics["local_end"] = report(args.local)
        print(f"local: largest departure {100 * local_worst:.3f}%, at the end {100 * metrics['local_end']:+.3f}%")
    sys.exit(validate.verdict(os.path.dirname(os.path.abspath(__file__)), metrics))


if __name__ == "__main__":
    main()
