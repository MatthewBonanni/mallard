"""The Python package's side of the read benchmark (benchmarks/README.md).

Usage: python read_mallard.py PATH TASK [--npy NPY] [--point X,Y,Z]

TASK:
- `open`: only opens PATH;
- `field`: reads RHO at the last snapshot;
- `one`: reads the geometry, RHO and U of the last snapshot;
- `series`: reads RHO at every snapshot, one at a time;
- `probe`: RHO at --point at every snapshot: the cell whose vertex average is nearest, then its value in each
  snapshot;
- `average`: the time average of RHO over the snapshots, cell by cell (their sum in time order over their count);
- `point`: prints `POINT X,Y,Z`, the vertex average of the cell nearest to the point at (0.31, 0.27, 0.16) of the
  mesh's bounds: the point the benchmark probes, a cell's center, so that both tools find the same cell.

Prints `READ <seconds from open> <checksum>` and saves the last array computed to NPY.
"""
import argparse
import time

import numpy as np

import mallard

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("task", choices=["open", "field", "one", "series", "probe", "average", "point"])
ap.add_argument("--npy")
ap.add_argument("--point")
args = ap.parse_args()


def nearest(centers, p):
    return int(np.argmin(((centers - p) ** 2).sum(axis=1)))


t0 = time.perf_counter()
f = mallard.open(args.path)
n = len(f.snapshots)
out, check = np.zeros(0), 0.0
if args.task == "field":
    out = f.read("RHO")
    check = out.sum()
elif args.task == "one":
    g = f.geometry()
    out, u = f.read("RHO"), f.read("U")
    check = out.sum() + u.sum() + g.points.sum()
elif args.task == "series":
    for k in range(n):
        out = f.read("RHO", k)
        check += out.sum()
elif args.task == "probe":
    cell = nearest(f.geometry().vertex_averages(), np.array([float(x) for x in args.point.split(",")]))
    out = np.array([f.read("RHO", k)[cell] for k in range(n)])
    check = out.sum()
elif args.task == "average":
    out = f.read("RHO", 0).copy()
    for k in range(1, n):
        out += f.read("RHO", k)
    out /= n
    check = out.sum()
elif args.task == "point":
    bounds = np.array(f.mesh["bounds"])
    centers = f.geometry().vertex_averages()
    p = centers[nearest(centers, bounds[:, 0] + np.array([0.31, 0.27, 0.16]) * (bounds[:, 1] - bounds[:, 0]))]
    print("POINT " + ",".join(repr(float(x)) for x in p))
print(f"READ {time.perf_counter() - t0:.4f} {check:.10e}")
if args.npy:
    np.save(args.npy, out)
