#!/usr/bin/env python3
"""Render a cell (or Lagrange node) field from a Mallard snapshot (VTKHDF, VTU, HDF5 or a series: its last snapshot) to PNG.
    plot_vtu.py SNAPSHOT OUTPUT.png [--var RHO] [--contours N] [--line]
        [--slice z] [--at VALUE]
2D meshes are drawn cell by cell; --line plots the field against x instead
(1D cases on a strip, averaging the cells at equal x). 3D meshes are drawn on
the plane through the cells nearest the middle of the --slice axis (or --at).
Vector fields (U) are drawn as their magnitude.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mallard  # noqa: E402

AXES = {"x": 0, "y": 1, "z": 2}


def scalar(values):
    return np.linalg.norm(values, axis=1) if values.ndim == 2 else values


VOLUME_TYPES = [10, 12, 13, 14]


def plot_line(ax, centers, vals, var):
    x = np.round(centers[:, 0], 12)
    xs, inverse = np.unique(x, return_inverse=True)
    mean = np.bincount(inverse, weights=vals) / np.bincount(inverse)
    ax.plot(xs, mean, ".-", ms=3, lw=1)
    ax.set_xlabel("x")
    ax.set_ylabel(var)
    ax.grid(alpha=0.3)


def plot_slice(ax, centers, vals, var, axis, at):
    k = AXES[axis]
    coord = centers[:, k]
    target = 0.5 * (coord.min() + coord.max()) if at is None else at
    nearest = coord[np.argmin(np.abs(coord - target))]
    extent = np.ptp(centers, axis=0).max()
    h = extent / max(len(vals), 1) ** (1 / 3)
    sel = np.abs(coord - nearest) <= 0.5 * h
    i, j = [a for a in range(3) if a != k]
    tpc = ax.tripcolor(centers[sel, i], centers[sel, j], vals[sel], shading="gouraud", cmap="viridis")
    ax.set_xlabel("xyz"[i])
    ax.set_ylabel("xyz"[j])
    ax.set_aspect("equal")
    return tpc, f"{axis} = {nearest:.4g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vtu")
    ap.add_argument("out")
    ap.add_argument("--var", default="RHO")
    ap.add_argument("--contours", type=int, default=0)
    ap.add_argument("--line", action="store_true", help="plot against x (1D cases)")
    ap.add_argument("--slice", choices=list(AXES), default="z", help="3D: axis normal to the plotted plane")
    ap.add_argument("--at", type=float, help="3D: position of the plane (default: the middle)")
    args = ap.parse_args()

    snapshot = mallard.open(args.vtu)
    g = snapshot.geometry()
    vals = scalar(snapshot.read(args.var))
    on_points = vals.shape[0] != g.n_cells  # high-order surfaces hold the field at their Lagrange nodes
    centers = g.points if on_points else g.vertex_averages()
    is_3d = np.isin(g.types, VOLUME_TYPES).any()
    title = f"t = {snapshot.snapshots[-1].t:.4g}   {args.var}  min={vals.min():.4g} max={vals.max():.4g}"
    if args.line:
        fig, ax = plt.subplots(figsize=(7, 4))
        plot_line(ax, centers, vals, args.var)
    elif is_3d:
        fig, ax = plt.subplots(figsize=(7, 6))
        tpc, where = plot_slice(ax, centers, vals, args.var, args.slice, args.at)
        fig.colorbar(tpc, ax=ax, label=args.var)
        title += f"   ({where})"
    else:
        tris, tri_cell = g.triangles()
        fig, ax = plt.subplots(figsize=(7, 6))
        if on_points:
            tpc = ax.tripcolor(g.points[:, 0], g.points[:, 1], tris, vals, shading="gouraud", cmap="viridis")
        else:
            tpc = ax.tripcolor(g.points[:, 0], g.points[:, 1], tris, facecolors=vals[tri_cell], cmap="viridis")
        if args.contours:
            ax.tricontour(centers[:, 0], centers[:, 1], vals, args.contours, colors="k", linewidths=0.4)
        fig.colorbar(tpc, ax=ax, label=args.var)
        ax.set_aspect("equal")
    ax.set_title(title)
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
