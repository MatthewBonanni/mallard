#!/usr/bin/env python3
"""The mesh of the heated_cylinder example: a fiber of diameter D (cell zone
"fiber") in helium (cell zone "helium") out to a far-field circle, as a Gmsh 2.2 file.

    python make_heated_cylinder_mesh.py [--n-theta 64] [--n-r 48] [--dr0 0.05] [--r-far 30]
        [--diameter 16e-6] [--order 2] [--out cylinder.msh]

The helium is an O-grid of quadrilaterals, n-theta around and n-r out to r-far
diameters from the axis, the radial spacing growing geometrically from dr0
diameters at the fiber. The fiber is a butterfly of quadrilaterals: a square
of (n-theta / 4)^2 cells in the middle and four blocks between it and the
circle, so its cells meet the helium's node for node. Boundary zones:
"farfield" (the outer circle) and "solid_interface", the circle between fiber
and helium. With --order 2 or 3 both circles are written as high-order lines
(line3, line4) whose extra nodes lie on the circles, so Mallard curves the
faces on either side of them.
"""
import argparse

import numpy as np
from scipy.optimize import brentq


def mesh(n_t, n_r, dr0, r_far, order):
    """(nodes, lines [(tag, node ids)], cells [(zone tag, node ids)]) of a cylinder of diameter 1 at the origin."""
    if n_t % 4:
        raise SystemExit("--n-theta must be a multiple of 4")
    R = 0.5
    q = brentq(lambda q: dr0 * (q ** n_r - 1) / (q - 1) - (r_far - R), 1.0 + 1e-9, 2.0)
    r = R + dr0 * (q ** np.arange(n_r + 1) - 1) / (q - 1)
    theta = -0.25 * np.pi + 2.0 * np.pi * np.arange(n_t) / n_t
    nodes = []

    def add(x, y):
        nodes.append((x, y))
        return len(nodes)

    ring = [[add(rj * np.cos(t), rj * np.sin(t)) for t in theta] for rj in r]
    m = n_t // 4
    a = 0.3 * R   # half width of the middle square
    n_c = max(2, round((R - a) / (np.pi / n_t)))  # layers between square and circle, about as deep as the helium's cells are wide
    side = np.linspace(-a, a, m + 1)
    # The square's boundary, counterclockwise from (a, -a), at the circle's angles
    square = []
    for k in range(4):
        for s in side[:-1]:
            p = np.array([a, s])
            c, sn = np.cos(0.5 * np.pi * k), np.sin(0.5 * np.pi * k)
            square.append((c * p[0] - sn * p[1], sn * p[0] + c * p[1]))
    square = np.array(square)
    circle = np.column_stack([R * np.cos(theta), R * np.sin(theta)])
    layers = [None] * (n_c + 1)
    layers[n_c] = ring[0]
    for l in range(n_c):
        t = l / n_c
        pts = (1 - t) * square + t * circle
        layers[l] = [add(*p) for p in pts]
    # Middle square: its boundary nodes are layer 0
    grid = [[0] * (m + 1) for _ in range(m + 1)]
    boundary = {}
    for k, idx in enumerate(layers[0]):
        boundary[tuple(np.round(square[k] / a * m / 2 + m / 2).astype(int))] = idx
    for j in range(m + 1):
        for i in range(m + 1):
            key = (i, j)
            grid[j][i] = boundary[key] if key in boundary else add(side[i], side[j])

    gas, fiber = 3, 4
    cells = []
    for j in range(n_r):
        for i in range(n_t):
            i1 = (i + 1) % n_t
            cells.append((gas, [ring[j][i], ring[j][i1], ring[j + 1][i1], ring[j + 1][i]]))
    for l in range(n_c):
        for i in range(n_t):
            i1 = (i + 1) % n_t
            cells.append((fiber, [layers[l][i], layers[l][i1], layers[l + 1][i1], layers[l + 1][i]]))
    for j in range(m):
        for i in range(m):
            cells.append((fiber, [grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]]))

    lines = []
    for tag, rj, row in ((1, r[0], ring[0]), (2, r[-1], ring[-1])):
        for i in range(n_t):
            ids = [row[i], row[(i + 1) % n_t]]
            for k in range(1, order):
                t = theta[i] + 2.0 * np.pi / n_t * k / order
                ids.append(add(rj * np.cos(t), rj * np.sin(t)))
            lines.append((tag, ids))
    return np.array(nodes), lines, cells, q


def write(path, nodes, lines, cells, scale):
    names = ['1 1 "solid_interface"', '1 2 "farfield"', '2 3 "helium"', '2 4 "fiber"']
    line_type = {2: 1, 3: 8, 4: 26}
    out = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(names)), *names,
           "$EndPhysicalNames", "$Nodes", str(len(nodes))]
    out += [f"{k + 1} {x * scale:.17g} {y * scale:.17g} 0" for k, (x, y) in enumerate(nodes)]
    out += ["$EndNodes", "$Elements", str(len(lines) + len(cells))]
    elements = [f"{line_type[len(ids)]} 2 {tag} {tag} " + " ".join(map(str, ids)) for tag, ids in lines]
    elements += [f"3 2 {tag} 1 " + " ".join(map(str, ids)) for tag, ids in cells]
    out += [f"{k + 1} {e}" for k, e in enumerate(elements)] + ["$EndElements"]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-theta", type=int, default=64)
    ap.add_argument("--n-r", type=int, default=48)
    ap.add_argument("--dr0", type=float, default=0.05, help="first radial spacing in the helium, in diameters")
    ap.add_argument("--r-far", type=float, default=30.0, help="far-field radius, in diameters")
    ap.add_argument("--diameter", type=float, default=16.0e-6, help="fiber diameter (m)")
    ap.add_argument("--order", type=int, default=2, choices=[1, 2, 3])
    ap.add_argument("--out", default="cylinder.msh")
    args = ap.parse_args()
    nodes, lines, cells, q = mesh(args.n_theta, args.n_r, args.dr0, args.r_far, args.order)
    write(args.out, nodes, lines, cells, args.diameter)
    n_fiber = sum(1 for tag, _ in cells if tag == 4)
    print(f"wrote {args.out}: {len(cells) - n_fiber} helium and {n_fiber} fiber quads, growth ratio {q:.4f}")


if __name__ == "__main__":
    main()
