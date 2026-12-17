#!/usr/bin/env python3
"""The mesh of the cooled_channel example: the upper half of a plane channel
(cell zone "air", y in [0, h], triangles) and its wall (cell zone "wall",
y in [h, h + t], quadrilaterals), x in [0, L], as a Gmsh 2.2 file.

    python make_channel_mesh.py [--h 5.65e-6] [--t 11.3e-6] [--length 40] [--ny 10] [--ny-wall 6] [--out channel.msh]

The air has ny rows of cells, each quadrilateral of the grid cut into two
triangles along alternating diagonals; the wall has ny-wall rows of
quadrilaterals. The columns are twice as wide as the air's rows are tall, and
the wall's cells share the air's nodes on the interface. Boundary zones:
"inlet" and "outlet" (the air's ends), "axis" (y = 0, the channel's
mid-plane), "ends" (the wall's ends) and "cooled" (y = h + t).
"""
import argparse


def mesh(h, t, length, ny, ny_wall):
    dy = h / ny
    nx = round(length * h / (2.0 * dy))
    dx = length * h / nx
    ys = [j * dy for j in range(ny + 1)] + [h + t * j / ny_wall for j in range(1, ny_wall + 1)]
    rows = len(ys)
    node = lambda i, j: j * (nx + 1) + i + 1  # noqa: E731
    nodes = [f"{node(i, j)} {i * dx!r} {ys[j]!r} 0" for j in range(rows) for i in range(nx + 1)]
    INLET, OUTLET, AXIS, ENDS, COOLED, AIR, WALL = range(1, 8)
    elements = []
    for i in range(nx):
        elements.append(f"1 2 {AXIS} {AXIS} {node(i, 0)} {node(i + 1, 0)}")
        elements.append(f"1 2 {COOLED} {COOLED} {node(i + 1, rows - 1)} {node(i, rows - 1)}")
    for j in range(rows - 1):
        left, right = (INLET, OUTLET) if j < ny else (ENDS, ENDS)
        elements.append(f"1 2 {left} {left} {node(0, j + 1)} {node(0, j)}")
        elements.append(f"1 2 {right} {right} {node(nx, j)} {node(nx, j + 1)}")
    for j in range(rows - 1):
        for i in range(nx):
            a, b, c, d = node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1)
            if j >= ny:
                elements.append(f"3 2 {WALL} 2 {a} {b} {c} {d}")
            elif (i + j) % 2 == 0:
                elements += [f"2 2 {AIR} 1 {a} {b} {c}", f"2 2 {AIR} 1 {a} {c} {d}"]
            else:
                elements += [f"2 2 {AIR} 1 {a} {b} {d}", f"2 2 {AIR} 1 {b} {c} {d}"]
    names = [f'1 {INLET} "inlet"', f'1 {OUTLET} "outlet"', f'1 {AXIS} "axis"', f'1 {ENDS} "ends"',
             f'1 {COOLED} "cooled"', f'2 {AIR} "air"', f'2 {WALL} "wall"']
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", str(len(names)), *names,
             "$EndPhysicalNames", "$Nodes", str(len(nodes)), *nodes, "$EndNodes", "$Elements", str(len(elements))]
    lines += [f"{k + 1} {e}" for k, e in enumerate(elements)] + ["$EndElements"]
    return "\n".join(lines) + "\n", 2 * nx * ny, nx * ny_wall


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--h", type=float, default=5.65e-6, help="half height of the air gap (m)")
    ap.add_argument("--t", type=float, default=11.3e-6, help="wall thickness (m)")
    ap.add_argument("--length", type=float, default=40.0, help="channel length, in half heights")
    ap.add_argument("--ny", type=int, default=10)
    ap.add_argument("--ny-wall", type=int, default=6)
    ap.add_argument("--out", default="channel.msh")
    args = ap.parse_args()
    text, n_air, n_wall = mesh(args.h, args.t, args.length, args.ny, args.ny_wall)
    with open(args.out, "w") as f:
        f.write(text)
    print(f"wrote {args.out}: {n_air} air triangles, {n_wall} wall quadrilaterals")


if __name__ == "__main__":
    main()
