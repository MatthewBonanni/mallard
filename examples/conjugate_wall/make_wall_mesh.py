#!/usr/bin/env python3
"""The mesh of the conjugate_wall example: a 1 mm gas gap (cell zone "gap",
x in [0, 1] mm) beside a 2 mm tile (cell zone "tile", x in [1, 3] mm), two
rows of square cells tall, as a Gmsh 2.2 file. Boundary zones: "hot" (x = 0),
"cooled" (x = 3 mm), "bottom" and "top" (both on the gap's and the tile's faces).

    python make_wall_mesh.py [--gap-cells 20] [--out wall.msh]
"""
import argparse

GAP, TILE = 1.0e-3, 2.0e-3


def mesh(n_gap):
    h = GAP / n_gap
    nx, ny = n_gap + round(TILE / h), 2
    node = lambda i, j: j * (nx + 1) + i + 1  # noqa: E731
    nodes = [f"{node(i, j)} {i * h!r} {j * h!r} 0" for j in range(ny + 1) for i in range(nx + 1)]
    elements = []
    for i in range(nx):
        elements.append(f"1 2 3 3 {node(i, 0)} {node(i + 1, 0)}")
        elements.append(f"1 2 4 4 {node(i + 1, ny)} {node(i, ny)}")
    for j in range(ny):
        elements.append(f"1 2 1 1 {node(0, j + 1)} {node(0, j)}")
        elements.append(f"1 2 2 2 {node(nx, j)} {node(nx, j + 1)}")
    for j in range(ny):
        for i in range(nx):
            zone = 5 if i < n_gap else 6
            elements.append(f"3 2 {zone} 1 {node(i, j)} {node(i + 1, j)} {node(i + 1, j + 1)} {node(i, j + 1)}")
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", "6",
             '1 1 "hot"', '1 2 "cooled"', '1 3 "bottom"', '1 4 "top"', '2 5 "gap"', '2 6 "tile"',
             "$EndPhysicalNames", "$Nodes", str(len(nodes)), *nodes, "$EndNodes", "$Elements", str(len(elements))]
    lines += [f"{k + 1} {e}" for k, e in enumerate(elements)] + ["$EndElements"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gap-cells", type=int, default=20)
    ap.add_argument("--out", default="wall.msh")
    args = ap.parse_args()
    with open(args.out, "w") as f:
        f.write(mesh(args.gap_cells))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
