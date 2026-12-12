#!/usr/bin/env python3
"""Writes this example's surfaces, drawn in millimeters: nozzle.stl and baffle.stl.

    python surfaces.py

nozzle.stl: a thick-walled converging-diverging nozzle along x about the axis
y = 500 mm, z = 0, a closed surface in a binary STL file whose header states
UNITS=mm. baffle.stl: an open curved sheet across the channel downstream of it,
in an ASCII STL file, which states no units.
"""
import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent


def nozzle(n_x=12, n_theta=20):
    """Triangles of the nozzle's closed surface, counterclockwise seen from outside."""
    xs = [100.0 + 800.0 * i / (n_x - 1) for i in range(n_x)]
    s = [math.sin(math.pi * (x - 100.0) / 800.0) ** 2 for x in xs]
    r_in = [200.0 - 110.0 * v for v in s]
    r_out = [290.0 - 50.0 * v for v in s]

    def ring(x, r):
        return [(x, 500.0 + r * math.cos(2 * math.pi * j / n_theta), r * math.sin(2 * math.pi * j / n_theta))
                for j in range(n_theta)]

    outer = [ring(x, r) for x, r in zip(xs, r_out)]
    inner = [ring(x, r) for x, r in zip(xs, r_in)]
    tris = []
    for j in range(n_theta):
        k = (j + 1) % n_theta
        for i in range(n_x - 1):
            a, b = outer[i], outer[i + 1]
            tris += [(a[j], b[j], b[k]), (a[j], b[k], a[k])]
            a, b = inner[i], inner[i + 1]
            tris += [(a[j], a[k], b[k]), (a[j], b[k], b[j])]
        for end, first in ((0, True), (n_x - 1, False)):
            o, n = outer[end], inner[end]
            quad = (o[j], o[k], n[k], n[j]) if first else (o[j], n[j], n[k], o[k])
            tris += [(quad[0], quad[1], quad[2]), (quad[0], quad[2], quad[3])]
    return tris


def baffle(n_y=16):
    """Triangles of an open sheet: the arc x = 1200 - 150 (2 (y - 500) / 600)^2 mm, y from 200 to 800 mm, |z| <= 100 mm,
    facing +x."""
    ys = [200.0 + 600.0 * i / (n_y - 1) for i in range(n_y)]
    xs = [1200.0 - 150.0 * (2.0 * (y - 500.0) / 600.0) ** 2 for y in ys]
    tris = []
    for i in range(n_y - 1):
        a0, b0 = (xs[i], ys[i], -100.0), (xs[i + 1], ys[i + 1], -100.0)
        a1, b1 = (xs[i], ys[i], 100.0), (xs[i + 1], ys[i + 1], 100.0)
        tris += [(a0, b0, b1), (a0, b1, a1)]
    return tris


def write_binary(path, tris, header):
    with open(path, "wb") as f:
        f.write(header.encode().ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            f.write(struct.pack("<12fH", 0.0, 0.0, 0.0, *(c for p in t for c in p), 0))


def write_ascii(path, tris, name):
    lines = [f"solid {name}"]
    for t in tris:
        lines += ["  facet normal 0 0 0", "    outer loop"] + [f"      vertex {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}" for p in t]
        lines += ["    endloop", "  endfacet"]
    Path(path).write_text("\n".join(lines + [f"endsolid {name}"]) + "\n")


if __name__ == "__main__":
    write_binary(HERE / "nozzle.stl", nozzle(), "nozzle UNITS=mm")
    write_ascii(HERE / "baffle.stl", baffle(), "baffle")
