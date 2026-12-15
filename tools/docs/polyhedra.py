"""Polyhedral cells (docs/theory/finite_volume.md#polyhedral-cells): the
decomposition that defines a polyhedron's volume and centroid, and the
convergence of first order and MUSCL on polyhedra, hexahedra and tetrahedra.

    python tools/docs/polyhedra.py

The cell is a whole block of the checkerboard mesh of test/polyhedral_fixtures.h:
a cube whose sides its refined neighbors split in four (26 nodes, 24 faces),
its nodes moved as the mesh's warp moves them. The errors, in polyhedra.json,
are the max density error of the periodic advection study of
test/periodic3d_test.cpp (PeriodicAdvection3D, RK4 to t = 1/4) at n blocks or
cells per side; a polyhedral mesh of n blocks has 4.5 n^3 cells, a
hexahedral one n^3 and a tetrahedral one 6 n^3.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

OUT = figstyle.OUT.parent / "theory"
DATA = Path(__file__).with_suffix(".json")
WARP = 0.07


def block():
    """Nodes (3 x 3 x 3 lattice but the center) and the 24 outward faces of the split cube."""
    index = {}
    nodes = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if (i, j, k) == (1, 1, 1):
                    continue
                index[i, j, k] = len(nodes)
                x = np.array([i, j, k], dtype=float) / 2
                # Side centers and edge midpoints move, as the mesh's warp moves them, and warp the faces
                corner = 1 not in (i, j, k)
                d = WARP * np.array([np.sin(5 * x[1] + 1), np.sin(4 * x[2] + 2), np.sin(3 * x[0] + 3)])
                nodes.append(x if corner else x + d)
    faces = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for s, outward in ((0, -1), (2, 1)):
            for u in range(2):
                for v in range(2):
                    quad = []
                    for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        x = [0, 0, 0]
                        x[a], x[b], x[c] = s, u + du, v + dv
                        quad.append(index[tuple(x)])
                    faces.append(quad if outward > 0 else quad[::-1])
    return np.array(nodes), faces


def project(x):
    """An oblique view: x to the right and down, y to the right and up, z up."""
    x = np.atleast_2d(x)
    return np.stack([0.95 * x[:, 0] - 0.55 * x[:, 1], -0.35 * x[:, 0] - 0.3 * x[:, 1] + 0.95 * x[:, 2]], axis=1)


def view_direction():
    # The direction the projection collapses, pointing toward the viewer
    m = np.array([[0.95, -0.55, 0.0], [-0.35, -0.3, 0.95]])
    d = -np.cross(m[0], m[1])
    return d / np.linalg.norm(d)


def decomposition(ax, P):
    nodes, faces = block()
    o = nodes.mean(axis=0)
    toward = view_direction()
    visible = []
    for f in faces:
        p = nodes[f]
        n = np.cross(p[1] - p[0], p[3] - p[0]) + np.cross(p[3] - p[2], p[1] - p[2])
        visible.append(np.dot(n, toward) > 0)
    for f, vis in zip(faces, visible):
        q = project(nodes[f])
        if vis:
            ax.fill(q[:, 0], q[:, 1], color=P["panel"], ec=P["mesh"], lw=0.9, zorder=1)
    for f, vis in zip(faces, visible):
        if not vis:
            q = project(nodes[f + [f[0]]])
            ax.plot(q[:, 0], q[:, 1], color=P["mesh"], lw=0.6, ls=(0, (2, 2)), zorder=0)
    # One face fanned around its vertex average, and one tetrahedron of the fan joined to the cell's vertex average
    k = next(i for i, (f, vis) in enumerate(zip(faces, visible)) if vis and nodes[f][:, 2].min() > 0.9)
    f = faces[k]
    c = nodes[f].mean(axis=0)
    for i in range(4):
        q = project(np.array([c, nodes[f[i]]]))
        ax.plot(q[:, 0], q[:, 1], color=P["teal"], lw=1.2, zorder=3)
    tet = np.array([o, c, nodes[f[0]], nodes[f[1]]])
    q = project(tet[[1, 2, 3]])
    ax.fill(q[:, 0], q[:, 1], color=P["teal"], alpha=0.35, lw=0, zorder=2)
    for a, b in ((0, 1), (0, 2), (0, 3)):
        q = project(tet[[a, b]])
        ax.plot(q[:, 0], q[:, 1], color=P["flame"], lw=1.4, zorder=4)
    for x, name, dx, dy in ((o, r"$\mathbf{o}$", 0.03, -0.07), (c, r"$\mathbf{c}_f$", 0.03, 0.03)):
        q = project(x)[0]
        ax.plot(*q, "o", color=P["fg"], ms=4.5, zorder=5)
        figstyle.label(ax, q[0] + dx, q[1] + dy, name, P, size=13)
    q = project(nodes[f[0]])[0]
    figstyle.label(ax, q[0] - 0.02, q[1] + 0.04, r"$\mathbf{x}_k$", P, size=12, ha="right")
    q = project(nodes[f[1]])[0]
    figstyle.label(ax, q[0] + 0.03, q[1] + 0.03, r"$\mathbf{x}_{k+1}$", P, size=12)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("A polyhedron of 26 nodes and 24 faces", fontsize=13)
    figstyle.label(ax, 0.5, -0.04, "face fan (teal) and one tetrahedron (orange)", P, size=11, ha="center",
                   transform=ax.transAxes, color=P["muted"])


STYLE = {"polyhedra": ("teal", "o", "polyhedra"),
         "hexahedra": ("blue", "s", "hexahedra"),
         "tetrahedra": ("flame", "^", "tetrahedra")}


def convergence(ax, P):
    data = json.loads(DATA.read_text())
    for cells, (color, marker, label) in STYLE.items():
        for scheme, ls in (("MUSCL", "-"), ("FO", (0, (3, 2)))):
            n = np.array(data[cells]["n"], dtype=float)
            e = np.array(data[cells][scheme])
            ax.loglog(n, e, color=P[color], marker=marker, ls=ls, ms=5, label=f"{label}, {scheme}")
    n = np.array([8.0, 32.0])
    ax.loglog(n, 0.9 * (8 / n) ** 2 * data["polyhedra"]["MUSCL"][1], color=P["muted"], lw=0.9)
    figstyle.label(ax, 22, 0.006, "2", P, color=P["muted"], size=11)
    ax.loglog(n, 1.6 * (8 / n) * data["polyhedra"]["FO"][1], color=P["muted"], lw=0.9)
    figstyle.label(ax, 20, 0.09, "1", P, color=P["muted"], size=11)
    ax.set_xlabel("blocks or cells per side, $n$")
    ax.set_ylabel("max density error")
    ax.set_title("Periodic advection, RK4", fontsize=13)
    ax.set_xticks([4, 8, 16, 32])
    ax.set_xticklabels(["4", "8", "16", "32"])
    ax.minorticks_off()
    ax.legend(fontsize=9.5, ncol=2, loc="lower left")


def polyhedra(P):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.6), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.25})
    decomposition(a, P)
    convergence(b, P)
    return fig


def figures():
    figstyle.save("polyhedra", polyhedra, OUT)


if __name__ == "__main__":
    figures()
