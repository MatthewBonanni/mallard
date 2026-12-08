"""Rigid-motion invariance of the MUSCL limiters (docs/theory/finite_volume.md#muscl),
drawn from limiter_frames.json.

    python tools/docs/limiter_frames.py
    python tools/docs/limiter_frames.py --measure frames --mallard build/src/mallard

The case is that of InvarianceTest/RigidMotionTest (test/invariance_test.cpp): a jittered 12 x 10
quadrilateral mesh of a 1 x 0.8 box, a blast with gravity, an inflow, an outflow, a wall and a
symmetry plane, six SSPRK3 steps at cfl 0.3, run as is and rotated about the origin by
[mesh.transform] with its initial state, boundary vectors and gravity. Each point is the largest
difference of density, momentum and pressure, relative to their largest values, between the
rotated run and the rotated first run (cells matched by centroid). --measure runs a 2D build for
one curve of the JSON: "frames" and "none" (limiter = "none") with this version, "axes" with a
build of Mallard 0.11.0, which limited the velocity components along the axes.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import figstyle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DATA = Path(__file__).resolve().parent / "limiter_frames.json"
OUT = figstyle.OUT.parent / "theory"
ANGLES = [0, 5, 10, 15, 20, 30, 40, 45, 50, 60, 70, 80, 90]
LABELS = {"axes": "along the axes (0.11.0)", "frames": "in the cells' frames", "none": "unlimited"}


def mesh_file(path, nx=12, ny=10, lx=1.0, ly=0.8, jitter=0.15, seed=2026):
    """A Gmsh 2.2 mesh of quadrilaterals with interior nodes moved at random by up to jitter cells."""
    rng = np.random.default_rng(seed)
    hx, hy = lx / nx, ly / ny
    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            x, y = i * hx, j * hy
            if 0 < i < nx and 0 < j < ny:
                x += jitter * hx * rng.uniform(-1, 1)
                y += jitter * hy * rng.uniform(-1, 1)
            nodes.append((x, y))
    n = lambda i, j: j * (nx + 1) + i + 1  # noqa: E731
    lines = []
    for i in range(nx):
        lines += [(1, n(i, 0), n(i + 1, 0)), (3, n(i + 1, ny), n(i, ny))]
    for j in range(ny):
        lines += [(2, n(nx, j), n(nx, j + 1)), (4, n(0, j + 1), n(0, j))]
    quads = [(n(i, j), n(i + 1, j), n(i + 1, j + 1), n(i, j + 1)) for j in range(ny) for i in range(nx)]
    with open(path, "w") as f:
        f.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n5\n")
        f.write('1 1 "bottom"\n1 2 "right"\n1 3 "top"\n1 4 "left"\n2 5 "fluid"\n$EndPhysicalNames\n')
        f.write(f"$Nodes\n{len(nodes)}\n")
        for k, (x, y) in enumerate(nodes):
            f.write(f"{k + 1} {x!r} {y!r} 0\n")
        f.write(f"$EndNodes\n$Elements\n{len(lines) + len(quads)}\n")
        k = 1
        for tag, a, b in lines:
            f.write(f"{k} 1 2 {tag} {tag} {a} {b}\n")
            k += 1
        for q in quads:
            f.write(f"{k} 3 2 5 5 {' '.join(map(str, q))}\n")
            k += 1
        f.write("$EndElements\n")


def run_input(mesh, angle, limiter):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    Q = [[c, -s], [s, c]]
    X = [f"({Q[0][i]!r} * x + {Q[1][i]!r} * y)" for i in range(2)]
    blob = f"exp(-20 * (({X[0]} - 0.4)^2 + ({X[1]} - 0.45)^2))"
    u0 = [f"0.3 + 0.2 * {blob}", f"-0.1 + 0.1 * {X[0]}"]
    u = [" + ".join(f"{Q[i][j]!r} * ({u0[j]})" for j in range(2)) for i in range(2)]
    moved = lambda v: f"[{Q[0][0] * v[0] + Q[0][1] * v[1]!r}, {Q[1][0] * v[0] + Q[1][1] * v[1]!r}]"  # noqa: E731
    limit = "" if limiter is None else f'limiter = "{limiter}"\n'
    return f'''[run]
n_steps = 6
cfl = 0.3
[mesh]
type = "file"
filename = "{mesh}"
[mesh.transform]
rotate = {float(angle)!r}
[initialize]
type = "analytical"
rho = "1.0 + 0.5 * {blob}"
p = "1.0 + {blob}"
u = ["{u[0]}", "{u[1]}"]
[[boundaries]]
name = "left"
type = "inlet_state"
u = {moved((0.3, 0.0))}
p = 1.0
T = 1.0
[[boundaries]]
name = "right"
type = "outlet_pressure"
p = 1.0
[[boundaries]]
name = "bottom"
type = "wall_adiabatic"
[[boundaries]]
name = "top"
type = "symmetry"
[source]
gravity = {moved((0.0, -0.5))}
[numerics]
riemann_solver = "HLLC"
time_integrator = "SSPRK3"
[numerics.face_reconstruction]
type = "MUSCL"
{limit}[physics]
type = "euler"
gamma = 1.4
p_ref = 1.0
T_ref = 1.0
rho_ref = 1.0
[output]
check_interval = 1000000
[[write_data]]
prefix = "out/sol"
format = "vtu"
fields = ["RHO", "U_X", "U_Y", "P"]
time_interval = 100.0
'''


def solution(mallard, directory, mesh, angle, limiter):
    from mallard.vtu import read_vtu_cells
    run = Path(directory) / f"a{angle}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "input.toml").write_text(run_input(mesh, angle, limiter))
    subprocess.run([mallard, "-i", "input.toml", "--kokkos-num-threads=2"], cwd=run, check=True,
                   stdout=subprocess.DEVNULL)
    pts, conn, offs, _, a = read_vtu_cells(str(sorted(run.glob("out/sol_*.vtu"))[-1]))
    start = np.concatenate([[0], offs[:-1]])
    centers = np.array([pts[conn[s:e], :2].mean(axis=0) for s, e in zip(start, offs)])
    momentum = a["RHO"][:, None] * a["U"][:, :2]
    return centers, a["RHO"], momentum, a["P"]


def measure(curve, mallard):
    limiter = {"frames": None, "axes": None, "none": "none"}[curve]
    with tempfile.TemporaryDirectory() as tmp:
        mesh = os.path.join(tmp, "box.msh")
        mesh_file(mesh)
        x0, rho0, m0, p0 = solution(mallard, tmp, mesh, 0, limiter)
        out = []
        for angle in ANGLES[1:]:
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            Q = np.array([[c, -s], [s, c]])
            x, rho, m, p = solution(mallard, tmp, mesh, angle, limiter)
            k = [int(np.argmin(np.sum((x - Q @ y) ** 2, axis=1))) for y in x0]
            d = max(np.abs(rho[k] - rho0).max() / np.abs(rho0).max(),
                    np.linalg.norm(m[k] - m0 @ Q.T, axis=1).max() / np.linalg.norm(m0, axis=1).max(),
                    np.abs(p[k] - p0).max() / np.abs(p0).max())
            out.append(float(d))
    data = json.loads(DATA.read_text()) if DATA.exists() else {"angles": ANGLES[1:]}
    data[curve] = out
    DATA.write_text(json.dumps(data, indent=1) + "\n")


def draw_figure(data):
    def draw(P):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        style = {"axes": (P["flame"], "o", "-"), "frames": (P["teal"], "s", "-"), "none": (P["muted"], "^", "--")}
        for curve in ("axes", "frames", "none"):
            color, marker, ls = style[curve]
            ax.semilogy(data["angles"], np.maximum(data[curve], 1e-16), color=color, marker=marker, ms=5, ls=ls,
                        label=LABELS[curve])
        ax.set_xlabel("rotation (degrees)")
        ax.set_ylabel("largest relative difference")
        ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
        ax.set_ylim(1e-16, 1e-2)
        ax.legend(loc="center right", title="velocity limited", title_fontsize=12)
        fig.tight_layout()
        return fig
    return draw


def figures():
    figstyle.save("limiter-frames", draw_figure(json.loads(DATA.read_text())), out=OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", choices=["frames", "axes", "none"])
    ap.add_argument("--mallard", default="build/src/mallard")
    args = ap.parse_args()
    if args.measure:
        measure(args.measure, os.path.abspath(args.mallard))
    figures()
