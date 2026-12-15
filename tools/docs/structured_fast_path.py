"""Figure of the structured fast path (docs/guide/performance.md#structured-fast-path): the
fields STRUCTURED_BLOCK, BLOCK_PATH and TENO_TABLE_GROUP of `mallard check --mesh-fields` on a 2D
mesh of quadrilateral blocks and triangles, with fifth-order TENO.

    python tools/docs/structured_fast_path.py --mallard build/src/mallard

The panels are drawn from the fields alone; the blocks' count and share of the cells, and the share
on the block path, must match the totals of the same check's log. Needs h5py in HDF5 builds.
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import matplotlib.pyplot as plt

import figstyle
from figstyle import bare

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from mallard.vtu import read_vtu_cells, snapshot  # noqa: E402

NX, NY = 32, 14
QUADS = [(0, 10, 0, 14), (20, 32, 0, 7), (20, 32, 9, 12)]  # columns [i0, i1) x rows [j0, j1) of quadrilaterals


def mesh():
    """Nodes and cells (counterclockwise) of the 32 x 14 strip: three patches of quadrilaterals, the last
    only three rows tall, and triangles elsewhere, in an order that is not the blocks'."""
    nid = lambda i, j: j * (NX + 1) + i  # noqa: E731
    X, Y = np.meshgrid(np.arange(NX + 1, dtype=float), np.arange(NY + 1, dtype=float))
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    cells = []
    for j in range(NY):
        for i in range(NX):
            q = [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
            if any(i0 <= i < i1 and j0 <= j < j1 for i0, i1, j0, j1 in QUADS):
                cells.append(q)
            elif (i + j) % 2:
                cells += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
            else:
                cells += [[q[0], q[1], q[3]], [q[1], q[2], q[3]]]
    return nodes, cells


def write_gmsh(path, nodes, cells):
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", str(len(nodes))]
    lines += [f"{i + 1} {x:.17g} {y:.17g} 0" for i, (x, y) in enumerate(nodes)]
    lines += ["$EndNodes", "$Elements", str(len(cells))]
    lines += [f"{e + 1} {2 if len(c) == 3 else 3} 2 0 1 " + " ".join(str(v + 1) for v in c) for e, c in enumerate(cells)]
    path.write_text("\n".join(lines + ["$EndElements"]) + "\n")


def run(mallard):
    """The check's fields (cells in mesh order) and its log."""
    nodes, cells = mesh()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_gmsh(work / "mesh.msh", nodes, cells)
        (work / "input.toml").write_text("""[run]
n_steps = 1
cfl = 0.5
[mesh]
type = "file"
filename = "mesh.msh"
[initialize]
type = "constant"
u = [0.0, 0.0]
p = 1.0
T = 1.0
[[boundaries]]
name = "unassigned"
type = "symmetry"
[numerics.face_reconstruction]
type = "TENO"
order = 5
[physics]
type = "euler"
gamma = 1.4
p_ref = 1.0
T_ref = 1.0
rho_ref = 1.0
""")
        log = subprocess.run([str(mallard), "check", "input.toml", "--mesh-fields", "mesh", "--kokkos-num-threads=2"],
                             cwd=work, capture_output=True, text=True, check=True).stdout
        _, _, _, _, arrays = read_vtu_cells(snapshot(str(work / "mesh_000000")))
    fields = {k: np.rint(arrays[k]).astype(np.int64) for k in ("STRUCTURED_BLOCK", "BLOCK_PATH", "TENO_TABLE_GROUP")}
    return nodes, cells, fields, log


def totals(log):
    """The log's blocks, their share of the cells, the share on the block path and the TENO shared tables."""
    blocks = re.search(r"structured blocks first \((\d+)\s+blocks?,\s+([\d.]+)%\s+of\s+the\s+cells\)", log)
    path = re.search(r"([\d.]+)% of the cells on the block path, (\d+) block shapes?", log)
    tables = re.search(r"TENO shared tables\s+([\d.]+)", log)
    if not (blocks and path and tables):
        raise RuntimeError("no structured fast path in Mallard's log:\n" + log)
    return dict(blocks=int(blocks.group(1)), in_blocks=float(blocks.group(2)), on_path=float(path.group(1)),
                block_shapes=int(path.group(2)), tables=float(tables.group(1)))


def agree(fields, log):
    """The fields' totals, which must be the log's."""
    t = totals(log)
    block, path = fields["STRUCTURED_BLOCK"], fields["BLOCK_PATH"]
    ours = dict(blocks=len(np.unique(block[block >= 0])), in_blocks=100.0 * np.mean(block >= 0),
                on_path=100.0 * np.mean(path == 1))
    for k, v in ours.items():
        if abs(v - t[k]) > (0 if k == "blocks" else 0.05):
            raise RuntimeError(f"{k}: the fields give {v}, the log {t[k]}")
    t["n_tables"] = len(np.unique(fields["TENO_TABLE_GROUP"]))
    return t


def draw(P, data):
    nodes, cells, fields, t = data
    polys = [nodes[c] for c in cells]
    centers = np.array([p.mean(axis=0) for p in polys])
    block, path, group = fields["STRUCTURED_BLOCK"], fields["BLOCK_PATH"], fields["TENO_TABLE_GROUP"]
    n = len(cells)
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 9.4), layout="constrained")

    ax = axes[0]
    ids = sorted(set(block[block >= 0]))
    colors = dict(zip(ids, [P["teal"], P["flame"], P["plum"], P["blue"]]))
    face = [colors[b] if b >= 0 else P["faint"] for b in block]
    ax.add_collection(PolyCollection(polys, facecolors=face, edgecolors=P["bg"], linewidths=0.8))
    off = [p for p, b, k in zip(polys, block, path) if b >= 0 and k == 0]
    lattice = [p for p, b, k in zip(polys, block, path) if b < 0 and k == 1]
    ax.add_collection(PolyCollection(off, facecolors=P["bg"], alpha=0.55, edgecolors="none"))
    ax.add_collection(PolyCollection(off, facecolors="none", edgecolors=P["line"], hatch="////", linewidths=0))
    ax.add_collection(PolyCollection(lattice, facecolors="none", edgecolors=P["line"], hatch="..", linewidths=0))
    handles = [Patch(facecolor=colors[b], edgecolor="none",
                     label=f"STRUCTURED_BLOCK = {b}: {np.sum(block == b)} cells") for b in ids]
    if off:
        handles.append(Patch(facecolor=P["bg"], edgecolor=P["line"], hatch="////", label="BLOCK_PATH = 0 in a block"))
    if lattice:
        handles.append(Patch(facecolor=P["faint"], edgecolor=P["line"], hatch="..", label="BLOCK_PATH = 1 outside the blocks"))
    handles.append(Patch(facecolor=P["faint"], edgecolor="none", label="STRUCTURED_BLOCK = -1"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=11,
              handlelength=1.4, columnspacing=1.2)
    ax.set_title(f"STRUCTURED_BLOCK and BLOCK_PATH: {t['blocks']} blocks, {t['in_blocks']:.1f}% of the cells; "
                 f"{t['on_path']:.1f}% of the cells on the block path", fontsize=13)
    ax.set_xlim(-0.2, NX + 0.2)
    ax.set_ylim(-0.2, NY + 0.2)
    bare(ax)

    ax = axes[1]
    owners, counts = np.unique(group, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    palette = [P["teal"], P["flame"], P["plum"], P["blue"], P["green"], P["gold"], P["red"]]
    shown = {int(owners[k]): palette[r] for r, k in enumerate(order[:len(palette)])}
    shared = {int(o) for o, k in zip(owners, counts) if k > 1}
    face = [shown.get(int(g), P["mesh"] if int(g) in shared else P["faint"]) for g in group]
    ax.add_collection(PolyCollection(polys, facecolors=face, edgecolors=P["bg"], linewidths=0.8))
    for o in sorted(shared):
        ax.plot(*centers[o], "o", ms=5.5 if o in shown else 3.2, color=P["bg"], mec=P["fg"], mew=1.0, zorder=5)
    n_single = int(np.sum(counts == 1))
    handles = [Patch(facecolor=shown[o], edgecolor="none", label=f"{np.sum(group == o)} cells read one table") for o in shown]
    handles += [Patch(facecolor=P["mesh"], edgecolor="none", label=f"{len(shared) - len(shown)} smaller shared tables"),
                Patch(facecolor=P["faint"], edgecolor="none", label=f"{n_single} cells with a table of their own"),
                plt.Line2D([], [], ls="none", marker="o", ms=6, color=P["bg"], mec=P["fg"],
                           label="the cell whose table they read")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=11,
              handlelength=1.4, columnspacing=1.2)
    ax.set_title(f"TENO_TABLE_GROUP: {t['n_tables']} central tables for {n} cells; "
                 f"TENO shared tables {t['tables']:.1f}%", fontsize=13)
    ax.set_xlim(-0.2, NX + 0.2)
    ax.set_ylim(-0.2, NY + 0.2)
    bare(ax)
    return fig


def figures(mallard):
    nodes, cells, fields, log = run(Path(mallard).resolve())
    t = agree(fields, log)
    print(f"structured_fast_path: {t['blocks']} blocks, {t['in_blocks']:.1f}% of the cells, {t['on_path']:.1f}% on the "
          f"block path, {t['block_shapes']} block shapes, {t['n_tables']} central tables for {len(cells)} cells, "
          f"TENO shared tables {t['tables']:.1f}%")
    figstyle.save("structured_fast_path", lambda P: draw(P, (nodes, cells, fields, t)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", required=True, help="2D Mallard executable")
    figures(ap.parse_args().mallard)


if __name__ == "__main__":
    main()
