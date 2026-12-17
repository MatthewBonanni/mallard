"""Figures of conjugate heat transfer on real meshes (docs/guide/conjugate_heat_transfer.md),
from the runs of two gallery examples: the heated PMMA fiber in helium of
examples/heated_cylinder, a curved interface between quadrilaterals, and the cooled channel
of examples/cooled_channel, triangles in the air against quadrilaterals in its PDMS wall.

    python tools/docs/conjugate_walls.py --mallard build/src/mallard   # run both examples (~5 minutes)
    python tools/docs/conjugate_walls.py                               # redraw from conjugate_walls.json

conjugate-walls-mesh shows the cells of the flow and of the solid and the interface between
them, with a zoom on it; conjugate-walls-temperature the steady temperature of both, which
is continuous across the interface, the fiber's surface temperature around it, and the
channel's profile across air and wall against the exact mode of
examples/cooled_channel/check_cooled_channel.py. The solids are hatched and labeled. The cells' curved edges
come from the run's high-order view (PREFIX_high_order), whose cells carry the curved
geometry; a solid cell takes the curve of the flow's edge it shares.
"""
import argparse
import glob
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import figstyle

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "conjugate_walls.json"
D, H, T_INF = 16.0e-6, 5.65e-6, 300.0
CYLINDER_WINDOW = (-1.6, 4.4, -1.5, 1.5)   # in diameters: the temperature
CHANNEL_STATION = 20.0                     # x / h of the profile across air and wall
CHANNEL_LATER = 30.0                       # x / h of the profile subtracted from it
THREADS = 2


def channel_check():
    path = ROOT / "examples" / "cooled_channel" / "check_cooled_channel.py"
    spec = importlib.util.spec_from_file_location("check_cooled_channel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    sys.path.insert(0, str(ROOT / "tools"))
    from mallard import vtu
    pts, conn, offs, types, arrays = vtu.read_vtu_cells(str(path))
    starts = np.concatenate([[0], offs[:-1]])
    return pts[:, :2], [conn[s:e] for s, e in zip(starts, offs)], types, arrays


def key(a, b):
    return tuple(sorted((tuple(np.round(a, 6)), tuple(np.round(b, 6)))))


def curved_cells(flow_view, flow, solid, scale):
    """Cells of flow and solid as [corners, edge midpoints, T, zone (0 flow, 1 solid)], lengths divided by scale.

    The flow's high-order view (VTK Lagrange quadrilaterals or triangles, corners first, then one node per
    edge) gives the midpoints of its curved edges; a solid edge with the same corners takes that midpoint.
    """
    pv, cv, tv, _ = read(flow_view)
    pf, cf, _, af = read(flow)
    ps, cs, _, as_ = read(solid)
    pv, pf, ps = pv / scale, pf / scale, ps / scale
    middle = {}
    cells = []
    for c, t, T in zip(cv, tv, af["T"]):
        n = {70: 4, 69: 3}[int(t)]
        corners = pv[c[:n]]
        mids = pv[c[n:2 * n]]
        for k in range(n):
            middle[key(corners[k], corners[(k + 1) % n])] = mids[k]
        cells.append([corners, mids, float(T), 0])
    for c, T in zip(cs, as_["T"]):
        corners = ps[c]
        n = len(corners)
        mids = np.array([middle.get(key(corners[k], corners[(k + 1) % n]),
                                    0.5 * (corners[k] + corners[(k + 1) % n])) for k in range(n)])
        cells.append([corners, mids, float(T), 1])
    assert len(cf) == len(cv)
    return cells, middle


def interface_edges(cells):
    """The edges of the flow's cells that solid cells share: [(a, mid, b)]."""
    count = {}
    for corners, mids, _, zone in cells:
        n = len(corners)
        for k in range(n):
            e = key(corners[k], corners[(k + 1) % n])
            count.setdefault(e, [set(), (corners[k], mids[k], corners[(k + 1) % n])])[0].add(zone)
    return [edge for zones, edge in count.values() if zones == {0, 1}]


def encode(cells, keep):
    out = []
    for corners, mids, T, zone in cells:
        if keep(np.asarray(corners)):
            n = len(corners)
            # A curved edge's midpoint; None for a straight one
            m = [None if np.allclose(mids[k], 0.5 * (corners[k] + corners[(k + 1) % n]), rtol=0.0, atol=1e-9)
                 else np.round(mids[k], 5).tolist() for k in range(n)]
            out.append({"c": np.round(corners, 5).tolist(), "m": m, "T": round(T, 4), "z": zone})
    return out


def run_cylinder(mallard, work):
    example = ROOT / "examples" / "heated_cylinder"
    for name in ("flow.toml", "input.toml"):
        shutil.copy(example / name, work)
    subprocess.run([sys.executable, str(example / "make_heated_cylinder_mesh.py")], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run([mallard, "-i", "flow.toml", f"--kokkos-num-threads={THREADS}"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    restart = sorted(glob.glob(str(work / "solut" / "flow_*.restart")))[-1]
    subprocess.run([mallard, "-i", "input.toml", f"--kokkos-num-threads={THREADS}", "--restart", restart], cwd=work,
                   check=True, stdout=subprocess.DEVNULL)
    last = lambda pattern: sorted(glob.glob(str(work / "solut" / pattern)))[-1]  # noqa: E731
    cells, _ = curved_cells(last("fiber_high_order_0*.vtu"), last("fiber_0*.vtu"), last("fiber_solid_0*.vtu"), D)
    flow_solid = read(last("flow_solid_0*.vtu"))[3]["T"]
    probe = np.genfromtxt(work / "solut" / "wall.csv", delimiter=",", comments="#", names=True)
    probe = probe[probe["step"] == probe["step"].max()]
    wall = [[round(float(a), 4), round(float(T), 4)]
            for a, T in zip(np.degrees(np.arctan2(probe["y"], -probe["x"])), probe["T"])]
    x0, x1, y0, y1 = CYLINDER_WINDOW
    inside = lambda c: ((c[:, 0] > x0 - 0.2) & (c[:, 0] < x1 + 0.2) & (c[:, 1] > y0 - 0.2) & (c[:, 1] < y1 + 0.2)).any()  # noqa: E731
    return {"cells": encode(cells, inside), "T_aw": float(np.mean(flow_solid)), "wall": wall}


def run_channel(mallard, work):
    example = ROOT / "examples" / "cooled_channel"
    shutil.copy(example / "input.toml", work)
    subprocess.run([sys.executable, str(example / "make_channel_mesh.py")], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run([mallard, "-i", "input.toml", f"--kokkos-num-threads={THREADS}"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)
    last = lambda pattern: sorted(glob.glob(str(work / "solut" / pattern)))[-1]  # noqa: E731
    cells, _ = curved_cells(last("channel_high_order_0*.vtu"), last("channel_0*.vtu"), last("channel_solid_0*.vtu"), H)
    return {"cells": encode(cells, lambda c: True)}


def run(mallard):
    mallard = str(Path(mallard).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "cylinder").mkdir()
        (Path(tmp) / "channel").mkdir()
        data = {"cylinder": run_cylinder(mallard, Path(tmp) / "cylinder"),
                "channel": run_channel(mallard, Path(tmp) / "channel")}
    DATA.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def edge_points(a, m, b, n=10):
    s = np.linspace(0.0, 1.0, n + 1)[:, None]
    return (1 - s) * (1 - 2 * s) * a + 4 * s * (1 - s) * m + s * (2 * s - 1) * b


def midpoints(cell):
    corners = np.asarray(cell["c"])
    n = len(corners)
    return np.array([0.5 * (corners[k] + corners[(k + 1) % n]) if m is None else m for k, m in enumerate(cell["m"])])


def outline(cell):
    corners, mids = np.asarray(cell["c"]), midpoints(cell)
    n = len(corners)
    pts = [edge_points(corners[k], mids[k], corners[(k + 1) % n], 1 if cell["m"][k] is None else 10)[:-1]
           for k in range(n)]
    return np.vstack(pts)


def zones(P):
    return {0: P["blue"], 1: P["flame"]}


def draw_cells(ax, cells, P, lw=0.5, fill=0.22, keep=None):
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    for zone, color in zones(P).items():
        polys = [outline(c) for c in cells if c["z"] == zone and (keep is None or keep(np.asarray(c["c"])))]
        ax.add_collection(PolyCollection(polys, facecolors=to_rgba(color, fill), edgecolors=to_rgba(color, 0.9),
                                         linewidths=lw))


def draw_interface(ax, cells, P, lw=2.2, chords=False):
    edges = interface_edges([[np.asarray(c["c"]), midpoints(c), c["T"], c["z"]] for c in cells])
    for a, m, b in edges:
        p = edge_points(a, m, b, 16)
        ax.plot(p[:, 0], p[:, 1], color=P["plum"], lw=lw, solid_capstyle="butt")
        if chords:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=P["fg"], lw=1.0, ls=(0, (3, 2)))
            ax.plot([a[0], b[0]], [a[1], b[1]], "o", color=P["fg"], ms=3.5)


def zoom(ax, inset, box, P):
    x0, x1, y0, y1 = box
    inset.set_xlim(x0, x1)
    inset.set_ylim(y0, y1)
    inset.set_aspect("equal")
    inset.set_xticks([])
    inset.set_yticks([])
    for s in inset.spines.values():
        s.set_visible(True)
        s.set_color(P["muted"])
    ax.indicate_inset_zoom(inset, edgecolor=P["muted"], alpha=0.9)



def solid_outline(cells):
    """The solid's outline: the interface points in order around the fiber, or the solid cells' bounding box."""
    edges = interface_edges([[np.asarray(c["c"]), midpoints(c), c["T"], c["z"]] for c in cells])
    pts = np.vstack([edge_points(a, m, b, 8) for a, m, b in edges])
    if np.ptp(pts[:, 1]) > 0.1 * np.ptp(pts[:, 0]):
        return pts[np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))]
    corners = np.vstack([c["c"] for c in cells if c["z"] == 1])
    (x0, y0), (x1, y1) = corners.min(axis=0), corners.max(axis=0)
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def interface_line(cells):
    """The interface as one polyline: closed around a fiber, else from left to right."""
    edges = interface_edges([[np.asarray(c["c"]), midpoints(c), c["T"], c["z"]] for c in cells])
    pts = np.unique(np.round(np.vstack([edge_points(a, m, b, 8) for a, m, b in edges]), 9), axis=0)
    if np.ptp(pts[:, 1]) > 0.1 * np.ptp(pts[:, 0]):
        pts = pts[np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))]
        return np.vstack([pts, pts[:1]])
    return pts[np.argsort(pts[:, 0])]


def hatch_solid(ax, cells):
    from matplotlib.patches import Polygon
    ax.add_patch(Polygon(solid_outline(cells), closed=True, facecolor="none", edgecolor=(1.0, 1.0, 1.0, 0.45),
                         hatch="///", lw=0.0, zorder=3))


def bold_interface(ax, cells, P, lw=2.6):
    """The interface as a bold white line edged in black, legible on any color."""
    import matplotlib.patheffects as pe
    p = interface_line(cells)
    ax.plot(p[:, 0], p[:, 1], color="#ffffff", lw=lw, solid_capstyle="butt", zorder=4,
            path_effects=[pe.Stroke(linewidth=lw + 1.6, foreground="#000000"), pe.Normal()])


def tag(ax, x, y, text, P, **kw):
    """A direct label of a material, on the page background."""
    return figstyle.label(ax, x, y, text, P, size=12, box=True, zorder=6, **kw)


def mesh(P, data):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.colors import to_rgba
    cyl, ch = data["cylinder"]["cells"], data["channel"]["cells"]
    fig = plt.figure(figsize=(10.0, 8.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.0, 1.0], hspace=0.12, wspace=0.08)
    ax = figstyle.bare(fig.add_subplot(grid[0, 0]))
    near = lambda r: lambda c: (np.abs(c) < r).all(axis=1).any()  # noqa: E731
    draw_cells(ax, cyl, P, lw=0.45, keep=near(0.9))
    draw_interface(ax, cyl, P)
    ax.set_xlim(-0.85, 0.85)
    ax.set_ylim(-0.85, 0.85)
    ax.set_title("Heated fiber: quadrilaterals on both sides", fontsize=13)
    tag(ax, -0.62, 0.74, "helium", P)
    tag(ax, 0.0, 0.0, "PMMA fiber", P)
    inset = fig.add_subplot(grid[0, 1])
    draw_cells(inset, cyl, P, lw=0.8, keep=lambda c: (np.hypot(c[:, 0], c[:, 1]) < 0.7).all() and
               (np.hypot(c[:, 0], c[:, 1]) > 0.3).all() and (c[:, 0] > 0.2).all() and (c[:, 1] > 0.2).all())
    draw_interface(inset, cyl, P, lw=2.6, chords=True)
    faces = len(interface_edges([[np.asarray(c["c"]), midpoints(c), c["T"], c["z"]] for c in cyl]))
    angle = np.deg2rad(45.0 - 180.0 / faces)
    cx, cy = 0.5 * np.cos(angle), 0.5 * np.sin(angle)
    box = (cx - 0.032, cx + 0.032, cy - 0.032, cy + 0.032)
    zoom(ax, inset, box, P)
    tag(inset, box[0] + 0.012, box[2] + 0.006, "fiber", P)
    tag(inset, box[1] - 0.012, box[3] - 0.006, "helium", P)
    inset.set_title("Zoom: the faces follow the circle", fontsize=13)
    sagitta = 0.5 * (1.0 - np.cos(np.pi / faces))
    inset.set_xlabel(f"straight faces would cut inside it by {sagitta:.1e} D", fontsize=11, color=P["muted"])

    ax = fig.add_subplot(grid[1, :])
    figstyle.bare(ax)
    draw_cells(ax, ch, P, lw=0.45, keep=lambda c: (c[:, 0] < 12.5).all())
    draw_interface(ax, [c for c in ch if (np.asarray(c["c"])[:, 0] < 12.5).all()], P)
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(-0.1, 3.1)
    ax.set_title("Cooled channel: triangles in the air, quadrilaterals in the wall", fontsize=13)
    tag(ax, 6.0, 0.5, "air", P)
    tag(ax, 6.0, 2.0, "PDMS wall", P)
    figstyle.label(ax, 6.0, -0.45, "x / h (first 12 of 40 half heights); axis (symmetry) at the bottom, cooled face at the top",
                   P, size=11, color=P["muted"])
    handles = [Patch(facecolor=to_rgba(P["blue"], 0.22), edgecolor=P["blue"], label="flow cells"),
               Patch(facecolor=to_rgba(P["flame"], 0.22), edgecolor=P["flame"], label="solid cells"),
               Line2D([], [], color=P["plum"], lw=2.4, label="solid_interface"),
               Line2D([], [], color=P["fg"], lw=1.0, ls=(0, (3, 2)), marker="o", ms=3.5,
                      label="straight faces between the same nodes")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=12)
    fig.subplots_adjust(bottom=0.12)
    return fig


def field(ax, cells, norm, P):
    from matplotlib.collections import PolyCollection
    image = ax.add_collection(PolyCollection([outline(c) for c in cells], array=np.array([c["T"] for c in cells]),
                                             cmap=P["cmap"], norm=norm, rasterized=True, edgecolors="face",
                                             linewidths=0.2))
    hatch_solid(ax, cells)
    bold_interface(ax, cells, P)
    return image


def temperature(P, data):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    cyl, ch = data["cylinder"]["cells"], data["channel"]["cells"]
    T_aw = data["cylinder"]["T_aw"]
    fig = plt.figure(figsize=(10.5, 10.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 0.95], width_ratios=[1.35, 1.0], hspace=0.28, wspace=0.3)

    # The fiber: field; T along the line through it in the flow's direction; T around its surface
    ax = figstyle.bare(fig.add_subplot(grid[0, 0]))
    x0, x1, y0, y1 = CYLINDER_WINDOW
    image = field(ax, cyl, Normalize(T_INF, max(c["T"] for c in cyl)), P)
    ax.plot([x0, x1], [0.0, 0.0], color="#ffffff", lw=0.8, ls=(0, (4, 3)), zorder=5)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_title("Heated fiber, Re = 20: T (K)", fontsize=13)
    figstyle.label(ax, x0 + 0.08, y1 - 0.15, "flow →", P, size=11, color="#ffffff", ha="left")
    tag(ax, x1 - 0.6, y1 - 0.3, "helium", P)
    ax.annotate("PMMA fiber", xy=(-0.3, -0.38), xytext=(-0.55, -1.15), fontsize=12, color=P["fg"], ha="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor=P["bg"], edgecolor="none", alpha=0.9),
                arrowprops=dict(arrowstyle="-", color=P["bg"], lw=1.2), zorder=6)
    bar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.06, pad=0.03, aspect=40)
    bar.outline.set_visible(False)

    right = grid[0, 1].subgridspec(2, 1, hspace=0.55)
    ax = fig.add_subplot(right[0])
    crossed = [c for c in cyl if np.ptp(np.sign(np.asarray(c["c"])[:, 1])) > 0 and
               x0 <= np.mean(np.asarray(c["c"])[:, 0]) <= x1 and abs(np.mean(np.asarray(c["c"])[:, 1])) < 0.2]
    for zone, name in ((0, "helium"), (1, "fiber")):
        pts = sorted((np.mean(outline(c)[:, 0]), c["T"] - T_INF) for c in crossed if c["z"] == zone)
        x, T = np.array(pts).T
        if zone == 0:
            # Upstream and downstream of the fiber apart
            gap = np.argmax(x > 0.0)
            x, T = np.insert(x, gap, np.nan), np.insert(T, gap, np.nan)
        ax.plot(x, T, color=zones(P)[zone], lw=1.4, marker="o", ms=2.5, label=f"{name} cells")
    ax.axvspan(-0.5, 0.5, color=P["faint"], lw=0)
    ax.set_xlabel("x / D along the dashed line")
    ax.set_ylabel(r"$T - T_\infty$ (K)")
    ax.set_xlim(x0, x1)
    top = max(c["T"] for c in cyl) - T_INF
    ax.set_ylim(0.0, 1.45 * top)
    figstyle.label(ax, 2.6, 0.6 * top, "helium cells", P, size=11, color=zones(P)[0])
    figstyle.label(ax, 0.0, 1.22 * top, "fiber cells", P, size=11, color=zones(P)[1])

    ax = fig.add_subplot(right[1])
    wall = np.array(data["cylinder"]["wall"])
    order = np.argsort(np.abs(wall[:, 0]))
    ax.plot(np.abs(wall[order, 0]), wall[order, 1] - T_INF, "o", ms=3, color=P["plum"], label="surface, both halves")
    mean = wall[:, 1].mean() - T_INF
    ax.axhline(mean, color=P["muted"], lw=1.0, ls="--", label=f"mean, {mean:.1f} K")
    ax.set_xlabel("angle from the front stagnation point (deg)")
    ax.set_ylabel(r"$T_w - T_\infty$ (K)")
    ax.set_xlim(0.0, 180.0)
    ax.set_xticks([0, 45, 90, 135, 180])
    lo, hi = wall[:, 1].min() - T_INF, wall[:, 1].max() - T_INF
    ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.9 * (hi - lo))
    ax.legend(loc="upper left", fontsize=10, ncol=2)

    # The channel: field of its 40 h (y stretched), and the profile at x = 20 h against the exact mode
    ax = fig.add_subplot(grid[1, 0])
    image = field(ax, ch, Normalize(T_INF, 350.0), P)
    ax.axvline(min((0.5 * (np.asarray(c["c"])[:, 0].min() + np.asarray(c["c"])[:, 0].max()) for c in ch),
                   key=lambda x: abs(x - CHANNEL_STATION)), color="#ffffff", lw=0.8, ls=(0, (4, 3)), zorder=5)
    ax.set_xlim(0.0, 40.0)
    ax.set_ylim(0.0, 3.0)
    ax.set_xlabel("x / h")
    ax.set_ylabel("y / h")
    ax.set_title("Cooled channel: T (K), y stretched", fontsize=13)
    tag(ax, 31.0, 0.5, "air", P)
    tag(ax, 31.0, 2.0, "PDMS wall", P)
    bar = fig.colorbar(image, ax=ax, orientation="vertical", fraction=0.05, pad=0.02)
    bar.outline.set_visible(False)

    ax = fig.add_subplot(grid[1, 1])
    check = channel_check()
    beta, f = check.mode()
    # The column of cells whose middle is nearest the station, minus that 10 h downstream, which leaves the mode
    # alone: the small x-independent heating by viscous dissipation near the wall (and cooling by expansion near
    # the axis) cancels
    middle = lambda c: 0.5 * (np.asarray(c["c"])[:, 0].min() + np.asarray(c["c"])[:, 0].max())  # noqa: E731
    nearest = lambda x0: min((middle(c) for c in ch), key=lambda x: abs(x - x0))  # noqa: E731
    station, later = nearest(CHANNEL_STATION), nearest(CHANNEL_LATER)
    by_height = lambda x: sorted((c for c in ch if abs(middle(c) - x) < 1e-6),  # noqa: E731
                                 key=lambda c: tuple(np.mean(outline(c), axis=0)[::-1]))
    column, downstream = by_height(station), by_height(later)
    ys = np.array([np.mean(outline(c)[:, 1]) for c in column])
    Ts = np.array([a["T"] - b["T"] for a, b in zip(column, downstream)])
    exact_y = np.linspace(0.0, 3.0, 301)
    scale = np.dot(Ts, f(ys * H)) / np.dot(f(ys * H), f(ys * H))
    ax.axhspan(1.0, 3.0, facecolor=P["faint"], edgecolor=P["muted"], hatch="///", lw=0)
    ax.axhline(1.0, color=P["fg"], lw=2.0)
    ax.plot(f(exact_y * H) * scale, exact_y, color=P["muted"], lw=1.2, ls="--", label="exact mode")
    for zone, name in ((0, "air"), (1, "wall")):
        sel = np.array([c["z"] == zone for c in column])
        ax.plot(Ts[sel], ys[sel], "o", ms=4, color=zones(P)[zone], label=f"{name} cells")
    ax.set_xlabel(rf"$T(x = {station:.1f}\,h) - T(x = {later:.1f}\,h)$ (K)")
    ax.set_ylabel("y / h")
    ax.set_ylim(0.0, 3.0)
    ax.set_xlim(0.0, 1.05 * Ts.max())
    tag(ax, 0.8 * Ts.max(), 2.5, "PDMS wall", P)
    tag(ax, 0.5 * Ts.max(), 0.15, "air", P)
    ax.legend(loc="lower left", fontsize=10)
    return fig


def figures():
    if not DATA.exists():
        return
    data = json.loads(DATA.read_text())
    figstyle.save("conjugate-walls-mesh", lambda P: mesh(P, data))
    figstyle.save("conjugate-walls-temperature", lambda P: temperature(P, data))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", help="2D Mallard executable: run the examples again")
    args = ap.parse_args()
    if args.mallard:
        run(args.mallard)
    figures()


if __name__ == "__main__":
    main()
