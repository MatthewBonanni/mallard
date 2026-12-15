"""Shared style of the documentation figures: each figure is drawn twice, for
the light and the dark theme of the website, as SVG with a transparent
background and real text.

A figure is a function draw(P) -> matplotlib Figure, where P is the theme's
palette; save(name, draw) writes docs/images/guide/<name>-light.svg and
<name>-dark.svg. The pages show them with

    ![alt](../images/guide/<name>-light.svg#gh-light-mode-only)
    ![alt](../images/guide/<name>-dark.svg#gh-dark-mode-only)

which GitHub and the website (build.sh maps the fragments) both honor.
"""
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "docs" / "images" / "guide"

LIGHT = dict(
    name="light",
    bg="#ffffff",
    fg="#1f1a1d",
    muted="#6b6166",
    line="#3b3338",
    mesh="#c9bfc4",
    faint="#ece6e9",
    panel="#f6f1f3",
    teal="#12655f",
    flame="#d9730d",
    plum="#7b3f6e",
    blue="#2f6db5",
    red="#c0392b",
    green="#3a7d2c",
    gold="#b58900",
    cmap="viridis",
)

DARK = dict(
    name="dark",
    bg="#171114",
    fg="#ece4e7",
    muted="#a99ea3",
    line="#cfc6ca",
    mesh="#4d4247",
    faint="#2a2126",
    panel="#211a1e",
    teal="#5fcfc1",
    flame="#f2a04d",
    plum="#d79bcb",
    blue="#7fb0ea",
    red="#f08070",
    green="#8fd17f",
    gold="#e3c45a",
    cmap="viridis",
)

THEMES = (LIGHT, DARK)

# Also write PNGs on the site's backgrounds into this directory, for review
PREVIEW = os.environ.get("MALLARD_FIGURE_PREVIEW")


def _rc(P):
    return {
        "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 13,
        "svg.fonttype": "none",
        "svg.hashsalt": "mallard",
        "text.color": P["fg"],
        "axes.labelcolor": P["fg"],
        "axes.edgecolor": P["muted"],
        "axes.facecolor": "none",
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": P["muted"],
        "ytick.color": P["muted"],
        "xtick.labelcolor": P["fg"],
        "ytick.labelcolor": P["fg"],
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.frameon": False,
        "legend.fontsize": 12,
        "figure.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "lines.linewidth": 1.8,
        "hatch.color": P["muted"],
    }


def _densify(pts, px):
    """Points along the polyline pts at most a pixel apart."""
    if len(pts) < 2:
        return pts
    steps = np.maximum(np.ceil(np.hypot(*np.diff(pts, axis=0).T) / px), 1).astype(int)
    return np.vstack([pts[:1]] + [a + np.outer(np.arange(1, n + 1) / n, b - a) for a, b, n in zip(pts[:-1], pts[1:], steps)])


def _marks(art, px):
    """What art draws, in display coordinates: [(points, reach, filled path or None)]."""
    from matplotlib import cbook
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    def drawn(ls, lw):
        return ls not in ("None", "none", "", " ") and lw > 0

    out = []
    if isinstance(art, Line2D) and len(art.get_xdata()):
        x, y = np.asarray(art.get_xdata(), float), np.asarray(art.get_ydata(), float)
        if art.get_drawstyle() in cbook.STEP_LOOKUP_MAP and art.get_drawstyle() != "default":
            x, y = cbook.STEP_LOOKUP_MAP[art.get_drawstyle()](x, y)
        pts = art.get_transform().transform(np.column_stack([x, y]))
        pts = pts[np.isfinite(pts).all(axis=1)]
        line = drawn(art.get_linestyle(), art.get_linewidth())
        marked = art.get_marker() not in (None, "None", "none", "", " ")
        if line or marked:
            reach = ((art.get_markersize() if marked else 0) + (art.get_linewidth() if line else 0)) * px / 2
            out.append((_densify(pts, px) if line else pts, reach, None))
    elif isinstance(art, Patch):
        path = art.get_transform().transform_path(art.get_path())
        filled = art.get_fill() and art.get_facecolor()[3] > 0
        for poly in path.to_polygons(closed_only=False):
            out.append((_densify(poly, px), art.get_linewidth() * px / 2, path if filled else None))
    elif isinstance(art, PathCollection):
        offsets = art.get_offset_transform().transform(art.get_offsets())
        sizes = art.get_sizes()
        reach = (np.sqrt(sizes.max()) if len(sizes) else 6.0) * px / 2
        out.append((offsets[np.isfinite(offsets).all(axis=1)], reach, None))
    elif isinstance(art, (LineCollection, PolyCollection)):
        filled = isinstance(art, PolyCollection) and len(art.get_facecolor()) and art.get_facecolor()[:, 3].max() > 0
        lw = (max(art.get_linewidth()) if len(art.get_linewidth()) else 1.0) * px / 2
        for path in art.get_paths():
            path = art.get_transform().transform_path(path)
            for poly in path.to_polygons(closed_only=False):
                out.append((_densify(poly, px), lw, path if filled else None))
    return out


def legend_overlaps(fig):
    """What each legend of fig touches: its frame if drawn, else its handles, labels and title, against every line,
    marker, bar, step histogram, scatter point and filled area of its axes."""
    from matplotlib.spines import Spine

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    px = fig.dpi / 72
    found = []
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None or not legend.get_visible():
            continue
        frame = legend.get_frame()
        if legend.get_frame_on() and frame.get_visible() and frame.get_alpha() != 0:
            boxes = [legend.get_window_extent(renderer)]
        else:
            parts = legend.get_texts() + legend.legend_handles + [legend.get_title()]
            boxes = [a.get_window_extent(renderer) for a in parts if a is not None and a.get_visible() and
                     (not hasattr(a, "get_text") or a.get_text())]
        boxes = [b.padded(2 * px) for b in boxes if b.width > 0 and b.height > 0]
        where = f"legend of '{ax.get_title()}'" if ax.get_title() else "legend"
        for art in ax.get_children():
            if art is ax.patch or not art.get_visible() or art is legend or isinstance(art, Spine):
                continue
            for pts, reach, filled in _marks(art, px):
                hit = any(((pts[:, 0] > b.x0 - reach) & (pts[:, 0] < b.x1 + reach) &
                           (pts[:, 1] > b.y0 - reach) & (pts[:, 1] < b.y1 + reach)).any() for b in boxes if len(pts))
                hit = hit or (filled is not None and any(filled.contains_point(((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2))
                                                         for b in boxes))
                if hit:
                    label = art.get_label()
                    found.append(f"{where} touches {type(art).__name__} '{label}'" if label and not label.startswith("_")
                                 else f"{where} touches an unlabeled {type(art).__name__}")
                    break
    return sorted(set(found))


def save(name, draw, out=OUT, rc=None, legend_overlap_ok=False):
    """Draw the figure once per theme and write both SVGs into out; rc overrides the style's settings.

    A legend that touches the data is an error; legend_overlap_ok=True lets a figure keep one on purpose.
    """
    out.mkdir(parents=True, exist_ok=True)
    for P in THEMES:
        with plt.rc_context({**_rc(P), **(rc or {})}):
            fig = draw(P)
            overlaps = [] if legend_overlap_ok else legend_overlaps(fig)
            if overlaps:
                plt.close(fig)
                raise RuntimeError(f"{name} ({P['name']}): " + "; ".join(overlaps))
            path = out / f"{name}-{P['name']}.svg"
            fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.04, metadata={"Date": None}, dpi=150)
            if PREVIEW:
                bg = "#ffffff" if P["name"] == "light" else "#171114"
                fig.savefig(Path(PREVIEW) / f"{name}-{P['name']}.png", dpi=110, bbox_inches="tight",
                            pad_inches=0.1, facecolor=bg, transparent=False)
            plt.close(fig)
    print(f"wrote {name}-{{light,dark}}.svg")


def label(ax, x, y, text, P, color=None, size=13, box=False, **kw):
    """Text on a plot; box puts it on the page background (over a mesh); kw passes ha, va, rotation..."""
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    if box:
        kw["bbox"] = dict(boxstyle="round,pad=0.25", facecolor=P["bg"], edgecolor="none", alpha=0.9)
    return ax.text(x, y, text, color=color or P["fg"], fontsize=size, **kw)


def bare(ax):
    """An axis with equal aspect and nothing but the drawing."""
    ax.set_aspect("equal")
    ax.axis("off")
    return ax
