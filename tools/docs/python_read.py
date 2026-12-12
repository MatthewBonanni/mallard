"""The figure of the Python package against ParaView's pvbatch (docs/design/python_package.md#performance): whole
script's wall time and peak memory of each post-processing task, from python_read.json, which
benchmarks/python_read/summarize.py writes (benchmarks/README.md).

    python tools/docs/python_read.py
"""
import json
from pathlib import Path

import numpy as np

import figstyle

DATA = Path(__file__).resolve().parent / "python_read.json"
OUT = Path(__file__).resolve().parents[2] / "docs" / "images" / "design"
CASES = {"tut2d": "2D, 115k triangles", "big2d": "2D, 1M quadrilaterals", "big3d": "3D, 1M hexahedra"}
FILES = {"vtkhdf.vtkhdf": "VTKHDF", "xdmf.xmf": "XDMF", "pvtu.pvd": "PVTU"}
# Metric (index in the rows of summarize.py), axis label, limits and ticks: one log axis per row of panels
AXES = [(1, "whole script (s)", 0.1, 20.0, [0.1, 0.3, 1, 3, 10]),
        (2, "peak memory (MB)", 20.0, 2000.0, [30, 100, 300, 1000])]
TASKS = {"field": "Read a field", "probe": "Time series at a point", "average": "Time average"}


def figure(rows):
    by = {(r["case"], r["file"], r["task"]): r for r in rows}
    labels = [(c, f) for c in CASES for f in FILES if any((c, f, t) in by for t in TASKS)]
    y = np.arange(len(labels))[::-1].astype(float)

    def draw(P):
        fig, axes = figstyle.plt.subplots(2, 3, figsize=(13, 8.6), sharey=True)
        colors = {"mallard": P["teal"], "pvbatch": P["flame"]}
        for j, task in enumerate(TASKS):
            for i, (metric, unit, lo, hi, ticks) in enumerate(AXES):
                ax = axes[i, j]
                for k, tool in enumerate(("mallard", "pvbatch")):
                    v = np.array([by[c, f, task][tool][metric] if (c, f, task) in by else np.nan for c, f in labels])
                    ax.barh(y + (0.2 if k == 0 else -0.2), v - lo, left=lo, height=0.38, color=colors[tool],
                            label="mallard package" if tool == "mallard" else "ParaView pvbatch")
                ax.set_xscale("log")
                ax.set_xlim(lo, hi)
                ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
                ax.xaxis.set_minor_formatter(figstyle.plt.NullFormatter())
                ax.set_xlabel(unit)
                ax.grid(axis="x", color=P["faint"], lw=0.8)
                ax.set_axisbelow(True)
                if i == 0:
                    ax.set_title(TASKS[task], loc="left")
        axes[0, 0].set_yticks(y, [f"{CASES[c]}, {FILES[f]}" for c, f in labels])
        axes[1, 0].set_yticks(y, [f"{CASES[c]}, {FILES[f]}" for c, f in labels])
        for ax in axes.flat:
            ax.set_ylim(y.min() - 0.6, y.max() + 0.6)
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.legend(handles, names, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        return fig

    figstyle.save("python_read", draw, out=OUT)


def figures():
    """The figure from the saved results (make_figures.py)."""
    figure(json.loads(DATA.read_text()))


if __name__ == "__main__":
    figures()
