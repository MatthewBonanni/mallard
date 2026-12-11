#!/usr/bin/env python3
"""Movie of a cut-plane series: each polygon flat in its own value (no interpolation, no smoothing).

    animate_plane.py PREFIX OUTPUT_BASE --field NAME:CMAP:VMIN:VMAX:LABEL [--field ...] [--columns 1]
        [--axes x,y] [--scale 1000] [--units mm] [--title TEXT] [--crop=X0,X1,Y0,Y1] [--fps 24]
        [--every 1] [--t-scale 1000] [--t-unit ms] [--poster-time T]

PREFIX is the series' path prefix (PREFIX_<step>.vtkhdf, .vtp or .vtu: the cut planes of a run's
[[write_data]]). Each --field is a panel, --columns per row; a component such as VORTICITY_Z is read
as is, NAME*FACTOR scales it (VORTICITY_Z*1e-3), and magnitudes are not computed. Writes
OUTPUT_BASE.mp4, OUTPUT_BASE_poster.png (at --poster-time, default the last frame) and
OUTPUT_BASE_frames/.
"""
import argparse
import glob
import os
import re
import subprocess

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pyvista as pv  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

BG, FG, MUTED = "#0d1117", "#e6edf3", "#8b949e"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "mathtext.fontset": "cm",
                     "svg.fonttype": "path", "text.color": FG, "font.size": 15})
AX = {"x": 0, "y": 1, "z": 2}


def snapshots(prefix):
    files = [p for p in glob.glob(prefix + "_*") if re.search(r"_\d+\.(vtkhdf|vtp|vtu)$", p)]
    return sorted(files, key=lambda p: int(re.search(r"_(\d+)\.\w+$", p).group(1)))


def load(path):
    m = pv.get_reader(path).read()
    if not isinstance(m, pv.PolyData):
        m = m.extract_surface(algorithm="dataset_surface")
    faces = m.faces
    polys, i = [], 0
    while i < len(faces):
        n = faces[i]
        polys.append(faces[i + 1:i + 1 + n])
        i += n + 1
    t = float(m.field_data["TIME"][0])
    return m, polys, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("output_base")
    ap.add_argument("--field", action="append", required=True)
    ap.add_argument("--axes", default="x,y")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--units", default="m")
    ap.add_argument("--title", default="")
    ap.add_argument("--crop")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--t-scale", type=float, default=1.0)
    ap.add_argument("--t-unit", default="")
    ap.add_argument("--poster-time", type=float)
    ap.add_argument("--width", type=float, default=19.2)
    ap.add_argument("--height", type=float, default=10.8)
    ap.add_argument("--columns", type=int, default=1, help="panels per row")
    a = ap.parse_args()
    fields = []
    for f in a.field:
        name, cmap, lo, hi, label = f.split(":", 4)
        name, _, factor = name.partition("*")
        fields.append((name, cmap, float(lo), float(hi), label, float(factor or 1.0)))
    i0, i1 = (AX[c] for c in a.axes.split(","))
    files = snapshots(a.prefix)[:: a.every]
    frames = a.output_base + "_frames"
    os.makedirs(frames, exist_ok=True)
    poster = None
    if a.poster_time is not None:
        ts = [float(pv.get_reader(f).read().field_data["TIME"][0]) for f in files]
        poster = int(np.argmin(np.abs(np.array(ts) - a.poster_time)))
    geometry = None
    for n, f in enumerate(files):
        m, polys, t = load(f)
        if geometry is None or len(polys) != geometry[0]:
            pts = m.points[:, [i0, i1]] * a.scale
            verts = [pts[p] for p in polys]
            geometry = (len(polys), verts)
        verts = geometry[1]
        fig = plt.figure(figsize=(a.width, a.height), dpi=100, facecolor=BG)
        k = len(fields)
        nc = max(1, min(a.columns, k))
        nr = -(-k // nc)
        top, bottom, left, right = 0.86, 0.06, 0.05, 0.98
        h = (top - bottom) / nr
        w = (right - left) / nc
        for j, (name, cmap, lo, hi, label, factor) in enumerate(fields):
            r, c = divmod(j, nc)
            px = left + c * w
            py = top - (r + 1) * h
            ax = fig.add_axes([px, py + 0.05 * h, 0.80 * w, 0.86 * h] if nc == 1 else
                              [px + 0.03 * w, py + 0.30 * h, 0.92 * w, 0.66 * h])
            ax.set_facecolor(BG)
            pc = PolyCollection(verts, array=factor * np.asarray(m.cell_data[name]), cmap=cmap, edgecolors="face",
                                linewidths=0.0, antialiased=False)
            pc.set_clim(lo, hi)
            ax.add_collection(pc)
            if a.crop:
                x0, x1, y0, y1 = (float(v) for v in a.crop.split(","))
            else:
                allp = np.concatenate(verts)
                x0, y0 = allp.min(axis=0)
                x1, y1 = allp.max(axis=0)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)
            ax.set_aspect("equal")
            ax.tick_params(colors=MUTED, labelcolor=FG)
            for s in ax.spines.values():
                s.set_color(MUTED)
            if r == nr - 1:
                ax.set_xlabel(f"{a.axes[0]} [{a.units}]", color=FG)
            if c == 0:
                ax.set_ylabel(f"{a.axes[-1]} [{a.units}]", color=FG)
            if nc == 1:
                cax = fig.add_axes([px + 0.82 * w, py + 0.15 * h, 0.012, 0.66 * h])
                cb = fig.colorbar(pc, cax=cax)
            else:
                ax.apply_aspect()
                b = ax.get_position()
                cax = fig.add_axes([b.x0 + 0.2 * b.width, b.y0 - 0.15, 0.6 * b.width, 0.022])
                cb = fig.colorbar(pc, cax=cax, orientation="horizontal")
            cb.set_label(label, color=FG)
            cb.ax.tick_params(colors=MUTED, labelcolor=FG)
        fig.text(0.05, 0.93, a.title, fontsize=22, color=FG)
        fig.text(0.95, 0.93, f"t = {t * a.t_scale:.2f} {a.t_unit}", fontsize=18, color=FG, ha="right")
        fig.savefig(os.path.join(frames, f"frame_{n:05d}.png"), facecolor=BG)
        if n == (poster if poster is not None else len(files) - 1):
            fig.savefig(a.output_base + "_poster.png", facecolor=BG, dpi=150)
        plt.close(fig)
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                    os.path.join(frames, "frame_%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v",
                    "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags", "+faststart",
                    a.output_base + ".mp4"], check=True)
    print(f"wrote {a.output_base}.mp4 ({len(files)} frames)")


if __name__ == "__main__":
    main()
