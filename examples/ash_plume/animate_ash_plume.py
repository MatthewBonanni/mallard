#!/usr/bin/env python3
"""Animation of the ash-plume example (examples/ash_plume): the gas temperature
with the ash on it, colored by diameter, and the deposit on the ground.

    python animate_ash_plume.py RUN_DIR [--mp4 ash_plume.mp4] [--poster ash_plume_poster.jpg] [--every 1]

Reads RUN_DIR/solut/plume.vtkhdf (the mesh and particle blocks of each
snapshot) and RUN_DIR/particle_crossings_floor.csv. Each frame: above, the
temperature over the ambient with every parcel, sized and colored by its
diameter; below, the parcels on the ground so far, by landing point and
diameter. Writes the MP4 (needs imageio-ffmpeg) and a poster of the last
frame.
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_ash_plume import read_csv, setup  # noqa: E402

BG, FG, MUTED = "#0d1117", "#e6edf3", "#8b949e"
T0 = 1.0 / 1.4


def frames(path):
    """(t, mesh bounds, T / T0 on the cell grid, particle x, y, d) of every snapshot of the series."""
    with h5py.File(path, "r") as f:
        mesh, parts = f["VTKHDF/mesh"], f["VTKHDF/particles"]
        pts = mesh["Points"][...]
        conn = mesh["Connectivity"][...].reshape(-1, 4)
        centers = np.round(pts[conn].mean(axis=1), 9)
        n = conn.shape[0]
        xs, ys = np.unique(centers[:, 0]), np.unique(centers[:, 1])
        ix, iy = np.searchsorted(xs, centers[:, 0]), np.searchsorted(ys, centers[:, 1])
        bounds = [pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max()]
        ms, ps = mesh["Steps"], parts["Steps"]
        for k, t in enumerate(ms["Values"][...]):
            at = int(ms["CellDataOffsets/T"][k])
            grid = np.full((ys.size, xs.size), np.nan)
            grid[iy, ix] = mesh["CellData/T"][at:at + n] / T0
            p0, npts = int(ps["PointOffsets"][k]), int(parts["NumberOfPoints"][k])
            d0 = int(ps["PointDataOffsets/D_P"][k])
            if npts == 0:
                yield float(t), bounds, grid, np.empty(0), np.empty(0), np.empty(0)
                continue
            xy = parts["Points"][p0:p0 + npts]
            yield float(t), bounds, grid, xy[:, 0], xy[:, 1], parts["PointData/D_P"][d0:d0 + npts]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--mp4", default="ash_plume.mp4")
    ap.add_argument("--poster", default="ash_plume_poster.jpg")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args()
    run = Path(a.run_dir)
    s = setup(run / "input.toml")
    floor = read_csv(run / "particle_crossings_floor.csv")
    import imageio.v2 as imageio

    plt.rcParams.update({"text.color": FG, "axes.labelcolor": FG, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": MUTED, "font.size": 14})
    writer = imageio.get_writer(a.mp4, fps=a.fps, codec="libx264", quality=8, macro_block_size=8)
    last = None
    dmin, dmax = np.min(floor["D_P"]), np.max(floor["D_P"])
    for k, (t, b, grid, px, py, d) in enumerate(frames(str(run / "solut" / "plume.vtkhdf"))):
        if k % a.every:
            continue
        fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
        ax = fig.add_axes([0.05, 0.36, 0.86, 0.58])
        ax.set_facecolor(BG)
        im = ax.imshow(grid, origin="lower", extent=b, cmap="inferno", vmin=1.0, vmax=2.0, interpolation="bilinear")
        size = 2 + 14 * ((d - dmin) / (dmax - dmin)) ** 2
        ax.scatter(px, py, s=size, c=d * 1e3, cmap="viridis", vmin=dmin * 1e3, vmax=dmax * 1e3, linewidths=0)
        ax.set_xlim(b[0], b[1])
        ax.set_ylim(b[2], b[3])
        ax.set_aspect("equal")
        ax.set_title(f"Ash settling out of a buoyant plume in a crosswind    t = {t:6.1f}", color=FG, loc="left")
        cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.45, 0.012, 0.4]))
        cb.set_label("T / T$_0$")
        ground = fig.add_axes([0.05, 0.07, 0.86 * 0.996, 0.2], sharex=ax)
        ground.set_facecolor(BG)
        on = floor["t"] <= t
        sc = ground.scatter(floor["x"][on], floor["D_P"][on] * 1e3, s=3, c=floor["D_P"][on] * 1e3, cmap="viridis",
                            vmin=dmin * 1e3, vmax=dmax * 1e3, linewidths=0)
        ground.set_ylim(dmin * 1e3 * 0.9, dmax * 1e3 * 1.05)
        ground.set_xlabel("landing point x")
        ground.set_ylabel("diameter (x 10$^{-3}$)")
        ground.set_title(f"ash on the ground: {on.sum()} parcels", color=FG, loc="left")
        cb = fig.colorbar(sc, cax=fig.add_axes([0.925, 0.07, 0.012, 0.2]))
        cb.set_label("diameter (x 10$^{-3}$)")
        fig.canvas.draw()
        frame = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.append_data(frame)
        last = frame
        plt.close(fig)
    writer.close()
    if last is not None:
        imageio.imwrite(a.poster, last, quality=90)
    print(f"wrote {a.mp4} and {a.poster}")


if __name__ == "__main__":
    main()
