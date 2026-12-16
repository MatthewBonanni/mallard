#!/usr/bin/env python3
"""Taylor-Green vortex on a box of hexahedra, pyramids and prisms: movie, slices and dissipation.

    animate_tgv_mixed.py MIXED_RUN HEX_RUN OUTPUT_BASE [--sub 12] [--fps 24]

MIXED_RUN and HEX_RUN are the gallery runs tgv-mixed (cartesian_mixed, 81^3 blocks) and tgv-hex4 (117^3
hexahedra), both fourth-order TENO-E. Each writes integrals.csv and, every time unit, movie/q_*.vtu (the
Q = 1 isosurface as Lagrange triangles of the reconstruction polynomials) and the cut planes
movie/plane_{hex,pyramid,prism}_*.vtkhdf. Lagrange cells are drawn from their polynomials (subdivided 4
times per edge); nothing is smoothed. Writes OUTPUT_BASE.mp4 (the mixed run's isosurface colored by the
vorticity magnitude while the camera turns, beside the dissipation rate of both runs),
OUTPUT_BASE_poster.png, OUTPUT_BASE_slices.png (|omega| at t = 9 on x = pi/3, pi and 5 pi/3 of the mixed
box) and OUTPUT_BASE_dissipation-{light,dark}.svg.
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

pv.OFF_SCREEN = True
BG, FG, MUTED, ORANGE, BLUE = "#0d1117", "#e6edf3", "#8b949e", "#f2a04d", "#7fb0ea"
RC = {"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "mathtext.fontset": "cm", "svg.fonttype": "path",
      "axes.spines.top": False, "axes.spines.right": False, "font.size": 15}
DNS_PEAK = (8.97, 0.01286)  # 512^3 pseudo-spectral reference (examples/taylor_green_3d)
SUB = int(os.environ.get("TGV_SUB", "4"))


def step_of(p):
    return int(re.search(r"_(\d+)\.(vtu|vtkhdf)$", p).group(1))


def series(run, name, ext):
    return sorted((p for p in glob.glob(os.path.join(run, "movie", f"{name}_*.{ext}")) if re.search(r"_\d+\.", p)),
                  key=step_of)


def dissipation(run):
    d = np.genfromtxt(os.path.join(run, "integrals.csv"), delimiter=",", names=True)
    t, e = d["t"], d["KINETIC_ENERGY"] / (2 * np.pi) ** 3
    return t[1:-1], -(e[2:] - e[:-2]) / (t[2:] - t[:-2])


def wmag(m):
    return np.linalg.norm(np.c_[m["VORTICITY_X"], m["VORTICITY_Y"], m["VORTICITY_Z"]], axis=1)


def surface(path):
    m = pv.read(path)
    if m.n_cells == 0:
        return None
    s = m.extract_surface(nonlinear_subdivision=SUB, algorithm="dataset_surface")
    s["W"] = wmag(s)
    return s


def time_of(path):
    m = pv.read(path)
    return float(m.field_data["TIME"][0]) if "TIME" in m.field_data else np.nan


def render_iso(s, azimuth, size):
    p = pv.Plotter(off_screen=True, window_size=size)
    p.set_background(BG)
    L = 2 * np.pi
    for x0, x1, c in ((0, L / 3, "#5fcfc1"), (L / 3, 2 * L / 3, "#d79bcb"), (2 * L / 3, L, "#e3c45a")):
        p.add_mesh(pv.Box(bounds=(x0, x1, 0, L, 0, L)).outline(), color=c, line_width=2)
    if s is not None:
        p.add_mesh(s, scalars="W", cmap="plasma", clim=(0, 12), show_scalar_bar=False, smooth_shading=False,
                   ambient=0.35, diffuse=0.75, specular=0.15)
    p.camera_position = [(L * 2.3, -L * 1.5, L * 1.6), (L / 2, L / 2, L / 2), (0, 0, 1)]
    p.camera.azimuth = azimuth
    img = p.screenshot(return_img=True)
    p.close()
    return img


def plot_dissipation(ax, curves, t_now, fg, muted):
    for label, (t, eps), color in curves:
        m = t <= t_now
        ax.plot(t[m], eps[m], color=color, lw=2.2, label=label)
    ax.plot(*DNS_PEAK, "o", mfc="none", mec=fg, ms=10, mew=1.8, label="512$^3$ spectral DNS, peak")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 0.0145)
    ax.set_xlabel("t")
    ax.set_ylabel(r"$-\mathrm{d}E_k/\mathrm{d}t$")
    ax.legend(loc="upper left", frameon=False, fontsize=13, labelcolor=fg)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(muted)
    ax.tick_params(colors=muted, labelcolor=fg)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mixed")
    ap.add_argument("hex")
    ap.add_argument("output_base")
    ap.add_argument("--sub", type=int, default=12, help="movie frames per snapshot (the camera turns)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--iso-only", metavar="DIR", help="only render the isosurface views into DIR (on the pod)")
    ap.add_argument("--iso-dir", metavar="DIR", help="isosurface views rendered by --iso-only")
    ap.add_argument("--select", default=":", help="with --iso-only, the snapshots I0:I1 only (parallel renders)")
    a = ap.parse_args()
    plt.rcParams.update(RC)
    qs = series(a.mixed, "q", "vtu")
    if a.iso_only:
        import imageio.v3 as iio
        os.makedirs(a.iso_only, exist_ok=True)
        i0, i1 = (int(v) if v else None for v in a.select.split(":"))
        picked = list(range(len(qs)))[i0:i1]
        with open(os.path.join(a.iso_only, f"times_{picked[0]:03d}.csv"), "w") as f:
            for qi in picked:
                q = qs[qi]
                s, t = surface(q), time_of(q)
                f.write(f"{qi},{t!r}\n")
                f.flush()
                for j in range(a.sub):
                    az = 360.0 * (qi * a.sub + j) / (len(qs) * a.sub)
                    iio.imwrite(os.path.join(a.iso_only, f"iso_{qi:03d}_{j:02d}.png"), render_iso(s, az, (1200, 1000)))
                print(f"{q}: t = {t:.2f}", flush=True)
        return
    curves = [("mixed: hexahedra, pyramids, prisms (1.59M)", dissipation(a.mixed), ORANGE),
              ("hexahedra only (1.60M)", dissipation(a.hex), BLUE)]
    for label, (t, eps), _ in curves:
        k = np.argmax(eps)
        print(f"{label}: peak -dE/dt {eps[k]:.5f} at t = {t[k]:.2f}")

    # Dissipation, light and dark SVG
    for theme, bg, fg, muted in (("light", "#ffffff", "#1f1a1d", "#6b6166"), ("dark", "#171114", "#ece4e7", "#a99ea3")):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        plot_dissipation(ax, curves, 99, fg, muted)
        fig.savefig(f"{a.output_base}_dissipation-{theme}.svg", bbox_inches="tight", transparent=True)
        plt.close(fig)

    # Slices at t = 9 of the mixed box
    snaps = {k: series(a.mixed, f"plane_{k}", "vtkhdf") for k in ("hex", "pyramid", "prism")}
    times = [time_of(p) for p in snaps["hex"]]
    i9 = int(np.argmin(np.abs(np.array(times) - 9.0)))
    fig, axs = plt.subplots(1, 3, figsize=(19.2, 7.0), facecolor=BG)
    for ax, (k, xl) in zip(axs, (("hex", r"$x = \pi/3$: hexahedra"), ("pyramid", r"$x = \pi$: pyramids"),
                                 ("prism", r"$x = 5\pi/3$: prisms"))):
        m = pv.get_reader(snaps[k][i9]).read()
        s = m.extract_surface(nonlinear_subdivision=SUB, algorithm="dataset_surface").triangulate()
        w = wmag(s)
        tri = s.faces.reshape(-1, 4)[:, 1:]
        y, z = s.points[:, 1], s.points[:, 2]
        tc = ax.tripcolor(y, z, tri, facecolors=w[tri].mean(axis=1), shading="flat", cmap="magma", vmin=0, vmax=14,
                          edgecolors="face", linewidth=0)
        ax.set_aspect("equal")
        ax.set_facecolor(BG)
        ax.set_title(xl, color=FG, fontsize=17)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(tc, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label(r"$|\omega|$", color=FG, rotation=0, labelpad=14)
    cb.ax.tick_params(colors=MUTED, labelcolor=FG)
    fig.suptitle(f"Vorticity magnitude at t = {times[i9]:.1f}, fourth-order TENO-E polynomials", color=FG,
                 fontsize=20)
    fig.savefig(f"{a.output_base}_slices.png", facecolor=BG, dpi=150)
    plt.close(fig)

    # Movie
    frames = a.output_base + "_frames"
    os.makedirs(frames, exist_ok=True)
    n = 0
    import imageio.v3 as iio
    views = np.concatenate([np.genfromtxt(p, delimiter=",", ndmin=2)
                            for p in glob.glob(os.path.join(a.iso_dir, "times*.csv"))])
    views = views[np.argsort(views[:, 0])]
    for qi, t in views:
        qi = int(qi)
        for j in range(a.sub):
            img = iio.imread(os.path.join(a.iso_dir, f"iso_{qi:03d}_{j:02d}.png"))
            fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
            ax = fig.add_axes([0.0, 0.05, 0.6, 0.85])
            ax.imshow(img)
            ax.axis("off")
            axd = fig.add_axes([0.66, 0.2, 0.31, 0.55])
            axd.set_facecolor(BG)
            plot_dissipation(axd, curves, t, FG, MUTED)
            fig.text(0.03, 0.93, "Taylor–Green vortex, Re = 1600, on hexahedra, pyramids and prisms", color=FG,
                     fontsize=24)
            fig.text(0.03, 0.06, f"t = {t:4.1f}    Q = 1 isosurface colored by |ω|; thirds of the box: hexahedra, "
                     "pyramids, prisms", color=MUTED, fontsize=15)
            fig.savefig(os.path.join(frames, f"frame_{n:05d}.png"), facecolor=BG)
            if abs(t - 9.0) < 0.5 and j == 0:
                fig.savefig(a.output_base + "_poster.png", facecolor=BG)
            plt.close(fig)
            n += 1
    import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                    os.path.join(frames, "frame_%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
                    "-preset", "slow", "-movflags", "+faststart", a.output_base + ".mp4"], check=True)
    print(f"wrote {a.output_base}.mp4 ({n} frames)")


if __name__ == "__main__":
    main()
