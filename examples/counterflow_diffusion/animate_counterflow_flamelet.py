#!/usr/bin/env python3
"""Animate the flamelet counterflow flame walking up its S-curve to extinction.

    animate_counterflow_flamelet.py RUN_DIR TABLE.h5 SCURVE.npz OUTPUT_BASE [--fps 24] [--width 1920]

RUN_DIR holds the run's symmetry-plane series (solut/plane_*.vtp, the state
the boundary condition sets on each face of the plane z = 0). Left: the
temperature on that plane, each face flat in its own value. Right: the S-curve
of the table's flamelets (SCURVE.npz from chemtab: chi_st, branch and peak
temperature of every flamelet: burning, unstable and extinguished branches)
with the run's state on the stagnation line, the row of faces next to the axis
y = 0: its peak temperature against its scalar dissipation rate at the
stoichiometric mixture fraction, chi_st = 2 D |dZ/dx|^2, D = kappa / (rho c_p)
with kappa and c_p looked up in the table at each face's Z and Lambda (C_NORM).
Writes OUTPUT_BASE.mp4, OUTPUT_BASE_poster.png, OUTPUT_BASE_frames/,
OUTPUT_BASE_history.csv and OUTPUT_BASE_scurve-{light,dark}.svg.
"""
import argparse
import glob
import os
import re

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from vtk.util.numpy_support import vtk_to_numpy  # noqa: E402
import vtk  # noqa: E402

BG, FG, MUTED = "#0d1117", "#e6edf3", "#8b949e"
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "mathtext.fontset": "cm",
                     "text.color": FG, "axes.labelcolor": FG, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "xtick.labelcolor": FG, "ytick.labelcolor": FG, "font.size": 15,
                     "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "path"})
Z_ST = 0.5561  # H2/N2 1:3 against air, Bilger


def read(path):
    r = vtk.vtkXMLPolyDataReader()
    r.SetFileName(path)
    r.Update()
    d = r.GetOutput()
    pts = vtk_to_numpy(d.GetPoints().GetData())
    conn = vtk_to_numpy(d.GetPolys().GetConnectivityArray())
    off = vtk_to_numpy(d.GetPolys().GetOffsetsArray())
    polys = [pts[conn[off[i]:off[i + 1]], :2] for i in range(len(off) - 1)]
    cd = d.GetCellData()
    cells = {cd.GetArrayName(k): vtk_to_numpy(cd.GetArray(k)) for k in range(cd.GetNumberOfArrays())}
    t = float(vtk_to_numpy(d.GetFieldData().GetArray("TIME"))[0])
    return polys, cells, t


class Table:
    def __init__(self, path):
        with h5py.File(path) as f:
            ax = [f["axes"][n][()] for n in ("Z", "SZ", "LAMBDA")]
            self.f = {n: RegularGridInterpolator((ax[0], ax[2]), f["fields"][n][()][:, 0, :], bounds_error=False,
                                                 fill_value=None) for n in ("KAPPA", "CP")}

    def diffusivity(self, Z, lam, rho):
        q = np.c_[Z, lam]
        return self.f["KAPPA"](q) / (rho * self.f["CP"](q))


def stagnation_line(polys, cells, table):
    """Faces next to the axis, ordered in x; chi_st and the peak temperature there."""
    cy = np.array([p[:, 1].mean() for p in polys])
    cx = np.array([p[:, 0].mean() for p in polys])
    row = np.where(np.isclose(cy, cy.min(), rtol=0, atol=1e-9))[0]
    row = row[np.argsort(cx[row])]
    x, Z, T = cx[row], cells["MIXTURE_FRACTION"][row], cells["T"][row]
    D = table.diffusivity(Z, cells["C_NORM"][row], cells["RHO"][row])
    dZ = np.gradient(Z, x)
    chi = 2 * D * dZ ** 2
    k = np.where((Z[:-1] - Z_ST) * (Z[1:] - Z_ST) <= 0)[0]
    if len(k) == 0:
        return np.nan, T.max()
    i = k[0]
    w = (Z_ST - Z[i]) / (Z[i + 1] - Z[i])
    return (1 - w) * chi[i] + w * chi[i + 1], T.max()


def scurve_svgs(base, sc, hist, names, styles):
    """The S-curve with the run's whole path, light and dark SVG."""
    ext = sc["ext"]
    for theme, fg, muted, line in (("light", "#1f1a1d", "#6b6166", "#d9730d"), ("dark", "#ece4e7", "#a99ea3", "#f2a04d")):
        with plt.rc_context({"text.color": fg, "axes.labelcolor": fg, "axes.edgecolor": muted, "xtick.color": muted,
                             "ytick.color": muted, "xtick.labelcolor": fg, "ytick.labelcolor": fg, "font.size": 12}):
            fig, ax = plt.subplots(figsize=(7.5, 4.6))
            fig.patch.set_alpha(0)
            ax.set_facecolor("none")
            for b in (0, 1, 2):
                m = sc["branch"] == b
                o = np.argsort(sc["chi"][m]) if b != 1 else slice(None)
                ax.plot(sc["chi"][m][o], sc["Tmax"][m][o], styles[b], color=muted, lw=1.8,
                        label=f"table: {names[b]} branch")
            ax.plot(*ext, "x", color=fg, ms=9, mew=1.8,
                    label=f"table: extinction, {ext[0]:.0f} 1/s, {ext[1]:.0f} K")
            ax.plot(hist[:, 1], hist[:, 2], "-", color=line, lw=2.0, label="Mallard, stagnation line")
            ax.set_xscale("log")
            ax.set_xlim(20, 3000)
            ax.set_ylim(250, 1500)
            ax.set_xlabel(r"$\chi_{st}$ [1/s]")
            ax.set_ylabel(r"$T_{max}$ [K]")
            ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), frameon=False, fontsize=10)
            fig.savefig(f"{base}_scurve-{theme}.svg", bbox_inches="tight", transparent=True)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("table")
    ap.add_argument("scurve")
    ap.add_argument("output_base")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--width", type=int, default=1920)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.run_dir, "solut", "plane_*.vtp")),
                   key=lambda p: int(re.search(r"_(\d+)\.vtp$", p).group(1)))
    table = Table(a.table)
    sc = np.load(a.scurve)
    hist = []
    for f in files:
        polys, cells, t = read(f)
        chi, tmax = stagnation_line(polys, cells, table)
        hist.append((t, chi, tmax))
    hist = np.array(hist)
    np.savetxt(a.output_base + "_history.csv", hist, delimiter=",", header="t,chi_st,T_max", comments="")
    burning = np.where(hist[:, 2] > 1100.0)[0]
    poster = int(burning[np.argmax(hist[burning, 1])]) if len(burning) else len(files) - 1  # nearest extinction
    frames = a.output_base + "_frames"
    os.makedirs(frames, exist_ok=True)
    names = {0: "burning", 1: "unstable", 2: "extinguished"}
    styles = {0: "-", 1: "--", 2: ":"}
    for n, f in enumerate(files):
        polys, cells, t = read(f)
        fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
        axf = fig.add_axes([0.04, 0.12, 0.42, 0.76])
        axs = fig.add_axes([0.56, 0.14, 0.40, 0.70])
        for ax in (axf, axs):
            ax.set_facecolor(BG)
        mm = [p * 1e3 for p in polys]
        pc = PolyCollection(mm, array=cells["T"], cmap="inferno", edgecolors="none", antialiased=False)
        pc.set_clim(300, 1500)
        axf.add_collection(pc)
        axf.set_xlim(0, 10)
        axf.set_ylim(0, 7.5)
        axf.set_aspect("equal")
        axf.set_xlabel("x [mm] (fuel nozzle at 0, air nozzle at 10)")
        axf.set_ylabel("y [mm]")
        cb = fig.colorbar(pc, ax=axf, orientation="horizontal", fraction=0.05, pad=0.13)
        cb.set_label("T [K]")
        for b in (0, 1, 2):
            m = sc["branch"] == b
            o = np.argsort(sc["chi"][m]) if b != 1 else slice(None)
            axs.plot(sc["chi"][m][o], sc["Tmax"][m][o], styles[b], color=MUTED, lw=2, label=f"{names[b]} branch")
        axs.plot(hist[: n + 1, 1], hist[: n + 1, 2], "-", color="#f2a04d", lw=2.2, label="Mallard, stagnation line")
        axs.plot(hist[n, 1], hist[n, 2], "o", color="#f2a04d", ms=11)
        axs.set_xscale("log")
        axs.set_xlim(20, 3000)
        axs.set_ylim(250, 1600)
        axs.set_xlabel(r"$\chi_{st}$ [1/s]")
        axs.set_ylabel(r"$T_{max}$ [K]")
        axs.legend(loc="upper right", frameon=False)
        uo = 2.0 * (1.0 if t < 3e-3 else np.exp((t - 3e-3) / 0.015))
        fig.text(0.04, 0.93, "Counterflow H$_2$/N$_2$ flame with an FPV flamelet table", fontsize=24, color=FG)
        fig.text(0.56, 0.88, f"t = {t * 1e3:5.2f} ms    air jet {uo:4.2f} m/s", fontsize=17, color=FG)
        fig.savefig(os.path.join(frames, f"frame_{n:05d}.png"), facecolor=BG)
        if n == poster:
            fig.savefig(a.output_base + "_poster.png", facecolor=BG)
        plt.close(fig)
    scurve_svgs(a.output_base, sc, hist, names, styles)
    import imageio_ffmpeg
    import subprocess
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                    os.path.join(frames, "frame_%05d.png"), "-vf", f"scale={a.width}:-2:flags=lanczos",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                    a.output_base + ".mp4"], check=True)
    print(f"wrote {a.output_base}.mp4 from {len(files)} snapshots")


if __name__ == "__main__":
    main()
