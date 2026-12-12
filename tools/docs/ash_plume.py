"""Figure of the ash-plume example (docs/guide/particles.md, examples/ash_plume):
the plume and its ash at the end of the run, where the ash landed by
diameter, and the impact velocity of the ash that fell out of the plume
downwind against its terminal velocity.

    python tools/docs/ash_plume.py [--compute --mallard build/src/mallard --runs DIR]

--compute runs examples/ash_plume/input.toml (256 x 96 cells, about 6 minutes on
two CPU threads) in DIR, unless DIR holds a run of the same input, and writes
ash_plume.json next to this script: the temperature of the last snapshot, its parcels, a sample of the parcels on the
floor (fixed seed) and the impact velocities of those landing more than 2
downwind of the vent, with their terminal velocities from
examples/ash_plume/check_ash_plume.py. Without it the figure
reads that file, so drawing it needs NumPy and Matplotlib only.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "ash_plume"
DATA = Path(__file__).resolve().parent / "ash_plume.json"
T0 = 1.0 / 1.4
FAR = 2.0
FLOOR_SAMPLE = 4000


def compute(mallard, runs):
    sys.path[:0] = [str(ROOT / "tools"), str(EXAMPLE)]
    from animate_ash_plume import frames
    from check_ash_plume import read_csv, setup, terminal_velocity

    run = Path(runs)
    same = (run / "input.toml").exists() and (run / "input.toml").read_bytes() == (EXAMPLE / "input.toml").read_bytes()
    if not (same and (run / "solut" / "plume.vtkhdf").exists()):
        run.mkdir(parents=True, exist_ok=True)
        shutil.copy(EXAMPLE / "input.toml", run / "input.toml")
        subprocess.run([str(Path(mallard).resolve()), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=run,
                       check=True, stdout=subprocess.DEVNULL)
    s = setup(run / "input.toml")
    *_, (t, bounds, grid, px, py, d) = frames(str(run / "solut" / "plume.vtkhdf"))
    floor = read_csv(run / "particle_crossings_floor.csv")
    pick = np.sort(np.random.default_rng(0).choice(floor["x"].size, min(FLOOR_SAMPLE, floor["x"].size), replace=False))
    far = floor["x"] - s["x_vent"] > FAR
    vt = [terminal_velocity(di, s["rho_p"], s["rho_floor"], s["mu"], s["g"]) for di in floor["D_P"][far]]
    out = {
        "t": t, "bounds": [float(b) for b in bounds], "x_vent": s["x_vent"],
        "T": np.round(grid, 4).tolist(),
        "particles": {"x": np.round(px, 4).tolist(), "y": np.round(py, 4).tolist(), "d": np.round(d, 7).tolist()},
        "floor": {"x": np.round(floor["x"][pick], 4).tolist(), "d": np.round(floor["D_P"][pick], 7).tolist(),
                  "count": int(floor["x"].size)},
        "far": {"d": np.round(floor["D_P"][far], 7).tolist(), "v": np.round(-floor["V_Y"][far], 6).tolist(),
                "vt": np.round(vt, 6).tolist()},
    }
    DATA.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {DATA.name} (t = {t:g}, {out['floor']['count']} parcels on the floor, "
          f"{int(far.sum())} beyond {FAR:g})")


def draw(P):
    data = json.loads(DATA.read_text())
    b = data["bounds"]
    dmin, dmax = 0.4, 3.4
    fig = plt.figure(figsize=(12.5, 6.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.42], height_ratios=[1.0, 1.0])
    ax = fig.add_subplot(grid[0, 0])
    im = ax.imshow(np.array(data["T"], dtype=float), origin="lower", extent=b, cmap="inferno", vmin=1.0, vmax=2.0,
                   interpolation="nearest")
    p = data["particles"]
    pd = np.array(p["d"]) * 1e3
    sc = ax.scatter(p["x"], p["y"], s=1.5 + 6 * ((pd - dmin) / (dmax - dmin)) ** 2, c=pd, cmap=P["cmap"],
                    vmin=dmin, vmax=dmax, linewidths=0, rasterized=True)
    ax.set_xlim(b[0], b[1])
    ax.set_ylim(b[2], b[3])
    ax.set_aspect("equal")
    ax.set_ylabel("y")
    ax.set_title(f"Temperature and the airborne ash, t = {data['t']:.0f}", fontsize=12, loc="left")
    cb = fig.colorbar(im, ax=ax, location="right", fraction=0.03, pad=0.01)
    cb.set_label("T / T₀")
    cb.outline.set_edgecolor(P["muted"])

    fl = data["floor"]
    ax2 = fig.add_subplot(grid[1, 0], sharex=ax)
    fd = np.array(fl["d"]) * 1e3
    ax2.scatter(fl["x"], fd, s=2, c=fd, cmap=P["cmap"], vmin=dmin, vmax=dmax, linewidths=0, rasterized=True)
    ax2.axvline(data["x_vent"], color=P["muted"], lw=1.0, ls=":")
    ax2.set_xlabel("x")
    ax2.set_ylabel("diameter (×10⁻³)")
    ax2.set_ylim(dmin * 0.9, dmax * 1.05)
    ax2.set_title(f"Where the ash landed (a sample of {len(fl['x'])} of {fl['count']} parcels on the ground)",
                  fontsize=12, loc="left")
    cb = fig.colorbar(sc, ax=ax2, location="right", fraction=0.03, pad=0.01)
    cb.set_label("diameter (×10⁻³)")
    cb.outline.set_edgecolor(P["muted"])

    far = data["far"]
    ax3 = fig.add_subplot(grid[:, 1])
    vt, v = np.array(far["vt"]), np.array(far["v"])
    hi = 1.1 * max(vt.max(), v.max())
    ax3.plot([0, hi], [0, hi], color=P["muted"], lw=1.2, ls="--")
    ax3.scatter(vt, v, s=5, c=np.array(far["d"]) * 1e3, cmap=P["cmap"], vmin=dmin, vmax=dmax, linewidths=0,
                rasterized=True)
    ax3.set_xlim(0, hi)
    ax3.set_ylim(0, hi)
    ax3.set_aspect("equal")
    ax3.set_xlabel("terminal velocity (Schiller–Naumann)")
    ax3.set_ylabel("downward velocity at impact")
    ratio = v / vt
    title = f"{v.size} parcels landing beyond x = {data['x_vent'] + FAR:g}:\nmedian ratio {np.median(ratio):.3f}"
    ax3.set_title(title, fontsize=12, loc="left")
    return fig


def figures():
    figstyle.save("ash_plume", draw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard", default=str(ROOT / "build" / "src" / "mallard"))
    ap.add_argument("--runs", default="ash_plume_runs")
    args = ap.parse_args()
    if args.compute:
        compute(args.mallard, args.runs)
    figures()


if __name__ == "__main__":
    main()
