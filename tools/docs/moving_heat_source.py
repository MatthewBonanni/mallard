"""Figure of examples/moving_heat_source (docs/guide/sources.md): a beam swept
along a line, written as an expression of x, y, and t, ignites stoichiometric
H2/air where and when it passes, and the flame it leaves runs on at Cantera's
laminar flame speed.

    python tools/docs/moving_heat_source.py [--compute --mallard build/src/mallard --runs DIR]

--compute runs the example as it is (2,257 cells, about 8 minutes on 2
threads) and writes moving_heat_source.json next to this script from its
snapshots and path probe, with the measurements of the example's
check_ignition.py; without it the figure reads that file, so drawing it needs
NumPy and Matplotlib only.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "moving_heat_source"
DATA = Path(__file__).resolve().parent / "moving_heat_source.json"
TIMES = [3e-5, 7e-5, 3e-4, 6e-4]


def compute(mallard, runs):
    run = Path(runs).resolve()
    run.mkdir(parents=True, exist_ok=True)
    text = (EXAMPLE / "input.toml").read_text()
    (run / "input.toml").write_text(re.sub(r'mechanism = "[^"]*"', f'mechanism = "{ROOT / "mechanisms" / "h2o2.yaml"}"',
                                           text))
    subprocess.run([mallard, "-i", "input.toml", "--kokkos-num-threads=2"], cwd=run, check=True,
                   stdout=subprocess.DEVNULL)
    extract(run)


def extract(run):
    sys.path[:0] = [str(EXAMPLE), str(ROOT / "tools")]
    import check_ignition
    from mallard import vtu

    measured = run / "check_ignition.json"
    subprocess.run([sys.executable, str(EXAMPLE / "check_ignition.py"), str(run), "--json", str(measured)], check=True)
    out = json.loads(measured.read_text())
    files = vtu.series(str(run / "solut"), "ignition_[0-9]*")
    snaps = [check_ignition.grid(f, ["T", "Y_H2"]) for f in files]
    out["snapshots"] = []
    for t_want in TIMES:
        t, xs, ys, g = min(snaps, key=lambda s: abs(s[0] - t_want))
        out["snapshots"].append(dict(t=float(t), T=[[round(float(v)) for v in row] for row in g["T"].T],
                                     Y_H2=[[float(f"{v:.3g}") for v in row] for row in g["Y_H2"].T]))
    out["x"], out["y"] = xs.tolist(), ys.tolist()
    DATA.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    print(f"wrote {DATA.name}")


def draw(P):
    d = json.loads(DATA.read_text())
    beam = d["path"]["beam"]
    xs, ys = np.array(d["x"]) * 1e3, np.array(d["y"]) * 1e3
    dx = xs[1] - xs[0]
    ext = (0, xs[-1] + dx / 2, 0, ys[-1] + dx / 2)
    y_u = max(max(row) for row in d["snapshots"][0]["Y_H2"])

    fig = plt.figure(figsize=(12, 7.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.05])
    axes = top.subplots(1, len(d["snapshots"]), sharey=True)
    for ax, s in zip(axes, d["snapshots"]):
        im = ax.imshow(np.array(s["T"]), origin="lower", extent=ext, cmap="inferno", vmin=300, vmax=2500,
                       interpolation="nearest")
        ax.contour(xs, ys, np.array(s["Y_H2"]), [0.5 * y_u], colors=[P["teal"]], linewidths=1.4)
        ax.axvline(beam["x0"] * 1e3, color=P["muted"], lw=0.9, ls=":")
        yc = (beam["y0"] + beam["v"] * s["t"]) * 1e3
        if yc - 2 * beam["r"] * 1e3 < ext[3]:
            ax.add_patch(plt.Circle((beam["x0"] * 1e3, yc), beam["r"] * 1e3, fill=False, ec=P["fg"], lw=1.4))
        ax.set_title(f"t = {1e3 * s['t']:.2f} ms", fontsize=12)
        ax.set_xlabel("x [mm]")
    axes[0].set_ylabel("y [mm]")
    bar = top.colorbar(im, ax=axes, location="right", fraction=0.02, pad=0.01)
    bar.set_label("T [K]")
    bar.outline.set_edgecolor(P["muted"])
    top.suptitle("Beam (circle) on its path (dotted), front Y_H2 = Y_H2,u / 2 (line)", fontsize=12)

    ax1, ax2 = bottom.subplots(1, 2)
    y = np.array(d["path"]["y"]) * 1e3
    t_ign = np.array(d["path"]["t_ignition"]) * 1e3
    t_pass = (y / 1e3 - beam["y0"]) / beam["v"] * 1e3
    reach = 2 * beam["r"] / beam["v"] * 1e3
    ax1.fill_between(y, t_pass - reach, t_pass + reach, color=P["faint"], lw=0, label="beam within 2 r of the point")
    ax1.plot(y, t_pass, color=P["muted"], lw=1.2, ls="--", label="beam center passes")
    ax1.plot(y, t_ign, "o", color=P["flame"], ms=4, label="Y_H2 falls to half (ignition)")
    ax1.set_xlabel("y along the path [mm]")
    ax1.set_ylabel("t [ms]")
    ax1.set_title("When: ignition along the path", fontsize=12)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)

    f = d["front"]
    t = np.array(f["t"]) * 1e3
    ax2.axvspan(d["t_settled"] * 1e3, t[-1], color=P["faint"], lw=0, zorder=0)
    ax2.axhline(d["s_l"], color=P["muted"], lw=1.2, ls="--", label=f"Cantera's S_L, {d['s_l']:.3f} m/s")
    ax2.plot(t, f["s_c"], color=P["flame"], marker="o", ms=3,
             label=f"consumption speed (mean over the shaded times {d['s_consumption']:.3f} m/s)")
    ax2.set_xlim(t[0], t[-1])
    ax2.set_ylim(0.8 * d["s_l"], 1.2 * d["s_l"])
    ax2.set_xlabel("t [ms]")
    ax2.set_ylabel("speed [m/s]")
    ax2.set_title("The flame on its own, after the beam has left", fontsize=12)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    return fig


def figures():
    figstyle.save("moving_heat_source", draw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard", default=str(ROOT / "build" / "src" / "mallard"))
    ap.add_argument("--runs", default="moving_heat_source_runs")
    ap.add_argument("--run", help="extract from this finished run of the example instead of running it")
    args = ap.parse_args()
    if args.run:
        extract(Path(args.run).resolve())
    elif args.compute:
        compute(args.mallard, args.runs)
    figures()


if __name__ == "__main__":
    main()
