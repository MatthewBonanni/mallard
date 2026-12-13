#!/usr/bin/env python3
"""Results of the tracers tutorial: pathlines, residence times and Lagrangian statistics.

    python plot_tracers.py RUN_DIR [--t-start 60] [--out DIR]

RUN_DIR holds a run of input.toml from the restart file of flow.toml, at
t = --t-start. Prints
- the Strouhal number from the lift's period (forces_cylinder.csv);
- the mean recirculation bubble's length and its strongest reverse flow, from
  the time-averaged axial velocity on the wake axis (probe_axis.csv);
- the residence time of the tracers seeded in the bubble, from the fraction
  still inside against time (particle_trajectories_bubble.csv) and from each
  tracer's own time in the bubble (the quantity T_BUBBLE), against the
  bubble's length over its velocity scales;
- how closely the tracers follow the gas in the refined wake (x < 12): the
  velocity of each upstream tracer from its positions (differences of
  particle_trajectories_upstream.csv) against the gas velocity at it, which
  the run evaluates on the reconstruction, and against the snapshots' cell
  values, interpolated to it here;
- the smoke's transit time from its ports to x = 8 (particle_crossings_x8.csv)
  and the Lagrangian statistics of the tracers in the near wake
  (particle_probe_wake.csv);
and writes the figures tracers_lines (streamlines, streaklines and
pathlines), tracers_residence and tracers_lagrangian.
"""
import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import matplotlib.pyplot as plt  # noqa: E402
import snapshots  # noqa: E402
from mallard import restart  # noqa: E402
from scipy.interpolate import LinearNDInterpolator  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402
from tutfig import check_legends, render  # noqa: E402

U, D = 0.2, 1.0
REF_ST = (0.164, 0.166)
BUBBLE_X1 = 1.9  # the region bubble of input.toml: 0 < x < 1.9, |y| < 0.5, outside the cylinder
N_POINTS = 9  # the upstream tracers of [particles] points; ids: these, the lattice's, then the smoke's
X_REFINED = 12.0  # the end of the mesh's refined wake box (h_wake of cylinder.geo)
WINDOW = (-2.0, 10.0, -2.2, 2.2)


def table(run, name):
    """A CSV file of the run as a structured array, without its comment lines (the run's provenance)."""
    with open(os.path.join(run, name)) as f:
        lines = [line.replace('"', "") for line in f if not line.startswith("#")]
    return np.genfromtxt(lines, delimiter=",", names=True, ndmin=1)


def upward_zeros(x, f):
    """Where f crosses zero upward, interpolated linearly."""
    i = np.where((f[:-1] < 0) & (f[1:] >= 0))[0]
    return x[i] - f[i] * (x[i + 1] - x[i]) / (f[i + 1] - f[i])


def in_bubble(x, y):
    return (x > 0) & (x < BUBBLE_X1) & (np.abs(y) < 0.5) & (np.hypot(x, y) > 0.5)


def by_id(d):
    """{id: rows of that id, in time order}."""
    d = d[np.lexsort((d["t"], d["id"]))]
    ids, first = np.unique(d["id"], return_index=True)
    return {int(i): d[a:b] for i, a, b in zip(ids, first, list(first[1:]) + [len(d)])}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run")
    ap.add_argument("--t-start", type=float, default=60.0)
    ap.add_argument("--out", help="output directory (default: docs/images/tutorials)")
    args = ap.parse_args()
    run, t0 = args.run, args.t_start

    forces = table(run, "forces_cylinder.csv")
    cl = (forces["F_Y_PRESSURE"] + forces["F_Y_VISCOUS"]) / (0.5 * U**2 * D)
    tc = upward_zeros(forces["t"], cl - cl.mean())
    st = (len(tc) - 1) / (tc[-1] - tc[0]) * D / U if len(tc) > 1 else np.nan
    period = D / (st * U)
    print(f"Strouhal number {st:.4f} (references {REF_ST[0]}-{REF_ST[1]}), shedding period {period:.1f}")

    axis = table(run, "probe_axis.csv")
    axis = axis[axis["t"] == axis["t"].max()]
    xa, ua = axis["x"], axis["MEAN_U_X"] / U
    ends = upward_zeros(xa, ua)
    x_end = ends[-1] if len(ends) else np.nan
    bubble_l = x_end - 0.5 * D
    u_rev = -ua.min()
    print(f"mean bubble: reverse flow on the axis to x = {x_end:.3f}, length L = {bubble_l:.3f} D behind the "
          f"cylinder; strongest mean reverse flow {u_rev:.3f} U")

    seeds = by_id(table(run, "particle_trajectories_bubble.csv"))
    n0 = len(seeds)
    tb = np.unique(np.concatenate([r["t"] for r in seeds.values()]))
    inside = np.zeros(len(tb))
    for r in seeds.values():
        inside[np.searchsorted(tb, r["t"])] += in_bubble(r["x"], r["y"])
    frac = np.concatenate([[1.0], inside / n0])
    ts = np.concatenate([[t0], tb]) - t0
    fit = (frac > 0.02) & (ts > 0.5 * period)
    decay = -np.polyfit(ts[fit], np.log(frac[fit]), 1)[0] if fit.sum() > 2 else np.nan
    t_res = np.trapezoid(frac, ts)
    t_tail = frac[-1] / decay if np.isfinite(decay) else 0.0  # the exponential tail after the run
    t_quantity = np.array([r["T_BUBBLE"][-1] for r in seeds.values()])
    print(f"seeded in the bubble: {n0} tracers, {frac[-1]:.1%} still inside after {ts[-1]:.0f}; time in the "
          f"bubble up to then: {t_res:.1f} from the fraction inside, {t_quantity.mean():.1f} from T_BUBBLE; "
          f"e-folding time of the tail {1 / decay:.1f}, so a mean residence time of {t_res + t_tail:.1f}")
    tau = t_res + t_tail
    print(f"against the bubble: tau U / L = {tau * U / bubble_l:.1f}, tau u_rev / L = "
          f"{tau * u_rev * U / bubble_l:.2f}, tau / period = {tau / period:.2f}")

    up = by_id(table(run, "particle_trajectories_upstream.csv"))
    err, err_far = [], []
    for r in up.values():
        e = np.hypot(np.gradient(r["x"], r["t"]) - r["U_X"], np.gradient(r["y"], r["t"]) - r["U_Y"])[1:-1]
        near = r["x"][1:-1] < X_REFINED
        err.append(e[near])
        err_far.append(e[~near])
    err, err_far = np.concatenate(err), np.concatenate(err_far)
    print(f"tracer velocity from its positions against the gas velocity at it, x < {X_REFINED:g}: max "
          f"{err.max() / U:.1e} U, rms {np.sqrt(np.mean(err**2)) / U:.1e} U over {len(err)} samples"
          + (f"; beyond, on the coarse triangles: max {err_far.max() / U:.1e} U" if len(err_far) else ""))

    series = snapshots.series(os.path.join(run, "solut", "tracers"))
    snap_t = np.asarray(series.times)
    _, centers = snapshots.cells(series.geometry(-1))
    tri = Delaunay(centers[:, :2])
    diffs, gas_at = [], []
    for s, t_s in enumerate(snap_t):
        ux = LinearNDInterpolator(tri, series.read("U_X", s))
        uy = LinearNDInterpolator(tri, series.read("U_Y", s))
        for r in up.values():
            j = np.where(np.abs(r["t"] - t_s) < 1e-9)[0]
            if len(j) and 0 < j[0] < len(r) - 1 and r["x"][j[0]] < X_REFINED:
                i = j[0]
                v = [np.gradient(r[c][i - 1:i + 2], r["t"][i - 1:i + 2])[1] for c in ("x", "y")]
                gas = [float(ux(r["x"][i], r["y"][i])), float(uy(r["x"][i], r["y"][i]))]
                diffs.append(np.hypot(v[0] - gas[0], v[1] - gas[1]))
                gas_at.append((int(r["id"][0]), t_s, *gas))
    diffs = np.array(diffs)
    if len(diffs):
        print(f"against the snapshots' cell values interpolated linearly to the tracer, x < {X_REFINED:g}: median "
              f"{np.median(diffs) / U:.1e} U, 95th percentile {np.percentile(diffs, 95) / U:.1e} U over "
              f"{len(diffs)} samples")

    cross = table(run, "particle_crossings_x8.csv")
    if len(cross):
        cross = cross[(cross["DIRECTION"] > 0) & (cross["id"] >= N_POINTS + n0)]
        cross = cross[np.unique(cross["id"], return_index=True)[1]]
    entrained = cross["T_BUBBLE"] > 0.5 if len(cross) else np.zeros(0, bool)
    # A transit time T is seen only for the smoke released in the run's first t_end - t0 - T: weighting by
    # its inverse gives the distribution over every tracer released
    t_end = forces["t"].max()
    weights = 1.0 / np.maximum(t_end - t0 - cross["AGE"], 1e-9) if len(cross) else np.zeros(0)
    weights /= max(weights.sum(), 1e-300)
    if len(cross):
        mean_t = np.sum(weights * cross["AGE"])
        print(f"smoke at x = 8: {len(cross)} tracers, mean transit time {mean_t:.1f} (8 D at U: {8 / U:.0f}, "
              f"so a mean speed of {8 / mean_t / U:.2f} U); {weights[entrained].sum():.0%} spent over 0.5 in "
              f"the bubble")
    wake = table(run, "particle_probe_wake.csv")
    late = wake["t"] >= t0 + (wake["t"].max() - t0) / 2
    print(f"tracers in the near wake (1 < x < 11, |y| < 3), second half of the run: {wake['COUNT'][late].mean():.0f} "
          f"on average, mean u {wake['MEAN_U_X'][late].mean() / U:.3f} U, standard deviations of u and v "
          f"{wake['STD_U_X'][late].mean() / U:.3f} U and {wake['STD_U_Y'][late].mean() / U:.3f} U")

    rs = restart.read(sorted(glob.glob(os.path.join(run, "solut", "end_*.restart")))[-1])
    pid = rs.arrays["PARTICLE_ID"].astype(np.int64)
    px = rs.arrays["PARTICLE_X"].reshape(len(pid), 2)
    age = rs.arrays["PARTICLE_Q_AGE"] if "PARTICLE_Q_AGE" in rs.arrays else np.full(len(pid), np.nan)
    smoke = pid >= N_POINTS + n0

    k_end = int(np.argmin(np.abs(snap_t - rs.t)))
    gx, gy = np.meshgrid(np.linspace(WINDOW[0], WINDOW[1], 361), np.linspace(WINDOW[2], WINDOW[3], 133))
    solid = np.hypot(gx, gy) < 0.5
    grid = {n: np.ma.masked_where(solid, LinearNDInterpolator(tri, series.read(f, k_end))(gx, gy))
            for n, f in (("u", "U_X"), ("v", "U_Y"), ("w", "VORTICITY"))}

    def frame(ax, th):
        ax.add_patch(plt.Circle((0, 0), 0.5, color=th["ink2"], zorder=5))
        ax.set_xlim(WINDOW[0], WINDOW[1])
        ax.set_ylim(WINDOW[2], WINDOW[3])
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_ylabel("y / D")

    def lines(th):
        fig, (a, b, c) = plt.subplots(3, 1, figsize=(9, 8.6), sharex=True, layout="constrained")
        a.pcolormesh(gx, gy, grid["w"], cmap="RdBu_r", vmin=-0.6, vmax=0.6, shading="auto", rasterized=True,
                     alpha=0.55)
        a.streamplot(gx, gy, grid["u"], grid["v"], color=th["ink"], density=1.6, linewidth=0.7, arrowsize=0.6)
        a.set_title(f"streamlines at t = {rs.t:.0f}, over the vorticity", fontsize=12)
        sc = b.scatter(px[smoke, 0], px[smoke, 1], c=age[smoke], s=0.8, cmap=th["cmap"], vmin=0,
                       vmax=rs.t - t0, rasterized=True, linewidths=0)
        b.set_title(f"streaklines: the smoke at t = {rs.t:.0f}, colored by its age", fontsize=12)
        for k, r in enumerate(up.values()):
            c.plot(r["x"], r["y"], color=th["series"][k % len(th["series"])], lw=1.1)
        c.set_title(f"pathlines of the nine upstream tracers, t = {t0:.0f} to {rs.t:.0f}", fontsize=12)
        c.set_xlabel("x / D")
        for ax in (a, b, c):
            frame(ax, th)
        fig.colorbar(sc, ax=[a, b, c], shrink=0.3, label="age", pad=0.01)
        return fig

    def residence(th):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
        a.plot(xa, ua, color=th["series"][0])
        a.axhline(0, color=th["ink2"], lw=0.8)
        a.axvline(x_end, color=th["ink2"], ls="--", lw=1)
        a.annotate(f"L = {bubble_l:.2f} D", (x_end, 0.5), xytext=(6, 0), textcoords="offset points",
                   color=th["ink"], va="center")
        a.set_xlabel("x / D on the wake axis")
        a.set_ylabel("time-averaged u / U")
        a.set_title("the mean bubble", fontsize=12)
        a.set_xlim(0.5, 6)
        probe = table(run, "particle_probe_bubble.csv")
        b.plot(probe["t"] - t0, probe["COUNT"] / n0, color=th["series"][1], lw=1.0, label="every tracer (probe)")
        b.plot(ts, frac, color=th["series"][0], label="the seeds")
        if np.isfinite(decay):
            b.plot(ts[fit], frac[fit][0] * np.exp(-decay * (ts[fit] - ts[fit][0])), color=th["ink"], ls=":",
                   label=f"exponential, e-folding {1 / decay:.0f}")
        b.set_yscale("log")
        b.set_ylim(3e-3, 20)
        b.set_xlabel(f"t - {t0:.0f}")
        b.set_ylabel(f"tracers in the bubble / {n0}")
        b.set_title("washout of the bubble", fontsize=12)
        b.legend(loc="lower left", fontsize=10)
        c.hist(t_quantity, bins=30, color=th["series"][2])
        c.axvline(t_quantity.mean(), color=th["ink"], ls="--", lw=1)
        c.annotate(f"mean {t_quantity.mean():.0f}", (t_quantity.mean(), 0.92), xycoords=("data", "axes fraction"),
                   xytext=(6, 0), textcoords="offset points", color=th["ink"])
        c.set_xlabel("time in the bubble, T_BUBBLE")
        c.set_ylabel("seeds")
        c.set_title("residence times of the seeds", fontsize=12)
        check_legends(fig)
        return fig

    track = up[min(up, key=lambda i: abs(up[i]["y"][0] - 0.15))]
    marks = np.array([m[1:] for m in gas_at if m[0] == int(track["id"][0])]).reshape(-1, 3)

    def lagrangian(th):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 3.9), layout="constrained")
        if len(cross):
            bins = np.linspace(cross["AGE"].min(), np.percentile(cross["AGE"], 99.5), 40)
            a.hist([cross["AGE"][~entrained], cross["AGE"][entrained]], bins=bins, stacked=True,
                   weights=[weights[~entrained], weights[entrained]], color=th["series"][:2],
                   label=["passed by the bubble", "spent > 0.5 in it"])
            a.legend(loc="upper right", fontsize=10)
        a.set_xlabel("transit time, ports to x = 8")
        a.set_ylabel("share of the smoke")
        a.set_title("transit times", fontsize=12)
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi * 1.3)
        b.plot(wake["t"], wake["MEAN_U_X"] / U, color=th["series"][0], label="mean u")
        b.fill_between(wake["t"], (wake["MEAN_U_X"] - wake["STD_U_X"]) / U, (wake["MEAN_U_X"] + wake["STD_U_X"]) / U,
                       color=th["series"][0], alpha=0.25, lw=0, label="± its standard deviation")
        b.plot(wake["t"], wake["STD_U_Y"] / U, color=th["series"][1], label="standard deviation of v")
        b.set_xlabel("t")
        b.set_ylabel("velocity / U")
        b.set_title("tracers in the near wake (probe)", fontsize=12)
        b.set_ylim(0, 1.6)
        b.legend(loc="upper left", fontsize=10, ncol=2)
        vy = np.gradient(track["y"], track["t"])
        c.plot(track["t"], track["U_Y"] / U, color=th["series"][0], label="gas at the tracer")
        c.plot(track["t"][::12], vy[::12] / U, "o", ms=3.5, mfc="none", color=th["series"][1],
               label="dy/dt of its path")
        c.plot(marks[:, 0], marks[:, 2] / U, "D", ms=4, color=th["series"][3], label="snapshot, interpolated")
        c.set_xlabel("t")
        c.set_ylabel("v / U")
        c.set_title("a tracer follows the gas", fontsize=12)
        stop = track["t"][np.argmax(track["x"] > X_REFINED)] if (track["x"] > X_REFINED).any() else track["t"][-1]
        c.set_xlim(t0, stop)
        lo, hi = c.get_ylim()
        c.set_ylim(lo, hi + 0.6 * (hi - lo))
        c.legend(loc="upper left", fontsize=10, ncol=2)
        check_legends(fig)
        return fig

    render(lines, args.out, "tracers_lines")
    render(residence, args.out, "tracers_residence")
    render(lagrangian, args.out, "tracers_lagrangian")


if __name__ == "__main__":
    main()
