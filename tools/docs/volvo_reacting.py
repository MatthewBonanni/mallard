"""Figures of the reacting Volvo bluff-body LES (docs/design/les.md, section 8.3):
mean and RMS axial velocity at the five LDA stations and on the centerline, and
the mean temperature at the three CARS stations, against the experiment of
Sjunnesson et al. (examples/volvo_bluff_body/reference).

    python tools/docs/volvo_reacting.py [--from-npz PROFILES.npz]

--from-npz writes volvo_reacting.json next to this script from the output of
`examples/volvo_bluff_body/volvo.py profiles STATS --u-bulk 17.3 --temperature`
(the span- and time-averaged statistics of examples/volvo_bluff_body/reacting.toml);
without it the figures read that file, so drawing them needs NumPy and
Matplotlib only.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import figstyle

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "volvo_reacting.json"
REF = ROOT / "examples" / "volvo_bluff_body" / "reference"
STATIONS = [0.375, 0.95, 1.53, 3.75, 9.4]
T_STATIONS = [3.75, 8.75, 13.75]
MATH = {"mathtext.fontset": "cm"}


def from_npz(path):
    d = np.load(path)
    keys = list(d["keys"])
    out = {"y": d["y"].tolist(), "x": d["x"].tolist(), "L_r": float(d["L_r"])}
    for s in STATIONS + T_STATIONS:
        prof = d[f"x{s}"]
        out[f"x{s}"] = {k: np.round(prof[:, keys.index(k)], 5).tolist() for k in ("U_mean", "U_rms", "T_mean")}
    cl = d["centerline"]
    out["centerline"] = {k: np.round(cl[:, keys.index(k)], 5).tolist() for k in ("U_mean", "U_rms", "V_rms", "T_mean")}
    DATA.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {DATA}")


def reference(name):
    rows = [r for r in csv.reader(line for line in open(REF / name) if not line.startswith("#"))]
    head, rows = rows[0], rows[1:]
    out = {}
    for r in rows:
        d = dict(zip(head, r))
        key = (d["quantity"], float(d["x_over_D"])) if "y_over_D" in d else d["quantity"]
        point = (float(d["y_over_D"]), float(d["value"])) if "y_over_D" in d else (float(d["x_over_D"]), float(d["value"]))
        out.setdefault(key, []).append(point)
    return {k: np.array(sorted(v)) for k, v in out.items()}


def errors(d, exp):
    """Mean |LES - experiment| over the experiment's points of each station, in units of U_b."""
    y = np.array(d["y"])
    res = {}
    for q in ("U_mean", "U_rms"):
        res[q] = [float(np.nanmean(np.abs(np.interp(exp[(q, s)][:, 0], y, d[f"x{s}"][q]) - exp[(q, s)][:, 1])))
                  for s in STATIONS]
    return res


def velocity_figure(P, d):
    import matplotlib.pyplot as plt
    exp = reference("reacting_profiles.csv")
    expc = reference("reacting_centerline.csv")
    y = np.array(d["y"])
    fig, axes = plt.subplots(2, 6, figsize=(15.5, 7.4), gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 1.7]})
    for row, (q, xlabel, lim) in enumerate([("U_mean", r"$\overline{u}/U_b$", (-0.6, 2.2)),
                                             ("U_rms", r"$u'/U_b$", (0.0, 0.6))]):
        for k, s in enumerate(STATIONS):
            ax = axes[row, k]
            pts = exp[(q, s)]
            ax.plot(pts[:, 1], pts[:, 0], "o", ms=4, mfc="none", mec=P["fg"], mew=1.0, label="experiment")
            ax.plot(d[f"x{s}"][q], y, color=P["flame"], label="LES")
            ax.set_xlim(*lim)
            ax.set_ylim(-1.5, 1.5)
            ax.set_xlabel(xlabel)
            if row == 0:
                ax.set_title(rf"$x/D = {s}$")
            if k == 0:
                ax.set_ylabel(r"$y/D$")
            else:
                ax.set_yticklabels([])
        ax = axes[row, 5]
        x = np.array(d["x"])
        if q == "U_mean":
            e = expc["U_mean"]
            ax.plot(e[:, 0], e[:, 1], "o", ms=4, mfc="none", mec=P["fg"], mew=1.0, label="experiment")
            ax.plot(x, d["centerline"]["U_mean"], color=P["flame"], label="LES")
            ax.axhline(0.0, color=P["muted"], lw=0.8)
            ax.set_ylabel(r"$\overline{u}/U_b$ on $y = 0$")
            ax.legend(loc="lower right")
        else:
            e = expc["fluct_sqrt_Urms2_plus_Vrms2"]
            ax.plot(e[:, 0], e[:, 1], "o", ms=4, mfc="none", mec=P["fg"], mew=1.0)
            ax.plot(x, np.hypot(d["centerline"]["U_rms"], d["centerline"]["V_rms"]), color=P["flame"])
            ax.set_ylabel(r"$\sqrt{u'^2 + v'^2}/U_b$ on $y = 0$")
        ax.set_xlim(0, 12)
        ax.set_xlabel(r"$x/D$")
    fig.tight_layout(w_pad=0.6)
    return fig


def temperature_figure(P, d):
    import matplotlib.pyplot as plt
    exp = reference("reacting_temperature.csv")
    y = np.array(d["y"])
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 4.2), sharey=True)
    for ax, s in zip(axes, T_STATIONS):
        pts = exp[("T_mean", s)]
        ax.plot(pts[:, 1], pts[:, 0], "o", ms=4, mfc="none", mec=P["fg"], mew=1.0, label="experiment (CARS)")
        ax.plot(d[f"x{s}"]["T_mean"], y, color=P["flame"], label="LES")
        ax.set_title(rf"$x/D = {s}$")
        ax.set_xlabel(r"$\overline{T}$ (K)")
        ax.set_xlim(200, 2000)
        ax.set_ylim(-1.5, 1.5)
    axes[0].set_ylabel(r"$y/D$")
    axes[0].legend(loc="lower left", fontsize=11)
    fig.tight_layout()
    return fig


def figures():
    d = json.loads(DATA.read_text())
    err = errors(d, reference("reacting_profiles.csv"))
    print("L_r/D", round(d["L_r"], 3), {q: [round(v, 3) for v in e] for q, e in err.items()})
    figstyle.save("volvo_reacting_velocity", lambda P: velocity_figure(P, d), rc=MATH)
    figstyle.save("volvo_reacting_temperature", lambda P: temperature_figure(P, d), rc=MATH)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-npz")
    a = ap.parse_args()
    if a.from_npz:
        from_npz(a.from_npz)
    figures()


if __name__ == "__main__":
    sys.exit(main())
