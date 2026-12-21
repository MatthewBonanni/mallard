"""Figure of the validation of droplets of several components, in the particles page of the
user guide (docs/images/guide/multicomponent_droplet-{light,dark}.svg).

    python tools/docs/multicomponent_droplet.py --test build/test/mallard-test2d

A droplet of 75 % n-heptane and 25 % n-decane held in a stream of hot air: the curves and
the measurements of Bouaziz et al. (2001) are those of
MulticomponentDropletTest.HeptaneDecaneDropletFollowsTheMeasurementsOfBouazizEtAl, run
here from a build with CoolProp (seconds).
"""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import figstyle

TEST = "MulticomponentDropletTest.HeptaneDecaneDropletFollowsTheMeasurementsOfBouazizEtAl"
WET_BULB = 337.2  # K, of n-decane in air at 348 K: the heat and mass balance of its film with Cantera's properties


def curves(test):
    """(t, d^2, heptane fraction, T) of the model and (t, r^2 in cm^2, T) measured."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "curve.csv"
        subprocess.run([str(Path(test).resolve()), f"--gtest_filter={TEST}", "--kokkos-num-threads=1"], check=True,
                       env=dict(os.environ, MALLARD_DROPLET_CURVE=str(path)), stdout=subprocess.DEVNULL)
        if not path.exists():
            raise SystemExit(f"{test} skipped {TEST}: use a double-precision build with CoolProp")
        model, measured = path.read_text().split("measured\n")
    rows = lambda text: np.array([[float(x) for x in line.split(",")] for line in text.split()]).T  # noqa: E731
    return rows(model.split("\n", 1)[1]), rows(measured)


def draw(P, model, measured):
    t, d2, heptane, T = model
    t_m, r2_m, T_m = measured
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.7), gridspec_kw=dict(wspace=0.36))
    a, b, c = axes
    a.plot(t, d2 / d2[0], color=P["blue"], label="Mallard")
    a.plot(t_m, r2_m / 0.054 ** 2, "o", color=P["flame"], ms=5, mfc="none", label="measured")
    a.set_ylabel(r"$(d / d_0)^2$")
    a.set_ylim(0, 1.05)
    a.legend(fontsize=10, loc="upper right")
    b.plot(t, T, color=P["blue"])
    b.plot(t_m, T_m, "o", color=P["flame"], ms=5, mfc="none")
    b.axhline(WET_BULB, color=P["muted"], lw=0.9, ls=":")
    b.text(0.3, WET_BULB + 0.8, "wet bulb of n-decane", color=P["muted"], fontsize=10, ha="left", va="bottom")
    b.set_ylabel("droplet temperature (K)")
    b.set_ylim(290, 343)
    c.plot(t, heptane, color=P["blue"])
    c.set_ylabel("n-heptane mass fraction, liquid")
    c.set_ylim(0, 0.8)
    for ax in axes:
        ax.set_xlabel("t (s)")
        ax.set_xlim(0, 16)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test", required=True, help="2D test executable of a build with CoolProp")
    args = ap.parse_args()
    model, measured = curves(args.test)
    figstyle.save("multicomponent_droplet", lambda P: draw(P, model, measured))


if __name__ == "__main__":
    main()
