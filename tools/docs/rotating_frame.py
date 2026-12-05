"""Figures of the rotating reference frame ([frame], docs/guide/sources.md#rotating-frame):

- rotating_frame_rest: gas of uniform density at rest in a frame rotating about an
  axis oblique to the box (3D) or a point off its center (2D), with the pressure
  p = 1 + rho |Omega x r|^2 / 2 that balances the centrifugal force, between walls
  and symmetry planes: the largest velocity after 30 steps against the mesh, TENO5
  (round-off) and MUSCL (truncation error);
- rotating_frame_couette: the circular Couette flow of examples/taylor_couette_rotating
  solved in the frame of the inner cylinder (input.toml) and in the laboratory frame
  (inertial.toml), the azimuthal velocity in the laboratory frame against the exact
  u_theta = A r + B / r, and the errors of both.

    python tools/docs/rotating_frame.py [--compute --mallard build/src/mallard --mallard3d build-3d/src/mallard]

--compute runs the cases (a few minutes on 2 threads) and writes rotating_frame.json
next to this script; without it the figures read that file, so drawing them needs
NumPy and Matplotlib only.
"""
import argparse
import csv
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "rotating_frame.json"
EXAMPLE = ROOT / "examples" / "taylor_couette_rotating"
REST_MESHES = {2: (8, 16, 32), 3: (4, 8, 16)}
SCHEMES = {"TENO5": 'type = "TENO"\norder = 5\n', "MUSCL": 'type = "MUSCL"\n'}
FRAMES = {2: ([0.0, 0.0, 1.5], [0.37, 0.58]), 3: ([0.6, -0.8, 1.2], [0.37, 0.58, 0.44])}
OMEGA, R1, R2 = 0.1, 1.0, 2.0


def rows(path):
    return list(csv.DictReader(line for line in open(path) if not line.startswith("#")))


def rest_input(dim, n, scheme):
    w, x0 = FRAMES[dim]
    r = [f"(x - {x0[0]!r})", f"(y - {x0[1]!r})"] + ([f"(z - {x0[2]!r})"] if dim == 3 else [])
    w2 = sum(c * c for c in w)
    wr = " + ".join(f"{w[i]!r} * {r[i]}" for i in range(dim))
    phi = f"0.5 * ({w2!r} * ({' + '.join(f'{c}^2' for c in r)}) - ({wr})^2)"
    zeros = ", ".join(['"0.0"'] * dim)
    zones = [("left", "symmetry"), ("right", "wall_adiabatic"), ("top", "symmetry"), ("bottom", "wall_adiabatic")]
    if dim == 3:
        zones += [("back", "symmetry"), ("front", "wall_adiabatic")]
    region = ('type = "box"\ncenter = [0.5, 0.5, 0.5]\nsize = [1.0, 1.0, 1.0]' if dim == 3
              else 'type = "rectangle"\ncenter = [0.5, 0.5]\nsize = [1.0, 1.0]')
    fields = ", ".join(f'"U_{c}"' for c in "XYZ"[:dim])
    text = (f"[run]\nn_steps = 30\ncfl = 0.4\n[mesh]\ntype = \"cartesian\"\nNx = {n}\nNy = {n}\nLx = 1.0\nLy = 1.0\n"
            + (f"Nz = {n}\nLz = 1.0\n" if dim == 3 else "")
            + f"[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = [{zeros}]\np = \"1.0 + {phi}\"\n"
            + "".join(f"[[boundaries]]\nname = \"{z}\"\ntype = \"{t}\"\n" for z, t in zones)
            + "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
            + f"[numerics.face_reconstruction]\n{SCHEMES[scheme]}"
            + "[physics]\ntype = \"euler\"\nunits = \"nondimensional\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
            + "[output]\ncheck_interval = 1000\n"
            + f"[[probes]]\nname = \"all\"\nregion = {{{region.replace(chr(10), ', ')}}}\nfields = [{fields}]\n"
            + "reductions = [\"min\", \"max\"]\ninterval = 30\n"
            + "[frame]\n"
            + (f"angular_velocity = {w[2]!r}\n" if dim == 2 else f"angular_velocity = {w!r}\n")
            + f"origin = {x0!r}\n")
    return text


def largest_velocity(path, dim):
    last = rows(path)[-1]
    return max(abs(float(v)) for k, v in last.items() if k.startswith(("MIN_U_", "MAX_U_")))


def run(mallard, work, name="input.toml", threads=2):
    subprocess.run([str(Path(mallard).resolve()), "-i", name, f"--kokkos-num-threads={threads}"], cwd=work, check=True,
                   stdout=subprocess.DEVNULL)


def exact(r):
    A = -OMEGA * R1**2 / (R2**2 - R1**2)
    B = OMEGA * R1**2 * R2**2 / (R2**2 - R1**2)
    return A * r + B / r


def couette(mallard, work):
    for f in ("input.toml", "inertial.toml"):
        shutil.copy(EXAMPLE / f, work / f)
        run(mallard, work, f)
    out = {}
    for frame, w in (("rotating", OMEGA), ("inertial", 0.0)):
        data = rows(work / f"probe_{frame}.csv")
        t_end = max(float(d["t"]) for d in data)
        data = [d for d in data if float(d["t"]) == t_end]
        r, u = [], []
        for d in data:
            x, y = float(d["x"]), float(d["y"])
            rad = math.hypot(x, y)
            # absolute velocity u + Omega z x r, azimuthal component
            ux, uy = float(d["U_X"]) - w * y, float(d["U_Y"]) + w * x
            r.append(rad)
            u.append((-y * ux + x * uy) / rad)
        out[frame] = dict(r=r, u_theta=u, t=t_end)
    return out


def compute(mallard, mallard3d):
    rest = []
    with tempfile.TemporaryDirectory() as tmp:
        for dim, binary in ((2, mallard), (3, mallard3d)):
            if not binary:
                continue
            for scheme in SCHEMES:
                speeds = []
                for n in REST_MESHES[dim]:
                    work = Path(tmp) / f"rest{dim}_{scheme}_{n}"
                    work.mkdir()
                    (work / "input.toml").write_text(rest_input(dim, n, scheme))
                    run(binary, work)
                    speeds.append(largest_velocity(work / "probe_all_reductions.csv", dim))
                    print(f"{dim}D {scheme} {n}: {speeds[-1]:.3e}")
                rest.append(dict(dim=dim, scheme=scheme, n=list(REST_MESHES[dim]), speed=speeds))
        work = Path(tmp) / "couette"
        work.mkdir()
        tc = couette(mallard, work)
    for frame, d in tc.items():
        e = max(abs(u - exact(r)) for r, u in zip(d["r"], d["u_theta"]))
        print(f"Couette, {frame} frame: largest error {e:.3e} of Omega R1 = {OMEGA * R1}")
    DATA.write_text(json.dumps(dict(rest=rest, couette=tc, omega=OMEGA, r1=R1, r2=R2), indent=1) + "\n")


def setup():
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["svg.fonttype"] = "path"


def draw_rest(P, d):
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw=dict(wspace=0.3))
    color = {"TENO5": P["teal"], "MUSCL": P["flame"]}
    for ax, dim in zip(axes, (2, 3)):
        for s in (s for s in d["rest"] if s["dim"] == dim):
            n = np.array(s["n"], float)
            v = np.array(s["speed"])
            ax.loglog(n, v, "o-" if s["scheme"] == "TENO5" else "s--", color=color[s["scheme"]], label=s["scheme"])
            if s["scheme"] == "MUSCL":
                rate = math.log(v[-2] / v[-1]) / math.log(n[-1] / n[-2])
                figstyle.label(ax, n[-1] * 1.1, v[-1], f"order {rate:.1f}", P, color=color["MUSCL"], size=12, ha="left")
        ax.set_xticks(REST_MESHES[dim])
        ax.set_xticklabels([str(n) for n in REST_MESHES[dim]])
        ax.minorticks_off()
        ax.set_xlim(REST_MESHES[dim][0] * 0.8, REST_MESHES[dim][-1] * 1.9)
        ax.set_ylim(1e-17, 1e-1)
        ax.set_xlabel(f"cells per side ({'quadrilaterals' if dim == 2 else 'hexahedra'})")
        ax.set_title(f"{dim}D", fontsize=13)
        ax.legend(loc="center right")
    axes[0].set_ylabel(r"largest velocity $\max\,|u_i|$ after 30 steps")
    return fig


def draw_couette(P, d):
    setup()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw=dict(wspace=0.32))
    r = np.linspace(d["r1"], d["r2"], 200)
    ax.plot(r, exact(r), color=P["muted"], lw=2.4, label=r"exact, $u_\theta = Ar + B/r$")
    style = {"rotating": dict(marker="o", color=P["teal"], label="frame of the inner cylinder"),
             "inertial": dict(marker="x", color=P["flame"], label="laboratory frame")}
    for frame, c in d["couette"].items():
        rr, u = np.array(c["r"]), np.array(c["u_theta"])
        ax.plot(rr[::3], u[::3], ls="none", ms=5.5, mfc="none", **style[frame])
        bx.semilogy(rr, np.abs(u - exact(rr)) / (d["omega"] * d["r1"]), color=style[frame]["color"],
                    ls="-" if frame == "rotating" else "--", label=style[frame]["label"])
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$u_\theta$ in the laboratory frame")
    ax.legend(loc="upper right")
    bx.set_xlabel(r"$r$")
    bx.set_ylabel(r"$|u_\theta - u_\theta^{\mathrm{exact}}| \,/\, \Omega R_1$")
    bx.legend(loc="upper center")
    return fig


def figures():
    d = json.loads(DATA.read_text())
    figstyle.save("rotating_frame_couette", lambda P: draw_couette(P, d))
    figstyle.save("rotating_frame_rest", lambda P: draw_rest(P, d))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--compute", action="store_true")
    ap.add_argument("--mallard", help="2D Mallard executable")
    ap.add_argument("--mallard3d", help="3D Mallard executable")
    args = ap.parse_args()
    if args.compute:
        if not args.mallard:
            ap.error("--compute needs --mallard")
        compute(args.mallard, args.mallard3d)
    figures()


if __name__ == "__main__":
    main()
