"""The jump damping alpha of the reconstruction viscous gradients (docs/theory/fluxes.md):
accuracy and the spectrum of the viscous operator against alpha, drawn from jump_damping.json.

    python tools/docs/jump_damping.py

The data were measured with alpha set by hand in ViscousFluxFunctor::jump_damping (Mallard reads no key
for it), double precision, one thread:

- accuracy: the DISABLED_Verification/ViscousGradientsStudy tests and the ViscousOrder tests of
  test/viscous_order_test.cpp (the viscous residual of a manufactured solution at its exact cell
  averages, the momentum of a decaying shear wave, and the residual next to walls and of species
  diffusion), recorded through verification::expect_order;
- spectrum: the eigenvalues of the Jacobian of the viscous residual (Navier-Stokes less Euler) about a
  state at rest with mu = 100, by finite differences of Solver::calc_rhs one column at a time, on
  periodic boxes (12 x 12 and 12 x 16 in 2D, 5 to 6 per side in 3D) and on channels between an
  isothermal and an adiabatic wall, scaled by the time step at CFL 1 with viscous_stiffness = 1
  (rho is then the spectral radius over the compact gradients' estimate, max_re the largest real part
  over rho; positive is a growing mode).
"""
import json
from pathlib import Path

import figstyle

DATA = Path(__file__).resolve().parent / "jump_damping.json"
OUT = figstyle.OUT.parent / "theory"
RESIDUAL = "mean viscous residual error, manufactured solution"
CELLS = ["quadrilaterals", "triangles"]
MESHES = ["quad", "quad AR10", "quad stretched", "tri", "tri AR10", "tri stretched"]
RC = {"mathtext.fontset": "cm", "svg.fonttype": "path"}


def draw_figure(data):
    acc = [r for r in data["accuracy"] if r["error"] == RESIDUAL and r["cells"] in CELLS and len(r["n"]) == 4]
    spec = [r for r in data["spectrum"] if r["gradients"] == "reconstruction"]

    def draw(P):
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
        col = {4: P["blue"], 5: P["teal"], 6: P["plum"]}
        style = {"quadrilaterals": "-", "triangles": "--"}
        (a, b), (c, d) = axes
        for cells in CELLS:
            for teno in (4, 5, 6):
                rows = sorted((r for r in acc if r["cells"] == cells and r["method"] == f"TENO{teno}, reconstruction"),
                              key=lambda r: r["alpha"])
                x = [r["alpha"] for r in rows]
                ref = next(r["errors"][-1] for r in rows if abs(r["alpha"] - 4 / 3) < 1e-3)
                a.plot(x, [r["order"] for r in rows], ls=style[cells], color=col[teno], marker="o", ms=3)
                b.semilogy(x, [r["errors"][-1] / ref for r in rows], ls=style[cells], color=col[teno], marker="o", ms=3)
        a.set_ylabel("observed order, viscous residual")
        b.set_ylabel("residual error / error at $\\alpha = 4/3$")
        b.axhline(1.0, color=P["muted"], lw=0.8)
        b.minorticks_off()
        b.set_yticks([0.1, 0.2, 0.5, 1, 2, 5, 10])
        b.set_yticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10"])
        mesh_style = dict(zip(MESHES, ["-", "-.", ":", "--", (0, (5, 1, 1, 1)), (0, (1, 2))]))
        for m in MESHES:
            for teno in (4, 5, 6):
                rows = sorted((r for r in spec if r["mesh"] == m and r["teno"] == teno), key=lambda r: r["alpha"])
                x = [r["alpha"] for r in rows]
                c.plot(x, [r["rho"] for r in rows], ls=mesh_style[m], color=col[teno], lw=1.2)
                d.plot(x, [max(r["max_re"], 0.0) for r in rows], ls=mesh_style[m], color=col[teno], lw=1.2)
        c.axhline(2.05, color=P["red"], lw=0.9)
        figstyle.label(c, 1.0, 2.13, "time step factor 2.05", P, color=P["red"], size=11)
        c.set_ylabel("spectral radius $\\rho\\,\\Delta t_1$")
        d.set_ylabel("$\\max\\,\\mathrm{Re}\\,\\lambda\\, /\\, \\rho$  (growth)")
        for ax in axes.flat:
            ax.axvline(4 / 3, color=P["muted"], lw=0.8, ls=(0, (2, 3)))
            ax.set_xlabel("jump damping $\\alpha$")
            ax.set_xlim(0, 2)
        for ax, t in zip(axes.flat, ["Order (quadrilaterals solid, triangles dashed)", "Error constant",
                                     "Stiffness (2D boxes)", "Growing modes (2D boxes)"]):
            ax.set_title(t, fontsize=12)
        handles = [plt.Line2D([], [], color=col[t]) for t in (4, 5, 6)]
        fig.legend(handles, ["TENO4", "TENO5", "TENO6"], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        return fig
    return draw


def figures():
    figstyle.save("jump-damping", draw_figure(json.loads(DATA.read_text())), out=OUT, rc=RC)


if __name__ == "__main__":
    figures()
