"""Shared helpers of the validation cases' scripts (validation/<case>/): running Mallard, reading its output,
exact solutions and the figure style.

`mallard validate` puts this directory on the scripts' PYTHONPATH; by hand, run a script from a copy of its
case's directory with PYTHONPATH=<Mallard>/tools:<Mallard>/validation. Runs go to runs/<name> and figures to
figures/ in the current directory (mallard.validate.run and figures).
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from mallard import validate  # noqa: E402
from mallard.vtu import read_vtu  # noqa: E402

ROOT = Path(validate.data_dir())
RUNS = Path("runs")
FIG = Path(validate.figures())

TEAL = "#12655f"
FLAME = "#d9730d"
PLUM = "#2b1a22"
GRAY = "#8a8085"
COLORS = [TEAL, FLAME, "#6b4a8a", "#3a7bbf", "#b23a48"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "DejaVu Sans"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "lines.linewidth": 1.2,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "figure.facecolor": "white",
})


def run(name, toml):
    """Writes toml into runs/<name>/input.toml and runs Mallard there (not again if it finished with it)."""
    return Path(validate.run(RUNS / name, toml))


def last_snapshot(d, prefix):
    """The last snapshot of a run's [[write_data]] prefix solut/PREFIX: VTKHDF or VTU."""
    files = sorted(Path(d).glob(f"solut/{prefix}_[0-9]*.vtkhdf")) or sorted(Path(d).glob(f"solut/{prefix}_[0-9]*.vtu"))
    if not files:
        raise FileNotFoundError(f"no snapshot solut/{prefix}_<n>.vtkhdf or .vtu in {d}")
    return files[-1]


def load(path):
    """Cell data plus geometry: centroids, cell polygons (node coordinates) and areas."""
    pts, tris, tri_cell, data = read_vtu(str(path))
    n = tri_cell.max() + 1
    a = pts[tris]
    tri_area = 0.5 * np.abs((a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1])
                            - (a[:, 2, 0] - a[:, 0, 0]) * (a[:, 1, 1] - a[:, 0, 1]))
    area = np.bincount(tri_cell, tri_area, n)
    cx = np.bincount(tri_cell, tri_area * a[:, :, 0].mean(1), n) / area
    cy = np.bincount(tri_cell, tri_area * a[:, :, 1].mean(1), n) / area
    return dict(pts=pts, tris=tris, tri_cell=tri_cell, area=area, x=cx, y=cy, n=n, **data)


# Strang-type 7-point degree-5 rule on the reference triangle (Dunavant 5)
_A1, _B1 = 0.059715871789770, 0.470142064105115
_A2, _B2 = 0.797426985353087, 0.101286507323456
DUNAVANT5 = np.array([
    (1 / 3, 1 / 3, 0.225),
    (_A1, _B1, 0.132394152788506), (_B1, _A1, 0.132394152788506), (_B1, _B1, 0.132394152788506),
    (_A2, _B2, 0.125939180544827), (_B2, _A2, 0.125939180544827), (_B2, _B2, 0.125939180544827)])


def cell_average(c, f, n_sub=4):
    """Cell averages of f(x, y) (returning an array of fields) over the cells of c,
    with the degree-5 rule on n_sub^2 sub-triangles of each fan triangle."""
    a = c["pts"][c["tris"]]
    total = 0.0
    for i in range(n_sub):
        for j in range(n_sub - i):
            for orient in (0, 1):
                if orient and i + j + 1 >= n_sub:
                    continue
                e1 = (a[:, 1] - a[:, 0]) / n_sub
                e2 = (a[:, 2] - a[:, 0]) / n_sub
                if orient == 0:
                    o, d1, d2 = a[:, 0] + i * e1 + j * e2, e1, e2
                else:
                    o, d1, d2 = a[:, 0] + (i + 1) * e1 + (j + 1) * e2, -e1, -e2
                ar = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
                for xi, eta, w in DUNAVANT5:
                    p = o + xi * d1 + eta * d2
                    total = total + np.asarray(f(p[:, 0], p[:, 1])) * (w * ar)
    total = np.atleast_2d(total)
    out = np.stack([np.bincount(c["tri_cell"], t, c["n"]) for t in total])
    return out / c["area"]


def order(e):
    """Observed orders between successive errors of a refinement by 2 (NaN for the first)."""
    e = np.asarray(e, float)
    return np.concatenate([[np.nan], np.log2(e[:-1] / e[1:])])


def sub(toml, **repl):
    """Replace 'key = value' lines (first match) in a TOML string."""
    for k, v in repl.items():
        toml, n = re.subn(rf"(?m)^{k}\s*=.*$", f"{k} = {v}", toml, count=1)
        assert n == 1, k
    return toml


def example(name, file="input.toml"):
    """The text of an example's input file."""
    return (ROOT / "examples" / name / file).read_text()


def riemann_exact(x, t, x0=0.5, left=(1.0, 0.0, 1.0), right=(0.125, 0.0, 0.1), g=1.4):
    """Density, velocity and pressure of the exact solution of a Riemann problem with a left rarefaction and a
    right shock (Sod's by default) at x and time t."""
    rl, ul, pl = left
    rr, ur, pr = right
    al, ar = np.sqrt(g * pl / rl), np.sqrt(g * pr / rr)

    def f(p, rk, pk, ak):
        if p > pk:
            A, B = 2 / ((g + 1) * rk), (g - 1) / (g + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2 * ak / (g - 1) * ((p / pk) ** ((g - 1) / (2 * g)) - 1)

    ps = brentq(lambda p: f(p, rl, pl, al) + f(p, rr, pr, ar) + ur - ul, 1e-8, 100)
    us = 0.5 * (ul + ur) + 0.5 * (f(ps, rr, pr, ar) - f(ps, rl, pl, al))
    rsl = rl * (ps / pl) ** (1 / g)
    rsr = rr * (ps / pr + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * ps / pr + 1)
    S = ur + ar * np.sqrt((g + 1) / (2 * g) * ps / pr + (g - 1) / (2 * g))
    ast = al * (ps / pl) ** ((g - 1) / (2 * g))
    s = (np.asarray(x) - x0) / t
    rho = np.select([s < ul - al, s < us - ast, s < us, s < S], [rl, 0, rsl, rsr], rr)
    u = np.select([s < ul - al, s < us - ast, s < S], [ul, 0, us], ur)
    p = np.select([s < ul - al, s < us - ast, s < S], [pl, 0, ps], pr)
    fan = (s >= ul - al) & (s < us - ast)
    c = 2 / (g + 1) + (g - 1) / ((g + 1) * al) * (ul - s[fan])
    rho[fan] = rl * c ** (2 / (g - 1))
    u[fan] = 2 / (g + 1) * (al + (g - 1) / 2 * ul + s[fan])
    p[fan] = pl * c ** (2 * g / (g - 1))
    return rho, u, p


def riemann_cell_avg(edges, t, m=200):
    """Cell averages of riemann_exact over the cells between edges, by the midpoint rule on m points each."""
    xs = edges[:-1, None] + (np.arange(m) + 0.5)[None, :] / m * np.diff(edges)[:, None]
    rho, u, p = riemann_exact(xs.ravel(), t)
    return [v.reshape(xs.shape).mean(1) for v in (rho, u, p)]

