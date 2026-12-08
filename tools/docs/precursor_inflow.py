"""A precursor channel feeding a spatially developing one (examples/precursor_channel):
the mean and RMS velocity profiles and the spectra of the inflow, at the inlet and
downstream, against the precursor's.

    python tools/docs/precursor_inflow.py --precursor examples/precursor_channel/planes \\
        --main examples/precursor_channel/inlet_planes [--start-time 40] [--t-start 5]
    python tools/docs/precursor_inflow.py            # redraw from precursor_inflow.json

The runs write plane files (`[[probes]]` with type = "plane", format = "planes"):
the precursor at x = pi h, read from --start-time on (its spin-up before), and the
main run at x = 0.25h, 3h, 6h and 9h (subdirectories of --main named x<position>),
read from --t-start on. From each set of planes of the velocity on the 33 x 49 grid
across the channel:

- profiles: the time and spanwise mean of U and the RMS of u', v', w' about the
  time mean at each point, the walls folded onto y/h <= 1;
- spanwise spectra of u' at y/h = 0.25 (both walls), averaged over time;
- frequency spectra of u' at y/h = 0.25 (Welch, Hann windows of 512 planes, half
  overlapping), averaged over z and both walls.

The results go to precursor_inflow.json, which make_figures.py draws without the runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import figstyle

DATA = Path(__file__).resolve().parent / "precursor_inflow.json"
Y_SPECTRA = 0.25


def read_plane(path):
    """(header, values (n_1, n_2, fields)) of a plane file."""
    with open(path, "rb") as f:
        first = f.readline().decode().split()
        if first[0] != "mallard-inflow-plane":
            raise ValueError(f"{path} is not a plane file")
        header = json.loads(f.readline())
        values = np.frombuffer(f.read(), dtype="<f8")
    n = header["n"] + [1] * (2 - len(header["n"]))
    return header, values.reshape(n[0], n[1], len(header["fields"]))


def read_planes(directory, t_min):
    """Times, the grid's coordinates (y, z) and the velocity (time, y, z, component) of the planes from t_min."""
    times, velocity, header = [], [], None
    for path in sorted(Path(directory).glob("*.plane")):
        h, v = read_plane(path)
        if h["time"] < t_min - 1e-9:
            continue
        header = h
        columns = [h["fields"].index(f"U_{c}") for c in "XYZ"]
        times.append(h["time"])
        velocity.append(v[:, :, columns])
    order = np.argsort(times)
    axes = [np.linspace(header["lo"][d], header["hi"][d], header["n"][d]) for d in range(2)]
    return np.array(times)[order], axes, np.array(velocity)[order]


def statistics(times, axes, u):
    y, z = axes
    fluct = u - u.mean(axis=0)
    mean = u[..., 0].mean(axis=(0, 2))
    rms = np.sqrt((fluct ** 2).mean(axis=(0, 2)))  # (y, component)
    # Fold the walls: y/h and 2 - y/h
    half = len(y) // 2 + 1
    fold = lambda a: 0.5 * (a[:half] + a[::-1][:half])  # noqa: E731
    out = {"y": y[:half].tolist(), "U": fold(mean).tolist(),
           "rms": [fold(rms[:, c]).tolist() for c in range(3)]}
    # Spanwise spectra at y/h = Y_SPECTRA from both walls; the last z point repeats the first (periodic)
    jy = [int(np.argmin(np.abs(y - Y_SPECTRA))), int(np.argmin(np.abs(y - (2.0 - Y_SPECTRA))))]
    uz = fluct[..., 0][:, jy, :-1]
    nz = uz.shape[-1]
    Lz = z[-1] - z[0]
    E = (np.abs(np.fft.rfft(uz, axis=-1)) ** 2).mean(axis=(0, 1)) / nz ** 2
    E[1:] *= 2.0
    k = 2.0 * np.pi * np.arange(E.size) / Lz
    out["k_z"] = k[1:].tolist()
    out["E_z"] = (E[1:] / (2.0 * np.pi / Lz)).tolist()
    # Frequency spectra
    dt = float(np.median(np.diff(times)))
    n_w = min(512, len(times))
    step = n_w // 2
    window = np.hanning(n_w)
    spectra = []
    for s in range(0, len(times) - n_w + 1, step):
        seg = uz[s:s + n_w] - uz[s:s + n_w].mean(axis=0)
        F = np.fft.rfft(seg * window[:, None, None], axis=0)
        spectra.append((np.abs(F) ** 2).mean(axis=(1, 2)) * 2.0 * dt / (window ** 2).sum())
    f = np.fft.rfftfreq(n_w, dt)
    out["f"] = f[1:].tolist()
    out["E_t"] = np.mean(spectra, axis=0)[1:].tolist()
    out["window"] = [float(times[0]), float(times[-1])]
    return out


def compute(args):
    data = {"precursor": statistics(*read_planes(args.precursor, args.start_time)), "stations": {}}
    for d in sorted(Path(args.main).iterdir(), key=lambda p: float(p.name.lstrip("x"))):
        if d.is_dir():
            data["stations"][d.name.lstrip("x")] = statistics(*read_planes(d, args.t_start))
    DATA.write_text(json.dumps(data, indent=0) + "\n")
    print(f"wrote {DATA.name}")


def station_colors(P, n):
    """Viridis, from its dark end on the light theme and from its light end on the dark one."""
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap(P["cmap"])
    lo, hi = (0.1, 0.75) if P["name"] == "light" else (0.4, 0.95)
    return [cmap(lo + (hi - lo) * i / max(n - 1, 1)) for i in range(n)]


def profiles(data):
    def draw(P):
        import matplotlib.pyplot as plt
        with plt.rc_context({"mathtext.fontset": "cm"}):
            fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.8), sharey=True)
            pre = data["precursor"]
            stations = list(data["stations"].items())
            colors = station_colors(P, len(stations))
            curves = [("U", None, r"$\overline{u}\,/\,U_b$")] + [
                ("rms", c, f"${n}'_\\mathrm{{rms}}\\,/\\,U_b$") for c, n in enumerate("uvw")]
            for ax, (key, comp, label) in zip(axes, curves):
                value = (lambda s: s[key]) if comp is None else (lambda s, c=comp: s[key][c])
                ax.plot(value(pre), pre["y"], color=P["fg"], lw=2.6, label="precursor")
                for (x, s), c in zip(stations, colors):
                    ax.plot(value(s), s["y"], color=c, lw=1.5, ls="--", marker="o", ms=3, label=f"$x = {x}\\,h$")
                ax.set_xlabel(label)
            axes[0].set_ylabel(r"$y\,/\,h$")
            axes[0].set_ylim(0, 1)
            axes[0].legend(loc="upper left", fontsize=11)
            fig.tight_layout()
        return fig
    figstyle.save("precursor_inflow_profiles", draw)


def spectra(data):
    def draw(P):
        import matplotlib.pyplot as plt
        with plt.rc_context({"mathtext.fontset": "cm"}):
            fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 4.0))
            pre = data["precursor"]
            stations = list(data["stations"].items())
            colors = station_colors(P, len(stations))
            a.loglog(pre["k_z"], pre["E_z"], color=P["fg"], lw=2.6, label="precursor")
            b.loglog(pre["f"], pre["E_t"], color=P["fg"], lw=2.6, label="precursor")
            for (x, s), c in zip(stations, colors):
                a.loglog(s["k_z"], s["E_z"], color=c, lw=1.6, ls="--", label=f"$x = {x}\\,h$")
                b.loglog(s["f"], s["E_t"], color=c, lw=1.6, ls="--", label=f"$x = {x}\\,h$")
            a.set_xlabel(r"$k_z\,h$")
            a.set_ylabel(r"$E_{uu}(k_z)\,/\,(U_b^2 h)$")
            b.set_xlabel(r"$f\,h\,/\,U_b$")
            b.set_ylabel(r"$E_{uu}(f)\,/\,(U_b h)$")
            a.set_title(f"spanwise, $y = {Y_SPECTRA}\\,h$", fontsize=13)
            b.set_title(f"in time, $y = {Y_SPECTRA}\\,h$", fontsize=13)
            a.legend(loc="lower left")
            from matplotlib.ticker import NullFormatter
            for ax in (a, b):
                ax.xaxis.set_minor_formatter(NullFormatter())
            fig.tight_layout()
        return fig
    figstyle.save("precursor_inflow_spectra", draw)


def figures():
    data = json.loads(DATA.read_text())
    profiles(data)
    spectra(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--precursor", help="the precursor's plane directory")
    ap.add_argument("--main", help="the main run's plane directories (x<position>/)")
    ap.add_argument("--start-time", type=float, default=40.0, help="the precursor's first plane read")
    ap.add_argument("--t-start", type=float, default=5.0, help="the main run's first plane read")
    args = ap.parse_args()
    if args.precursor:
        compute(args)
    figures()


if __name__ == "__main__":
    main()
