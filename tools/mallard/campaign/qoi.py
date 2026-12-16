"""Quantities of interest: each declared once, reduced from every point's monitor files into one results table."""
import csv
import hashlib
import math
import os
from dataclasses import dataclass

import numpy as np

from . import expr, runner, spec

BATCHES = 20
T_975 = 2.093  # Student's t, 97.5% quantile, BATCHES - 1 degrees of freedom: a 95% interval


@dataclass
class Qoi:
    name: str
    file: str
    value: str
    reduce: str = "mean"
    scale: object = 1.0  # a number, or an expression of the axes
    window: tuple = (None, None)  # t_start (None, a time or "stationary"), t_end (None or a time)


def _window_end(t, key, v):
    if v == "end":
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    raise t.error("window", "must be [start, end]: a time, \"stationary\" (start) or \"end\" (end)")


def _read_qois(c, top):
    c.qois = []
    for t in top.tables("qoi"):
        q = Qoi(t.get("name"), t.get("file"), t.get("value"), t.get("reduce"))
        q.scale = t.get("scale")
        if isinstance(q.scale, str):
            try:
                unknown = expr.names(q.scale) - {a.name for a in c.axes}
            except expr.ExpressionError as e:
                raise t.error("scale", str(e)) from None
            if unknown:
                raise t.error("scale", f"reads {', '.join(sorted(unknown))}, which are not axes")
        if not q.name.isidentifier():
            raise t.error("name", f"{q.name!r}: a column name of letters, digits and _")
        w = t.get("window")
        if w is not None:
            if len(w) != 2:
                raise t.error("window", "must be [start, end]")
            start = "stationary" if w[0] == "stationary" else _window_end(t, "window", w[0])
            q.window = (start, _window_end(t, "window", w[1]))
        try:
            expr.names(q.value)  # a syntax error now, not at the first point
        except expr.ExpressionError as e:
            raise t.error("value", str(e)) from None
        if q.name in {x.name for x in c.qois} or q.name in {a.name for a in c.axes}:
            raise t.error("name", f"{q.name!r} names another QoI or an axis")
        c.qois.append(q)


spec.SECTIONS.append(_read_qois)


def read_csv(path):
    """The columns of one of Mallard's CSV files (header, `# units` and `# mallard-run` lines), sorted by `t`;
    rows of a time written twice (a resumed run) keep the later one."""
    with open(path) as f:
        lines = [line.rstrip("\n") for line in f]
    header = lines[0].split(",")
    rows = [line.split(",") for line in lines[1:] if line and not line.startswith("#")]
    data = {}
    for j, name in enumerate(header):
        try:
            data[name] = np.array([float(r[j]) for r in rows])
        except (ValueError, IndexError):
            continue
    if "t" in data and data["t"].size:
        t = data["t"]
        keep = np.ones(t.size, bool)
        keep[:-1] = t[:-1] < np.minimum.accumulate(t[::-1])[::-1][1:]  # a later row at or before this time wins
        order = np.argsort(t[keep], kind="stable")
        data = {k: v[keep][order] for k, v in data.items()}
    return data


def mser5(y):
    """The number of leading samples MSER-5 truncates as the initial transient (White 1997): batch means of 5,
    the truncation minimizing the variance of the mean of the rest over the first half."""
    m = len(y) // 5
    if m < 4:
        return 0
    b = np.asarray(y[:m * 5]).reshape(m, 5).mean(axis=1)
    best, best_d = math.inf, 0
    for d in range(m // 2 + 1):
        rest = b[d:]
        v = np.sum((rest - rest.mean()) ** 2) / len(rest) ** 2
        if v < best:
            best, best_d = v, d
    return best_d * 5


def batch_ci(y):
    """Half-width of a 95% confidence interval on the mean of a correlated series, from BATCHES batch means;
    None with fewer than 2 samples per batch."""
    m = len(y) // BATCHES
    if m < 2:
        return None
    b = np.asarray(y[len(y) - m * BATCHES:]).reshape(BATCHES, m).mean(axis=1)
    return T_975 * float(np.std(b, ddof=1)) / math.sqrt(BATCHES)


def dominant_frequency(t, y):
    """The frequency of the largest peak of the spectrum of y (mean removed), resampled uniformly, with the peak
    located between bins by a parabola through the log magnitudes."""
    if len(t) < 8:
        return math.nan
    tu = np.linspace(t[0], t[-1], len(t))
    yu = np.interp(tu, t, y)
    yu = (yu - yu.mean()) * np.hanning(len(yu))
    a = np.abs(np.fft.rfft(yu))
    k = int(np.argmax(a[1:])) + 1
    shift = 0.0
    if 1 <= k < len(a) - 1 and min(a[k - 1], a[k], a[k + 1]) > 0:
        l0, l1, l2 = np.log(a[k - 1]), np.log(a[k]), np.log(a[k + 1])
        denom = l0 - 2 * l1 + l2
        shift = 0.5 * (l0 - l2) / denom if denom != 0 else 0.0
    return (k + shift) / (tu[1] - tu[0]) / len(tu)


def evaluate(q, data, values):
    """(value, CI half-width or None, window start used) of QoI q over the columns data of a run, times its scale
    (`St = frequency * D / U`)."""
    try:
        y = expr.evaluate(q.value, {**values, **data})
    except expr.ExpressionError as e:
        raise spec.CampaignError(f"QoI {q.name}: {e} (columns: {', '.join(data)})") from None
    t = data.get("t")
    y = np.broadcast_to(np.asarray(y, float), t.shape) if t is not None else np.atleast_1d(np.asarray(y, float))
    start, end = q.window
    mask = np.ones(y.shape, bool)
    if t is not None:
        if isinstance(start, float):
            mask &= t >= start
        if end is not None:
            mask &= t <= end
    t_w = t[mask] if t is not None else None
    y_w = y[mask]
    if start == "stationary":
        cut = mser5(y_w)
        y_w = y_w[cut:]
        t_w = t_w[cut:] if t_w is not None else None
    t0 = float(t_w[0]) if t_w is not None and t_w.size else None
    if y_w.size == 0:
        return math.nan, None, t0
    ci = None
    if q.reduce == "mean":
        v = float(y_w.mean())
        ci = batch_ci(y_w)
    elif q.reduce == "last":
        v = float(y_w[-1])
    elif q.reduce == "min":
        v = float(y_w.min())
    elif q.reduce == "max":
        v = float(y_w.max())
    elif q.reduce == "rms":
        v = float(np.sqrt(np.mean(y_w ** 2)))
    elif q.reduce == "std":
        v = float(y_w.std())
    elif q.reduce == "amplitude":
        v = float(0.5 * (y_w.max() - y_w.min()))
    else:
        if t_w is None:
            raise spec.CampaignError(f"QoI {q.name}: frequency needs a t column in {q.file}")
        v = float(dominant_frequency(t_w, y_w))
    k = expr.evaluate(q.scale, values) if isinstance(q.scale, str) else q.scale
    return v * k, (None if ci is None else ci * abs(k)), t0


def provenance(directory):
    start, _, end = runner.read_log(directory)
    prov = (start or {}).get("provenance") or {}
    m = prov.get("mallard") or {}
    return {"run_id": (start or {}).get("run_id"), "mallard_version": m.get("version"),
            "mallard_git_sha": m.get("git_sha"), "t_end": (end or {}).get("t"), "wall": (end or {}).get("wall")}


def results(campaign, pts):
    """One row per point: its name, axis values, status, each QoI (and `<name>_ci`, the half-width of a 95%
    interval of a mean) and its provenance (directory, input hash, run ID, Mallard version, end time, wall)."""
    launcher = runner.LAUNCHERS[campaign.run.launcher](campaign.run)
    rows = []
    for p in pts:
        status, _, _, _ = runner.point_status(p, launcher)
        row = {"point": p.name, **p.values, "status": status}
        cache = {}
        for j, q in enumerate(campaign.qois):
            v = ci = None
            if status == runner.DONE:
                path = os.path.join(p.directory, q.file)
                if q.file not in cache:
                    if not os.path.exists(path):
                        raise spec.CampaignError(f"QoI {q.name}: point {p.name} has no {q.file}", campaign.path,
                                                 f"qoi[{j}]", "file")
                    cache[q.file] = read_csv(path)
                try:
                    v, ci, _ = evaluate(q, cache[q.file], p.values)
                except spec.CampaignError as e:
                    raise e.at(campaign.path, f"qoi[{j}]", "reduce" if "frequency" in str(e) else "value") from None
            row[q.name] = v
            if q.reduce == "mean":
                row[q.name + "_ci"] = ci
        try:
            with open(p.input_path, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
        except OSError:
            sha = None
        row.update(provenance(p.directory), input_sha256=sha, directory=os.path.relpath(p.directory, campaign.root))
        rows.append(row)
    return rows


def write(rows, path):
    """Writes the table as CSV, or Parquet (pyarrow) for a .parquet path."""
    if path.endswith(".parquet"):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            raise spec.CampaignError("a .parquet table needs pyarrow (uv pip install pyarrow)") from None
        pq.write_table(pa.Table.from_pylist(rows), path)
        return
    columns = list(rows[0]) if rows else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else repr(v) if isinstance(v, float) else v) for k, v in r.items()})
