"""The commands of python -m mallard.campaign: each a summary, a function adding its options, and a function of
the parsed arguments returning (exit status, text, JSON data)."""
import os

from . import points, qoi, runner, spec


def table(header, rows):
    """Rows of strings as aligned text columns."""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in [header] + rows)


def _value(v):
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _plan_options(p):
    p.add_argument("--force", action="store_true",
                   help="start afresh the points that already ran whose input the campaign changed "
                        "(their directories are moved aside)")


def _plan(args):
    c = spec.load(args.campaign)
    pts = points.materialize(c, force=args.force)
    axes = [a.name for a in c.axes]
    text = table(["point"] + axes, [[p.name] + [_value(p.values[a]) for a in axes] for p in pts])
    text += f"\n\n{len(pts)} points in {c.points_dir}\n"
    data = {"schema": "mallard-campaign-plan", "version": 1, "campaign": c.path, "directory": c.points_dir,
            "points": [{"name": p.name, "directory": p.directory, "values": p.values, "settings": p.settings}
                       for p in pts]}
    return 0, text, data


def _select_options(p):
    p.add_argument("--only", action="append", metavar="PATTERN",
                   help="only the points whose names match this shell pattern (repeat for several)")


def _run_options(p):
    _plan_options(p)
    _select_options(p)
    p.add_argument("--retry", action="store_true",
                   help="run again the points that failed every attempt in an earlier run of the campaign")
    p.add_argument("--concurrency", type=int, metavar="N", help="points at a time (default: [run] concurrency)")


def _status_rows(c, pts):
    rows = runner.summary(c, pts)
    text = table(["point", "status", "attempts", "t", "wall (s)", "outcome"],
                 [[r["name"], r["status"], r["attempts"], _value(r["t"]) if r["t"] is not None else "",
                   f"{r['wall']:.1f}" if r["wall"] is not None else "", r["outcome"] or ""] for r in rows])
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    text += "\n\n" + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) + "\n"
    return rows, text


def _run(args):
    c = spec.load(args.campaign)
    with runner.Lock(c.points_dir):
        pts = points.select(points.materialize(c, force=args.force), args.only)
        statuses = runner.run(c, pts, retry=args.retry, concurrency=args.concurrency)
    rows, text = _status_rows(c, pts)
    data = {"schema": "mallard-campaign-status", "version": 1, "campaign": c.path, "points": rows}
    return (0 if all(s == runner.DONE for s in statuses.values()) else 1), text, data


def _status(args):
    c = spec.load(args.campaign)
    pts = points.select(points.plan(c), args.only)
    rows, text = _status_rows(c, pts)
    return 0, text, {"schema": "mallard-campaign-status", "version": 1, "campaign": c.path, "points": rows}


def _results_options(p):
    _select_options(p)
    p.add_argument("--output", metavar="FILE",
                   help="the table: .csv, or .parquet with pyarrow (default: NAME.results.csv next to the campaign file NAME.toml)")


def _results(args):
    c = spec.load(args.campaign)
    pts = points.select(points.plan(c), args.only)
    rows = qoi.results(c, pts)
    out = args.output or os.path.splitext(c.path)[0] + ".results.csv"
    qoi.write(rows, out)
    shown = ["point"] + [a.name for a in c.axes] + ["status"] + [k for q in c.qois
                                                                for k in (q.name, q.name + "_ci") if k in rows[0]]
    text = table(shown, [["" if r[k] is None else _value(r[k]) for k in shown] for r in rows])
    text += f"\n\n{len(rows)} rows in {out}\n"
    return 0, text, {"schema": "mallard-campaign-results", "version": 1, "campaign": c.path, "file": out,
                     "rows": rows}


COMMANDS = {
    "plan": ("Write every point's case directory and list the points, without running them", _plan_options, _plan),
    "run": ("Run the points that are not done, at most [run] concurrency at a time, with retries; running it again "
            "resumes", _run_options, _run),
    "status": ("Each point's status, from its run log", _select_options, _status),
    "results": ("Reduce every finished point's monitor files to the declared QoIs: one table, a row per point",
                _results_options, _results),
}
