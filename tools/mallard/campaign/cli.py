"""The commands of python -m mallard.campaign: each a summary, a function adding its options, and a function of
the parsed arguments returning (exit status, text, JSON data)."""
import os

from . import keys, points, qoi, refine, runner, spec


def table(header, rows):
    """Rows of strings as aligned text columns."""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    return "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in [header] + rows)


def _value(v):
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def _force_option(p):
    p.add_argument("--force", action="store_true",
                   help="start afresh the points that already ran whose input the campaign changed "
                        "(their directories are moved aside)")


def _plan_options(p):
    _force_option(p)
    p.add_argument("--dry-run", action="store_true",
                   help="list the points, their solver keys and t_stop without writing anything")


def _plan(args):
    c = spec.load(args.campaign)
    pts = points.dry_run(c) if args.dry_run else points.materialize(c, force=args.force)
    axes = [a.name for a in c.axes]
    text = table(["point"] + axes + ["t_stop"],
                 [[p.name] + [_value(p.values[a]) for a in axes] + [_value(points.t_stop(p) or "")] for p in pts])
    text += f"\n\n{len(pts)} points {'to write ' if args.dry_run else ''}in {c.points_dir}\n"
    data = {"schema": "mallard-campaign-plan", "version": 1, "campaign": c.path, "directory": c.points_dir,
            "dry_run": args.dry_run,
            "points": [{"name": p.name, "directory": p.directory, "values": p.values, "settings": p.settings,
                        "t_stop": points.t_stop(p), "continue_from": p.extra.get("continue_from")} for p in pts]}
    return 0, text, data


def _select_options(p):
    p.add_argument("--only", action="append", metavar="PATTERN",
                   help="only the points whose names match this shell pattern (repeat for several)")


def _run_options(p):
    _force_option(p)
    _select_options(p)
    p.add_argument("--retry", action="store_true",
                   help="run again the points that failed every attempt in an earlier run of the campaign")
    p.add_argument("--concurrency", type=int, metavar="N", help="points at a time (default: [run] concurrency)")
    p.add_argument("--no-wait", action="store_true",
                   help="return once the points that can start have started (submitted, with a scheduler); "
                        "status follows them, and run again starts the rest")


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
    report = getattr(args, "report", None)
    with runner.Lock(c.points_dir):
        pts = points.select(points.materialize(c, force=args.force), args.only)
        if report is not None:
            report({"type": "start", "schema": EVENTS, "version": 1, "campaign": c.path,
                    "points": [p.name for p in pts], "concurrency": args.concurrency or c.run.concurrency})
        statuses = runner.run(c, pts, retry=args.retry, concurrency=args.concurrency, report=report,
                              wait=not args.no_wait)
    rows, text = _status_rows(c, pts)
    data = {"schema": "mallard-campaign-status", "version": 1, "campaign": c.path, "points": rows}
    ok = (runner.DONE, runner.RUNNING, runner.PENDING) if args.no_wait else (runner.DONE,)
    return (0 if all(s in ok for s in statuses.values()) else 1), text, data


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


def _convergence_options(p):
    p.add_argument("--axis", metavar="NAME", help="the refinement axis (default: the campaign's only mesh or time axis)")
    p.add_argument("--order", type=float, metavar="P", help="the design order to compare with (mallard post "
                                                            "convergence --order); default: the runs' scheme's")


def _percent(v):
    return "" if v is None else f"{100 * v:.3g}%"


def _convergence(args):
    c = spec.load(args.campaign)
    axis, groups = refine.study(c, args.axis, args.order)
    parts = []
    for g in groups:
        head = f"{g['label']}: {len(g['points'])} points, {axis.name} = " + ", ".join(_value(s) for s in g["sizes"])
        if g["error"]:
            parts.append(f"{head}\n  {g['status']}: {g['error']}")
            continue
        rows = []
        for q in g["quantities"]:
            e = q["estimate"]
            rows.append([q["name"], _value(q["values"][-1]), "" if e["extrapolated"] is None else _value(e["extrapolated"]),
                         "" if e["order"] is None else f"{e['order']:.3g}", _percent(e["gci"]), q["behavior"],
                         q["status"]])
        text = head + "\n" + table(["qoi", "finest", "extrapolated", "order", "GCI", "behavior", "status"], rows)
        text += "".join(f"\n  {q['name']}: {q['verdict']}" for q in g["quantities"])
        text += "".join(f"\n  note: {n}" for n in g["notes"])
        parts.append(text)
    data = {"schema": "mallard-campaign-convergence", "version": 1, "campaign": c.path, "axis": axis.name,
            "groups": groups}
    status = 1 if any(g["status"] == "error" for g in groups) else 0
    return status, "\n\n".join(parts) + "\n", data


def _keys(args):
    data = keys.catalog()
    parts = []
    for name, table_key in keys.SECTIONS.items():
        rows = [[path, k["type"], _default(k), ", ".join(k.get("values", [])) or k.get("when", "")]
                for path, k in data["keys"].items() if k["section"] == name and path not in keys.SECTIONS]
        head = f"[[{name}]]" if table_key.form == "array" else f"[{name}]" if name else "top level"
        parts.append(head + "\n" + table(["key", "type", "default", "values or when"], rows))
    return 0, "\n\n".join(parts) + "\n", data


def _default(k):
    if k.get("required"):
        return "required"
    if "one_of" in k:
        return "one of " + " or ".join(k["one_of"])
    if "default" in k:
        return k["default"]
    if "default_by" in k:
        return f"by {k['default_by']['key']}"
    return k.get("unset", "")


EVENTS = "mallard-campaign-events"
FORMATS = {"run": ("text", "json", "jsonl")}  # every other command: text or json
NO_FILE = ("keys",)  # commands that take no campaign file

COMMANDS = {
    "plan": ("Write every point's case directory and list the points, without running them (--dry-run: list "
             "them, writing nothing)", _plan_options, _plan),
    "run": ("Run the points that are not done, at most [run] concurrency at a time, with retries; running it again "
            "resumes", _run_options, _run),
    "status": ("Each point's status, from its run log", _select_options, _status),
    "results": ("Reduce every finished point's monitor files to the declared QoIs: one table, a row per point",
                _results_options, _results),
    "convergence": ("Observed order, extrapolated value and GCI of each QoI over the refinement axis, per group "
                    "of the other axes (mallard post convergence)", _convergence_options, _convergence),
    "keys": ("Every key of a campaign file: its type, default, accepted values and where it applies",
             lambda p: None, _keys),
}
