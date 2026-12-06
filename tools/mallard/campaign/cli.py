"""The commands of python -m mallard.campaign: each a summary, a function adding its options, and a function of
the parsed arguments returning (exit status, text, JSON data)."""
from . import points, spec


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


COMMANDS = {
    "plan": ("Write every point's case directory and list the points, without running them", _plan_options, _plan),
}
