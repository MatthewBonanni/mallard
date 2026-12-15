"""Continuation: a point starts from the final state of its nearest point, remapped onto its own mesh
(`[initialize] type = "remap"`), instead of from the base input's initial state; at t = 0 (`time = "zero"`), so
that its windows, triggers and `t_stop` mean what they do for a point that is not continued."""
import copy
import json
import math
import os
from dataclasses import dataclass, field

from . import points, runner, spec, tomlio


@dataclass
class Continuation:
    weights: dict = field(default_factory=dict)
    degree: int = None
    limiter: str = None


def _read(c, top):
    t = top.table("continuation")
    c.continuation = None
    if t is None:
        return
    source = t.get("from", "nearest", str)
    if source not in ("nearest", "none"):
        raise t.error("from", f"{source!r} is not nearest or none")
    weights = t.table("weights")
    cont = Continuation()
    if weights is not None:
        for name in list(weights.data):
            w = weights.get(name, types=(int, float))
            if name not in {a.name for a in c.axes}:
                raise weights.error(name, "is not an axis")
            if w < 0:
                raise weights.error(name, "must be at least 0")
            cont.weights[name] = float(w)
    cont.degree = t.get("degree", None, int)
    cont.limiter = t.get("limiter", None, str)
    if source == "nearest":
        c.continuation = cont


spec.SECTIONS.append(_read)


def distance(campaign, a, b):
    """The distance between two points: over the numeric axes, each scaled to [0, 1] by its range (log axes by
    the log), weighted; points that differ in a non-numeric axis are never near (infinite)."""
    total = 0.0
    for axis in campaign.axes:
        va, vb = a.values[axis.name], b.values[axis.name]
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (va, vb))
        if not numeric:
            if va != vb:
                return math.inf
            continue
        w = campaign.continuation.weights.get(axis.name, 1.0)
        total += w * (axis.to_unit(va) - axis.to_unit(vb)) ** 2
    return math.sqrt(total)


def sources(campaign, pts):
    """Each point's source: the tree of nearest neighbors grown from the first point of each set of points that
    share their non-numeric values (Prim's algorithm), so a point's source is the nearest of the points before it
    in the tree. {name: source name or None}."""
    out = {}
    left = list(pts)
    while left:
        tree = [left.pop(0)]
        out[tree[0].name] = None
        while True:
            best = (math.inf, None, None)
            for p in left:
                for q in tree:
                    d = distance(campaign, p, q)
                    if d < best[0]:
                        best = (d, p, q)
            if best[1] is None:
                break
            out[best[1].name] = best[2].name
            tree.append(best[1])
            left.remove(best[1])
    return out


def _plan(campaign, pts):
    if campaign.continuation is None:
        return
    for p in pts:
        p.extra.pop("continue_from", None)
    for name, src in sources(campaign, pts).items():
        if src is not None:
            next(p for p in pts if p.name == name).extra["continue_from"] = src


points.PLAN_HOOKS.append(_plan)


def _source_of(point):
    try:
        with open(os.path.join(point.directory, points.POINT_FILE)) as f:
            return json.load(f).get("continue_from")
    except (OSError, json.JSONDecodeError):
        return None


def _ready(campaign, point, statuses):
    """A continued point waits while its source has not finished; a failed source leaves it to start afresh."""
    if campaign.continuation is None:
        return True
    src = _source_of(point)
    if src is None:
        return True
    state = statuses.get(src)
    if state is None:
        launcher = runner.LAUNCHERS[campaign.run.launcher](campaign.run)
        state, _, _, _ = runner.point_status(points.Point(src, -1, {}, {}, os.path.join(campaign.points_dir, src)),
                                             launcher)
    return state in (runner.DONE, runner.FAILED, runner.WAITING)


def _launch(campaign, point):
    """Writes the remap from the source's last restart file into the point's input.toml."""
    if campaign.continuation is None:
        return
    src = _source_of(point)
    if src is None:
        return
    src_dir = os.path.join(campaign.points_dir, src)
    _, _, end = runner.read_log(src_dir)
    if not runner.finished(end):
        return
    last = (end or {}).get("last_restart")
    if not last:
        raise spec.CampaignError(f"point {point.name} continues from {src}, which wrote no restart file: add a "
                                 "[[write_data]] entry with format = \"restart\" to the base input")
    data = tomlio.load(point.input_path)
    src_input = tomlio.load(os.path.join(src_dir, "input.toml"))
    rel = os.path.relpath(src_dir, point.directory)
    mesh = copy.deepcopy(src_input.get("mesh", {}))
    if isinstance(mesh.get("filename"), str) and not os.path.isabs(mesh["filename"]):
        mesh["filename"] = os.path.join(rel, mesh["filename"])
    init = {"type": "remap", "file": os.path.join(rel, last["path"]), "mesh": mesh, "time": "zero"}
    if "periodic" in src_input:
        init["periodic"] = src_input["periodic"]
    if campaign.continuation.degree is not None:
        init["degree"] = campaign.continuation.degree
    if campaign.continuation.limiter is not None:
        init["limiter"] = campaign.continuation.limiter
    data["initialize"] = init
    with open(point.input_path, "w") as f:
        f.write(tomlio.dumps(data))
    record_path = os.path.join(point.directory, points.POINT_FILE)
    with open(record_path) as f:
        record = json.load(f)
    record["continued"] = {"from": src, "restart": last["path"], "step": last.get("step"), "t": last.get("t")}
    with open(record_path, "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")


runner.READY_HOOKS.append(_ready)
runner.LAUNCH_HOOKS.append(_launch)
