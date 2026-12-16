"""Refinement axes: mesh and time-step studies, their meshes made by a command, and their observed order,
extrapolated value and GCI per QoI through `mallard post convergence --values`."""
import json
import os
import subprocess

from .. import _lib
from . import expr, points, qoi, runner, spec, tomlio

MESH_COUNTS = ("Nx", "Ny", "Nz")


def _mesh(axis, h, base):
    mesh = base.get("mesh", {})
    keys = [k for k in MESH_COUNTS if isinstance(mesh.get(k), int)]
    if not keys:
        if axis.command is not None:
            return {}
        raise spec.CampaignError(f"mesh axis {axis.name!r}: the base [mesh] has no Nx, Ny or Nz to scale; give set "
                                 "(the keys and their expressions of the axis) or command (a command that makes the "
                                 "mesh, such as gmsh -clscale {h})")
    return {f"mesh.{k}": max(1, round(mesh[k] / h)) for k in keys}


def _time(axis, h, base):
    run = base.get("run", {})
    for key in ("dt", "cfl"):
        if isinstance(run.get(key), (int, float)) and not isinstance(run.get(key), bool):
            return {f"run.{key}": run[key] * h}
    raise spec.CampaignError(f"time axis {axis.name!r}: the base [run] sets neither dt nor cfl to scale; give set")


spec.DEFAULT_SETTINGS.update(mesh=_mesh, time=_time)

COMMAND_MARKER = ".campaign.command"


def run_commands(campaign, point):
    """Runs each axis's command in the point's directory, unless it already ran there with the same text."""
    for i, a in enumerate(campaign.axes):
        if a.command is None:
            continue
        try:
            text = spec.template(a.command, point.values)
        except expr.ExpressionError as e:
            raise spec.CampaignError(str(e), campaign.path, f"axis[{i}]", "command") from None
        marker = os.path.join(point.directory, COMMAND_MARKER + "." + a.name)
        if os.path.exists(marker) and open(marker).read() == text:
            continue
        p = subprocess.run(text, shell=True, cwd=point.directory, capture_output=True, text=True)
        if p.returncode != 0:
            raise spec.CampaignError(f"point {point.name}: axis {a.name!r}: {text!r} failed: "
                                     f"{p.stderr.strip() or p.stdout.strip()}", campaign.path, f"axis[{i}]", "command")
        with open(marker, "w") as f:
            f.write(text)


points.WRITE_HOOKS.append(run_commands)


def refinement_axis(campaign, name=None):
    axes = [a for a in campaign.axes if a.kind in ("mesh", "time")]
    if name is not None:
        try:
            a = campaign.axis(name)
        except KeyError:
            raise spec.CampaignError(f"no axis {name!r}") from None
        if a.kind == "parameter":
            raise spec.CampaignError(f"axis {name!r} is a parameter axis, not a mesh or time axis", campaign.path,
                                     f"axis[{campaign.axes.index(a)}]", "kind")
        return a
    if len(axes) != 1:
        raise spec.CampaignError(f"the campaign has {len(axes)} refinement axes (kind = \"mesh\" or \"time\"): "
                                 + ("name one with --axis" if axes else "add one"), campaign.path, "axis")
    return axes[0]


def groups(campaign, pts, axis):
    """The points by the values of every other axis: {(other values...): [points, coarse to fine]}."""
    out = {}
    for p in pts:
        key = tuple((k, v) for k, v in p.values.items() if k != axis.name)
        out.setdefault(key, []).append(p)
    for v in out.values():
        v.sort(key=lambda p: -p.values[axis.name])
    return out


def study(campaign, axis=None, order=None, executable=None):
    """For each group of points that differ only in the refinement axis, `mallard post convergence` of its
    finished points, with the QoIs as --values (and for a time axis its values as --sizes; a mesh study's sizes
    are the runs' (1 / cells)^(1/dim), as for any mesh study). Returns a list of
    {group, points, sizes, status, quantities (post convergence's), notes, error}."""
    if not campaign.qois:
        raise spec.CampaignError("a convergence study needs [[qoi]] entries", campaign.path, "qoi")
    a = refinement_axis(campaign, axis)
    pts = points.plan(campaign)
    rows = {r["point"]: r for r in qoi.results(campaign, pts)}
    out_dir = os.path.splitext(campaign.path)[0] + ".convergence"
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for key, members in groups(campaign, pts, a).items():
        done = [p for p in members if rows[p.name]["status"] == runner.DONE]
        label = "_".join(f"{points._short(k)}-{points._format(v)}" for k, v in key) or "all"
        entry = {"group": dict(key), "label": label, "points": [p.name for p in done],
                 "sizes": [p.values[a.name] for p in done], "quantities": [], "notes": [], "error": None}
        results.append(entry)
        if len(done) < 2:
            entry["status"] = "skipped"
            entry["error"] = f"{len(done)} finished point{'s' if len(done) != 1 else ''}: a study needs 2 or more"
            continue
        values = [{q.name: rows[p.name][q.name] for q in campaign.qois} for p in done]
        path = os.path.join(out_dir, f"{label}.values.json")
        with open(path, "w") as f:
            json.dump(values, f, indent=1)
        argv = [executable or _lib.executable(), "post", "convergence", *[p.directory for p in done], "--values", path,
                "--format", "json"]
        if a.kind == "time":  # a mesh study's sizes come from the runs' cell counts, which a time study shares
            argv += ["--sizes", ",".join(repr(float(s)) for s in entry["sizes"])]
        if order is not None:
            argv += ["--order", repr(float(order))]
        proc = subprocess.run(argv, capture_output=True, text=True)
        try:
            report = json.loads(proc.stdout)
        except json.JSONDecodeError:
            entry["status"] = "error"
            entry["error"] = proc.stderr.strip() or proc.stdout.strip()
            continue
        with open(os.path.join(out_dir, f"{label}.json"), "w") as f:
            json.dump(report, f, indent=1)
        entry["status"] = report.get("status")
        entry["quantities"] = report.get("quantities", [])
        entry["notes"] = report.get("notes", []) + report.get("input_differences", [])
    return a, results
