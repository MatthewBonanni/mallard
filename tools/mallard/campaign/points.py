"""A campaign's points: their names, inputs and case directories."""
import copy
import fnmatch
import glob
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field

from .. import _lib
from . import spec, tomlio

POINT_FILE = "point.json"


@dataclass
class Point:
    """One run of the campaign: its name, axis values, the solver keys they set and its directory."""
    name: str
    index: int
    values: dict
    settings: dict
    directory: str
    input: dict = field(repr=False, default=None)
    extra: dict = field(default_factory=dict)

    @property
    def input_path(self):
        return os.path.join(self.directory, "input.toml")


def _format(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:.6g}"
    return re.sub(r"[^A-Za-z0-9.+-]", "_", str(v))


def _short(name):
    return re.sub(r"[^A-Za-z0-9]", "", re.sub(r"\[[^\]]*\]", "", name).split(".")[-1]) or "x"


def names(campaign, rows):
    """A directory name for each point: its axis values (`Re-100_Ma-0.2`), or for a sampled design its index and
    values; an axis named by a solver key by its last part (`mu-0.001`); a name two points would share gets the
    index."""
    out = []
    for i, r in enumerate(rows):
        label = "_".join(f"{_short(k)}-{_format(v)}" for k, v in r.items())
        if campaign.design.type != "product":
            label = f"{i:04d}_{label}"
        out.append(label)
    seen = {}
    for n in out:
        seen[n] = seen.get(n, 0) + 1
    return [f"{i:04d}_{n}" if seen[n] > 1 else n for i, n in enumerate(out)]


def prepare_base(campaign, executable=None):
    """Makes the base case of a template campaign (`mallard new`) and runs `prepare` in the base directory, once."""
    marker = os.path.join(campaign.base_dir, ".prepared")
    if campaign.template is not None and not os.path.exists(campaign.base_input):
        os.makedirs(os.path.dirname(campaign.base_dir), exist_ok=True)
        argv = [executable or _lib.executable(), "new", campaign.template, campaign.base_dir, "--force"]
        if campaign.quick:
            argv.append("--quick")
        p = subprocess.run(argv, capture_output=True, text=True)
        if p.returncode != 0:
            raise spec.CampaignError(f"mallard new {campaign.template} failed: {p.stderr.strip() or p.stdout.strip()}")
    if not os.path.exists(campaign.base_input):
        raise spec.CampaignError(f"{campaign.path}: the base input {campaign.base_input} does not exist")
    if campaign.prepare and not os.path.exists(marker):
        p = subprocess.run(campaign.prepare, shell=True, cwd=campaign.base_dir, capture_output=True, text=True)
        if p.returncode != 0:
            raise spec.CampaignError(f"prepare ({campaign.prepare!r}) failed in {campaign.base_dir}: "
                                     f"{p.stderr.strip() or p.stdout.strip()}")
        with open(marker, "w") as f:
            f.write(campaign.prepare + "\n")


def base_files(campaign, executable=None):
    """The files of the base directory a point needs, relative to it: `links` if given, else the relative paths
    `mallard files` lists for the base input (its mesh, tables, profiles...)."""
    base = campaign.base_dir
    if campaign.links is not None:
        out = []
        for pattern in campaign.links:
            found = sorted(os.path.relpath(p, base) for p in glob.glob(os.path.join(base, pattern)))
            if not found:
                raise spec.CampaignError(f"{campaign.path}: links: nothing in {base} matches {pattern!r}")
            out += [f for f in found if f not in out]
        return out
    exe = executable or _lib.executable(required=False)
    if not exe:
        raise spec.CampaignError("no mallard executable to list the files the base input reads "
                                 "(set MALLARD_EXECUTABLE, or list them in links)")
    p = subprocess.run([exe, "files", os.path.basename(campaign.base_input), "--format", "json",
                        "--kokkos-num-threads=1"], cwd=base, capture_output=True, text=True)
    try:
        listing = json.loads(p.stdout)
    except json.JSONDecodeError:
        raise spec.CampaignError(f"mallard files {campaign.base_input} failed: {p.stderr.strip() or p.stdout.strip()}"
                                 " (list the files points need in links)") from None
    out = []
    for f in listing.get("files", []):
        path = f.get("path", "")
        if f.get("role") == "input" or os.path.isabs(path) or not f.get("exists"):
            continue
        rel = os.path.normpath(path)
        if not rel.startswith("..") and rel not in out:
            out.append(rel)
    return out


def plan(campaign):
    """Every point of the campaign, with its input (not yet written)."""
    base = tomlio.load(campaign.base_input)
    rows = spec.combinations(campaign)
    out = []
    for i, (name, row) in enumerate(zip(names(campaign, rows), rows)):
        sets = spec.settings(campaign, row, base)
        data = copy.deepcopy(base)
        for key, value in sets.items():
            try:
                tomlio.set_path(data, key, value)
            except ValueError as e:
                raise spec.CampaignError(f"{campaign.path}: point {name}: {e}") from None
        out.append(Point(name, i, row, sets, os.path.join(campaign.points_dir, name), data))
    for hook in PLAN_HOOKS:
        hook(campaign, out)
    return out


PLAN_HOOKS = []  # functions (campaign, points) adjusting the planned points, registered by the modules that use them
WRITE_HOOKS = []  # functions (campaign, point) run once a point's directory is written


def input_text(point):
    return tomlio.dumps(point.input)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def planned_digest(point):
    """The SHA-256 of the input the campaign planned for the point (its input.toml can differ: a continued
    point's starts from its source)."""
    try:
        with open(os.path.join(point.directory, POINT_FILE)) as f:
            return json.load(f).get("input_sha256")
    except (OSError, json.JSONDecodeError):
        return None


def started(point):
    return os.path.exists(os.path.join(point.directory, "mallard.jsonl"))


def write(campaign, points, files, force=False):
    """Writes each point's directory: input.toml, point.json and links to the base files. A point that has started
    keeps its directory; if its input would change, that is an error unless `force`, which moves the old
    directory aside (`NAME.<date>-<time>`) and starts the point afresh."""
    changed = []
    for p in points:
        text = input_text(p)
        if os.path.exists(p.input_path) and started(p):
            if planned_digest(p) == digest(text):
                continue
            changed.append(p.name)
            if not force:
                continue
            os.rename(p.directory, f"{p.directory}.{time.strftime('%Y%m%d-%H%M%S')}")
        os.makedirs(p.directory, exist_ok=True)
        with open(p.input_path, "w") as f:
            f.write(text)
        record = {"schema": "mallard-campaign-point", "version": 1, "name": p.name, "index": p.index,
                  "values": p.values, "settings": p.settings, "input_sha256": digest(text), **p.extra}
        with open(os.path.join(p.directory, POINT_FILE), "w") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
        for rel in files:
            link = os.path.join(p.directory, rel)
            target = os.path.join(campaign.base_dir, rel)
            os.makedirs(os.path.dirname(link), exist_ok=True)
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(os.path.relpath(target, os.path.dirname(link)), link)
        for hook in WRITE_HOOKS:
            hook(campaign, p)
    if changed and not force:
        raise spec.CampaignError(
            f"the campaign changed the input of point{'s' if len(changed) > 1 else ''} that already ran: "
            f"{', '.join(changed)} (move the directories aside, or --force to start afresh)")
    return changed


def materialize(campaign, force=False, executable=None):
    """Plans the campaign and writes its point directories; returns the points."""
    prepare_base(campaign, executable)
    files = base_files(campaign, executable)
    pts = plan(campaign)
    write(campaign, pts, files, force)
    return pts


def select(points, patterns):
    """The points whose names match any of the shell patterns."""
    if not patterns:
        return points
    return [p for p in points if any(fnmatch.fnmatchcase(p.name, pat) for pat in patterns)]
