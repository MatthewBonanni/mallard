"""campaign.toml: its strict reader, its axes and its designs."""
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from . import expr, sobol, tomlio


class CampaignError(ValueError):
    """An error in a campaign file or in what it asks for."""


class Table:
    """A table of the campaign file whose keys are read through it, so that keys nobody read are errors."""

    def __init__(self, data, where, path):
        self.data = data
        self.where = where
        self.path = path
        self.read = set()
        self.children = []

    def _name(self, key):
        return f"{self.where}.{key}" if self.where else key

    def error(self, key, message):
        return CampaignError(f"{self.path}: {self._name(key)}: {message}")

    def has(self, key):
        return key in self.data

    def get(self, key, default=None, types=None, required=False):
        self.read.add(key)
        if key not in self.data:
            if required:
                raise CampaignError(f"{self.path}: {self._name(key)} is required")
            return default
        value = self.data[key]
        if types is not None and (not isinstance(value, types) or (isinstance(value, bool) and bool not in
                                                                   (types if isinstance(types, tuple) else (types,)))):
            names = " or ".join(t.__name__ for t in (types if isinstance(types, tuple) else (types,)))
            raise self.error(key, f"must be {names}, not {type(value).__name__}")
        return value

    def table(self, key, required=False):
        value = self.get(key, None, dict, required)
        if value is None:
            return None
        t = Table(value, self._name(key), self.path)
        self.children.append(t)
        return t

    def tables(self, key):
        value = self.get(key, [], list)
        out = []
        for i, v in enumerate(value):
            if not isinstance(v, dict):
                raise self.error(key, "must be an array of tables")
            t = Table(v, f"{self._name(key)}[{i}]", self.path)
            self.children.append(t)
            out.append(t)
        return out

    def check_unused(self):
        unused = [k for k in self.data if k not in self.read]
        if unused:
            raise CampaignError(f"{self.path}: unknown key{'s' if len(unused) > 1 else ''} "
                                + ", ".join(self._name(k) for k in unused))
        for c in self.children:
            c.check_unused()


KINDS = ("parameter", "mesh", "time")
DESIGNS = ("product", "latin-hypercube", "sobol")


@dataclass
class Axis:
    name: str
    kind: str = "parameter"
    values: list = None
    range: tuple = None
    n: int = None
    spacing: str = "linear"
    set: dict = None  # None: the axis's name is the solver key it sets (a mesh or time axis: see refine.py)
    command: str = None

    @property
    def sampled(self):
        return self.values is None and self.n is None

    def from_unit(self, u):
        lo, hi = self.range
        return lo * (hi / lo) ** u if self.spacing == "log" else lo + (hi - lo) * u

    def to_unit(self, v):
        lo, hi = self.range if self.range else (min(self.values), max(self.values))
        if hi == lo:
            return 0.0
        if self.spacing == "log":
            return math.log(v / lo) / math.log(hi / lo)
        return (v - lo) / (hi - lo)

    def grid(self):
        if self.values is not None:
            return list(self.values)
        return [self.from_unit(i / (self.n - 1)) if self.n > 1 else self.range[0] for i in range(self.n)]


def _axis(t):
    name = t.get("name", types=str, required=True)
    if not name.replace("_", "a").replace(".", "a").replace("[", "a").replace("]", "a").isalnum():
        raise t.error("name", f"{name!r}: letters, digits, _ and (for a solver key) . and [] only")
    kind = t.get("kind", "parameter", str)
    if kind not in KINDS:
        raise t.error("kind", f"{kind!r} is not one of {', '.join(KINDS)}")
    a = Axis(name, kind)
    a.values = t.get("values", None, list)
    rng = t.get("range", None, list)
    a.n = t.get("n", None, int)
    a.spacing = t.get("spacing", "linear", str)
    if a.spacing not in ("linear", "log"):
        raise t.error("spacing", f"{a.spacing!r} is not linear or log")
    if (a.values is None) == (rng is None):
        raise CampaignError(f"{t.path}: {t.where}: give values or range")
    if a.values is not None:
        if not a.values:
            raise t.error("values", "is empty")
        if a.n is not None:
            raise t.error("n", "goes with range, not values")
        if len({repr(v) for v in a.values}) != len(a.values):
            raise t.error("values", "has a value twice")
    else:
        if len(rng) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rng):
            raise t.error("range", "must be [low, high], two numbers")
        if not rng[0] < rng[1]:
            raise t.error("range", "low must be below high")
        if a.spacing == "log" and rng[0] <= 0:
            raise t.error("spacing", "log needs a range above zero")
        if a.n is not None and a.n < 1:
            raise t.error("n", "must be at least 1")
        a.range = (float(rng[0]), float(rng[1]))
    a.command = t.get("command", None, str)
    if kind != "parameter":
        if a.values is None and a.n is None:
            raise t.error("kind", f"a {kind} axis is a refinement: give values (or range and n), not a sampled range")
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or v <= 0 for v in a.grid()):
            raise t.error("values", f"a {kind} axis's values are relative sizes, above zero")
    s = t.table("set")
    if s is not None:
        for k in list(s.data):
            s.read.add(k)
        a.set = dict(s.data)
    return a


@dataclass
class Design:
    type: str = "product"
    n: int = None
    seed: int = 1


def _design(t):
    if t is None:
        return Design()
    d = Design(t.get("type", "product", str), t.get("n", None, int), t.get("seed", 1, int))
    if d.type not in DESIGNS:
        raise t.error("type", f"{d.type!r} is not one of {', '.join(DESIGNS)}")
    if d.type == "product":
        if d.n is not None:
            raise t.error("n", "is for sampled designs; a product has every combination")
    elif d.n is None or d.n < 1:
        raise t.error("n", f"a {d.type} design needs the number of samples, n >= 1")
    return d


@dataclass
class Campaign:
    """A campaign file, read: where it is, its base case, axes and design."""
    path: str
    root: str
    base: str = None
    template: str = None
    quick: bool = False
    prepare: str = None
    directory: str = "points"
    links: list = None
    axes: list = field(default_factory=list)
    design: Design = field(default_factory=Design)
    run: object = None
    qois: list = field(default_factory=list)
    continuation: object = None

    @property
    def points_dir(self):
        return os.path.join(self.root, self.directory)

    @property
    def base_dir(self):
        return os.path.dirname(self.base_input)

    @property
    def base_input(self):
        if self.template is not None:
            return os.path.join(self.root, self.directory, "_base", "input.toml")
        return os.path.join(self.root, self.base)

    def axis(self, name):
        for a in self.axes:
            if a.name == name:
                return a
        raise KeyError(name)


SECTIONS = []  # functions (campaign, top-level Table) reading further sections, registered by the modules that use them


def load(path):
    """Reads a campaign file: every key checked, unknown keys an error."""
    path = os.path.abspath(path)
    try:
        data = tomlio.load(path)
    except (OSError, ValueError) as e:
        raise CampaignError(str(e)) from None
    top = Table(data, "", path)
    c = Campaign(path, os.path.dirname(path))
    c.base = top.get("base", None, str)
    c.template = top.get("template", None, str)
    if (c.base is None) == (c.template is None):
        raise CampaignError(f"{path}: give base (an input file) or template (a mallard new template)")
    c.quick = top.get("quick", False, bool)
    if c.quick and c.template is None:
        raise top.error("quick", "goes with template")
    c.prepare = top.get("prepare", None, str)
    c.directory = top.get("directory", "points", str)
    c.links = top.get("links", None, list)
    if c.links is not None and not all(isinstance(x, str) for x in c.links):
        raise top.error("links", "must be a list of file names or patterns")
    c.axes = [_axis(t) for t in top.tables("axis")]
    if not c.axes:
        raise CampaignError(f"{path}: no [[axis]]")
    seen = set()
    for a in c.axes:
        if a.name in seen:
            raise CampaignError(f"{path}: two axes named {a.name!r}")
        seen.add(a.name)
    c.design = _design(top.table("design"))
    for a in c.axes:
        if a.range is not None:
            if c.design.type == "product" and a.n is None:
                raise CampaignError(f"{path}: axis {a.name!r}: a range needs n in a product design")
            if c.design.type != "product" and a.n is not None:
                raise CampaignError(f"{path}: axis {a.name!r}: a {c.design.type} design samples the range; "
                                    "leave n out")
    if c.design.type != "product" and not any(a.sampled for a in c.axes):
        raise CampaignError(f"{path}: a {c.design.type} design needs an axis with a range to sample")
    for section in SECTIONS:
        section(c, top)
    top.check_unused()
    return c


def unit_samples(design, d):
    """`design.n` points of the unit cube [0, 1)^d."""
    if design.type == "sobol":
        return sobol.points(design.n, d)
    rng = np.random.default_rng(design.seed)
    out = np.empty((design.n, d))
    for j in range(d):
        out[:, j] = (rng.permutation(design.n) + rng.random(design.n)) / design.n
    return out


def combinations(campaign):
    """The axis values of every point, in order: dicts of axis name to value."""
    fixed = [a for a in campaign.axes if not a.sampled]
    sampled = [a for a in campaign.axes if a.sampled]
    rows = [{}]
    if sampled:
        u = unit_samples(campaign.design, len(sampled))
        rows = [{a.name: float(a.from_unit(x)) for a, x in zip(sampled, r)} for r in u]
    for a in fixed:
        rows = [{**r, a.name: v} for r in rows for v in a.grid()]
    order = [a.name for a in campaign.axes]
    return [{k: r[k] for k in order} for r in rows]


def _resolve(value, variables, where):
    if isinstance(value, list):
        return [_resolve(v, variables, where) for v in value]
    if isinstance(value, dict):
        return {k: _resolve(v, variables, where) for k, v in value.items()}
    if not isinstance(value, str):
        return value
    try:
        if "{" in value:
            return template(value, variables)
        if not is_expression(value, variables):
            return value
        return expr.evaluate(value, variables)
    except expr.ExpressionError as e:
        raise CampaignError(f"{where}: {e}") from None


def is_expression(text, variables):
    """Whether a string of a `set` is arithmetic of the axes (`"0.2 / Re"`), which it is when it reads an axis or
    nothing but numbers, rather than a plain string (`"HLLC"`, `"mesh.msh"`)."""
    try:
        read = expr.names(text)
    except expr.ExpressionError:
        return False
    return bool(read & set(variables)) or (not read and not text.strip().isidentifier()
                                           and not text.replace(".", "").isalpha())


def template(text, variables):
    """`text` with each `{expression}` replaced by its value (`"mesh_{round(64 / h)}.msh"`)."""
    def value(m):
        v = expr.evaluate(m.group(1), variables)
        return repr(v) if isinstance(v, float) else str(v)
    return re.sub(r"\{([^{}]+)\}", value, text)


DEFAULT_SETTINGS = {}  # kind: function (axis, value, base input) -> {key: value}, for an axis without set


def settings(campaign, values, base=None):
    """The solver keys of a point and their values, in order: each axis's `set` (`{}` sets none, for an axis other
    axes' or the QoIs' expressions read), or without one the key the axis is named after (a mesh or time axis:
    the keys of the base input it scales)."""
    out = {}
    for a in campaign.axes:
        if a.set is None:
            if a.kind in DEFAULT_SETTINGS:
                out.update(DEFAULT_SETTINGS[a.kind](a, values[a.name], base or {}))
            else:
                out[a.name] = values[a.name]
            continue
        for key, v in a.set.items():
            out[key] = _resolve(v, values, f"{campaign.path}: axis {a.name!r}: set {key!r}")
    return out
