"""campaign.toml: its strict reader, its axes and its designs."""
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from . import expr, keys, sobol, tomlio


class CampaignError(ValueError):
    """An error in a campaign file or in what it asks for: its message, and where it is when it is in the file
    (the file, the table, `axis[1]`, the key, and the key's line)."""

    def __init__(self, message, file=None, section=None, key=None, errors=None):
        self.errors = errors or [{"file": file, "section": section, "key": key, "line": None, "message": message}]
        super().__init__("; ".join(_text(e) for e in self.errors))

    def json(self):
        """The errors, each with the line of its key in the file where it can be found."""
        texts = {}
        out = []
        for e in self.errors:
            e = dict(e)
            if e["line"] is None and e["file"] and e["section"] is not None:
                if e["file"] not in texts:
                    try:
                        with open(e["file"]) as f:
                            texts[e["file"]] = f.read()
                    except OSError:
                        texts[e["file"]] = ""
                e["line"] = tomlio.locate(texts[e["file"]], e["section"], e["key"])
            out.append(e)
        return out


    def at(self, file, section, key=None):
        """The error placed where it is not already."""
        return CampaignError(None, errors=[{**e, "file": e["file"] or file,
                                            "section": section if e["section"] is None else e["section"],
                                            "key": key if e["section"] is None else e["key"]} for e in self.errors])


def _text(e):
    where = ".".join(x for x in (e["section"], e["key"]) if x)
    return ": ".join(x for x in (e["file"], where, e["message"]) if x)


class Table:
    """A table of the campaign file whose keys are read through it, so that keys nobody read are errors. Each
    key's type, default and requirement are those keys.py declares for it."""

    def __init__(self, data, where, path, section=""):
        self.data = data
        self.where = where
        self.path = path
        self.section = section
        self.read = set()
        self.children = []

    def _name(self, key):
        return f"{self.where}.{key}" if self.where else key

    def error(self, key, message):
        return CampaignError(message, self.path, self.where, key)

    def has(self, key):
        return key in self.data

    def get(self, key):
        decl = keys.BY_PATH[f"{self.section}.{key}" if self.section else key]
        value = self.value(key, decl.python_types, decl.default, decl.required)
        if decl.values is not None and value is not None and value not in decl.values:
            raise self.error(key, f"{value!r} is not one of {', '.join(decl.values)}")
        return value

    def value(self, key, types, default=None, required=False):
        """A key of a table of names the file chooses (`weights`), of these types."""
        self.read.add(key)
        if key not in self.data:
            if required:
                raise self.error(key, "is required")
            return list(default) if isinstance(default, list) else default
        value = self.data[key]
        if not isinstance(value, types) or (isinstance(value, bool) and bool not in types):
            names = " or ".join(t.__name__ for t in types)
            raise self.error(key, f"must be {names}, not {type(value).__name__}")
        return value

    def table(self, key):
        value = self.get(key)
        if value is None:
            return None
        t = Table(value, self._name(key), self.path, f"{self.section}.{key}" if self.section else key)
        self.children.append(t)
        return t

    def tables(self, key):
        value = self.get(key)
        if value is None:
            return []
        out = []
        for i, v in enumerate(value):
            if not isinstance(v, dict):
                raise self.error(key, "must be an array of tables")
            t = Table(v, f"{self._name(key)}[{i}]", self.path, key)
            self.children.append(t)
            out.append(t)
        return out

    def unused(self):
        """(table, key) of every key of this table and the tables in it that nobody read."""
        return [(self.where, k) for k in self.data if k not in self.read] + [u for c in self.children
                                                                              for u in c.unused()]

    def check_unused(self):
        unused = self.unused()
        if unused:
            raise CampaignError(None, errors=[{"file": self.path, "section": where, "key": k, "line": None,
                                               "message": "unknown key"} for where, k in unused])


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
    name = t.get("name")
    if not name.replace("_", "a").replace(".", "a").replace("[", "a").replace("]", "a").isalnum():
        raise t.error("name", f"{name!r}: letters, digits, _ and (for a solver key) . and [] only")
    kind = t.get("kind")
    a = Axis(name, kind)
    a.values = t.get("values")
    rng = t.get("range")
    a.n = t.get("n")
    a.spacing = t.get("spacing")
    if (a.values is None) == (rng is None):
        raise t.error("range" if a.values is not None else None,
                      "give values or range" + (", not both" if a.values is not None else ""))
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
    a.command = t.get("command")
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
    d = Design(t.get("type"), t.get("n"), t.get("seed"))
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
    except OSError as e:
        raise CampaignError(f"cannot read it: {e.strerror}", path) from None
    except ValueError as e:
        err = CampaignError(str(e).removeprefix(f"{path}: "), path)
        line = re.search(r"\(at line (\d+)", str(e))
        err.errors[0]["line"] = int(line.group(1)) if line else None
        raise err from None
    top = Table(data, "", path)
    c = Campaign(path, os.path.dirname(path))
    c.base = top.get("base")
    c.template = top.get("template")
    if (c.base is None) == (c.template is None):
        raise top.error("template" if c.base is not None else "base",
                        "give base (an input file) or template (a mallard new template)"
                        + (", not both" if c.base is not None else ""))
    c.quick = top.get("quick")
    if c.quick and c.template is None:
        raise top.error("quick", "goes with template")
    c.prepare = top.get("prepare")
    c.directory = top.get("directory")
    c.links = top.get("links")
    if c.links is not None and not all(isinstance(x, str) for x in c.links):
        raise top.error("links", "must be a list of file names or patterns")
    tables = top.tables("axis")
    c.axes = [_axis(t) for t in tables]
    if not c.axes:
        raise CampaignError("no [[axis]]", path, "axis")
    seen = set()
    for a, t in zip(c.axes, tables):
        if a.name in seen:
            raise t.error("name", f"two axes named {a.name!r}")
        seen.add(a.name)
    design = top.table("design")
    c.design = _design(design)
    for a, t in zip(c.axes, tables):
        if a.range is not None:
            if c.design.type == "product" and a.n is None:
                raise t.error("n", f"axis {a.name!r}: a range needs n in a product design")
            if c.design.type != "product" and a.n is not None:
                raise t.error("n", f"axis {a.name!r}: a {c.design.type} design samples the range; leave n out")
    if c.design.type != "product" and not any(a.sampled for a in c.axes):
        raise design.error("type", f"a {c.design.type} design needs an axis with a range to sample")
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
    """`where`: (file, section, key) of the value, for its error."""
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
        raise CampaignError(str(e), *where) from None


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
    for i, a in enumerate(campaign.axes):
        if a.set is None:
            if a.kind in DEFAULT_SETTINGS:
                try:
                    out.update(DEFAULT_SETTINGS[a.kind](a, values[a.name], base or {}))
                except CampaignError as e:
                    raise e.at(campaign.path, f"axis[{i}]", "kind") from None
            else:
                out[a.name] = values[a.name]
            continue
        for key, v in a.set.items():
            out[key] = _resolve(v, values, (campaign.path, f"axis[{i}].set", key))
    return out


def origin(campaign, key):
    """(section, key) of the campaign file that sets a solver key: an axis's `set`, or the axis it is named by or
    scales (a mesh or time axis)."""
    for i, a in enumerate(campaign.axes):
        if (a.set is not None and key in a.set) or (a.set is None and a.name == key):
            return (f"axis[{i}].set", key) if a.set is not None else (f"axis[{i}]", "name")
    for i, a in enumerate(campaign.axes):
        if a.set is None and a.kind != "parameter":
            return f"axis[{i}]", "kind"
    return None, None
