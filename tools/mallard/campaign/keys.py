"""Every key of a campaign file: the one declaration the readers take each key's type, default and requirement
from (spec.Table refuses a key not declared here), that `mallard campaign keys` lists and that the tables of
docs/guide/campaigns.md are written from (tools/docs/campaign_keys.py). Standard library only, so that the docs
tool loads it without numpy."""
from dataclasses import dataclass

SCHEMA = "mallard-campaign-keys"
VERSION = 1

LAUNCHERS = ("local", "slurm", "pbs", "kubernetes")
SCHEDULERS = ("slurm", "pbs", "kubernetes")
KINDS = ("parameter", "mesh", "time")
DESIGNS = ("product", "latin-hypercube", "sobol")
SPACINGS = ("linear", "log")
REDUCTIONS = ("mean", "last", "min", "max", "rms", "std", "amplitude", "frequency")

PYTHON_TYPES = {"string": (str,), "integer": (int,), "number": (int, float), "bool": (bool,), "array": (list,),
                "table": (dict,)}


@dataclass(frozen=True)
class Key:
    """A key (or a table: `form` "table" or "array") of the campaign file, by its path without indices
    (`axis.range`, `run.launcher`)."""
    path: str
    type: str
    description: str  # Markdown, its links as paths of the repository
    default: object = None
    required: bool = False
    unset: str = None  # what leaving out a key without a default means
    values: tuple = None
    one_of: tuple = None  # give exactly one of these keys
    applies: dict = None  # {key path: [values] or True (the key is set)}: it means something only then
    default_by: tuple = None  # (key path, {value: default})
    form: str = None
    entries: str = None  # a table of names the file chooses: the type of each value
    expression: tuple = None  # a string of it is an expression of these

    @property
    def section(self):
        return self.path.rpartition(".")[0] if self.form is None else self.path

    @property
    def name(self):
        return self.path.rpartition(".")[2]

    @property
    def python_types(self):
        return tuple(t for part in self.type.split("|") for t in PYTHON_TYPES[part])


SECTIONS = {
    "": Key("", "table", "The campaign: its base case and where the points go", form="table"),
    "axis": Key("axis", "array", "An axis of the parameter space: its values or range, and the solver keys it "
                "sets", form="array"),
    "design": Key("design", "table", "How the axes are combined: every combination, or a sampled design",
                  form="table"),
    "run": Key("run", "table", "Where and how the points run", form="table"),
    "qoi": Key("qoi", "array", "A quantity of interest: one number per point, from a CSV file its run writes",
               form="array"),
    "continuation": Key("continuation", "table", "Each point starts from the final state of its nearest point",
                        form="table"),
}

_LOCAL = {"run.launcher": ["local"]}
_SCHEDULERS = {"run.launcher": list(SCHEDULERS)}

KEYS = [
    Key("base", "string", "The input file every point starts from", one_of=("base", "template")),
    Key("template", "string", "Instead of `base`: a [`mallard new`](docs/guide/cli.md#mallard-new) template, made "
        "once into `DIRECTORY/_base`", one_of=("base", "template")),
    Key("quick", "bool", "With `template`: its quick version", default=False, applies={"template": True}),
    Key("prepare", "string", "A shell command run once in the base case's directory before planning (e.g. making "
        "the mesh); it leaves a `.prepared` file there, and runs again once that file is deleted"),
    Key("directory", "string", "Where the point directories go", default="points"),
    Key("links", "array", "Files (or shell patterns) of the base case's directory each point links to; without it, "
        "the relative paths [`mallard files`](docs/guide/cli.md#mallard-files) lists for the base input (its mesh, "
        "tables, profiles)", unset="the files `mallard files` lists"),

    Key("axis.name", "string", "The axis (letters, digits and `_`, and `.` and `[]` for a solver key); also the "
        "solver key it sets when there is no `set` (`\"physics.mu\"`)", required=True),
    Key("axis.values", "array", "The values: numbers, strings or booleans", one_of=("axis.values", "axis.range")),
    Key("axis.range", "array", "Instead of `values`: `[low, high]`, with `n` points in a product design, or sampled "
        "by a sampled design", one_of=("axis.values", "axis.range")),
    Key("axis.n", "integer", "Points of a `range` in a product design, evenly spaced from `low` to `high` (by the "
        "logarithm with `\"log\"`); a sampled design takes no `n` here",
        applies={"axis.range": True, "design.type": ["product"]}),
    Key("axis.spacing", "string", "`\"log\"`: a range spaced (and sampled, and measured for continuation) by its "
        "logarithm", default="linear", values=SPACINGS, applies={"axis.range": True}),
    Key("axis.set", "table", "Solver keys and their values for this axis (`{}`: none, for an axis only other "
        "expressions read)", unset="the key `name`", entries="number|string|bool|array", expression=("axes",)),
    Key("axis.kind", "string",
        "`\"mesh\"` or `\"time\"`: a [refinement axis](docs/guide/campaigns.md#refinement-studies)",
        default="parameter", values=KINDS),
    Key("axis.command", "string", "A shell command run in each point's directory when it is written, e.g. to make "
        "its mesh, with `{...}` replaced as in `set`; it runs again only when its text changes", expression=("axes",)),

    Key("design.type", "string", "`\"product\"`: every combination of the axes' values. `\"latin-hypercube\"` or "
        "`\"sobol\"`: `n` samples of the `range` axes, times every combination of the `values` axes",
        default="product", values=DESIGNS),
    Key("design.n", "integer", "Samples of a sampled design", applies={"design.type": ["latin-hypercube", "sobol"]}),
    Key("design.seed", "integer", "The Latin hypercube's random seed (the same seed, the same design)", default=1,
        applies={"design.type": ["latin-hypercube"]}),

    Key("run.launcher", "string", "`\"local\"`, `\"slurm\"`, `\"pbs\"` or `\"kubernetes\"`", default="local",
        values=LAUNCHERS),
    Key("run.concurrency", "integer", "Points running (or jobs queued) at once", default=1),
    Key("run.retries", "integer", "Runs again of a failed point, from its newest restart file when it wrote one",
        default=0),
    Key("run.ranks", "integer", "MPI ranks per point, under `mpirun`", default=1, applies=_LOCAL),
    Key("run.mpirun", "string", "The MPI launcher command", default="mpirun", applies=_LOCAL),
    Key("run.threads", "integer", "`--kokkos-num-threads` of each point", unset="Kokkos's default", applies=_LOCAL),
    Key("run.args", "array", "More arguments for `mallard`", default=[], applies=_LOCAL),
    Key("run.script", "string", "The job script each point runs: a copy of one of the "
        "[job scripts](docs/guide/parallel.md#job-scripts) edited for the machine", applies=_SCHEDULERS),
    Key("run.submit_args", "array", "More arguments for `sbatch`, `qsub` or `kubectl`", default=[],
        applies=_SCHEDULERS),
    Key("run.job_prefix", "string", "Job names are `PREFIX-POINT`", default="mallard", applies=_SCHEDULERS),
    Key("run.container_root", "string", "The campaign directory's path in the container",
        applies={"run.launcher": ["kubernetes"]}),
    Key("run.poll", "number", "Seconds between checks of the running points",
        default_by=("run.launcher", {"local": 0.2, "slurm": 15.0, "pbs": 15.0, "kubernetes": 15.0})),

    Key("qoi.name", "string", "The QoI's column in the results table: letters, digits and `_`, not the name of an "
        "axis or of another QoI", required=True),
    Key("qoi.file", "string", "A CSV file a run writes, relative to its directory: forces, integrals, probes",
        required=True),
    Key("qoi.value", "string", "An expression of the file's columns and the axes, row by row (functions and "
        "`a if c else b` included), e.g. `\"(F_X_PRESSURE + F_X_VISCOUS) / 0.02\"`", required=True,
        expression=("columns", "axes")),
    Key("qoi.reduce", "string", "`mean`, `last`, `min`, `max`, `rms`, `std`, `amplitude` (half the peak-to-peak), "
        "`frequency` (of the largest spectral peak)", default="mean", values=REDUCTIONS),
    Key("qoi.window", "array", "`[start, end]`: times, `\"stationary\"` as the start (the end of the initial "
        "transient), `\"end\"` as the end", unset="the whole run"),
    Key("qoi.scale", "number|string", "Multiplies the result: a number or an expression of the axes (a frequency "
        "times D / U is a Strouhal number)", default=1, expression=("axes",)),

    Key("continuation.from", "string", "`\"nearest\"`: continue each point from its nearest point; `\"none\"`: start "
        "every point from the base input, as without the table", default="nearest", values=("nearest", "none")),
    Key("continuation.weights", "table", "A table of axis names and weights, at least 0: how much each axis counts "
        "in the distance (0: not at all)", unset="1 for every axis", entries="number"),
    Key("continuation.degree", "integer", "The remap's `degree`: of each source cell's least-squares polynomial",
        unset="2 (the remap's)"),
    Key("continuation.limiter", "string", "The remap's `limiter`: `\"bounds\"` (no new extrema) or `\"none\"`",
        unset="`\"bounds\"` (the remap's)", values=("bounds", "none")),
]

BY_PATH = {k.path: k for k in [*SECTIONS.values(), *KEYS] if k.path}


def toml(value):
    """A default as TOML text, as the solver's key catalog gives it."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, list):
        return "[" + ", ".join(toml(v) for v in value) + "]"
    return repr(value)


def entry(k):
    """The JSON of a key, in the members of `mallard list keys --format json` where they apply."""
    out = {"type": k.type, "section": k.path.rpartition(".")[0], "description": k.description,
           "docs": "docs/guide/campaigns.md#" + ANCHORS[k.section]}
    if k.form is not None:
        out["form"] = k.form
    if k.required:
        out["required"] = True
    if k.default is not None:
        out["default"] = toml(k.default)
    if k.default_by is not None:
        out["default_by"] = {"key": k.default_by[0], "defaults": {v: toml(d) for v, d in k.default_by[1].items()}}
    if k.unset is not None:
        out["unset"] = k.unset
    if k.values is not None:
        out["values"] = list(k.values)
    if k.one_of is not None:
        out["one_of"] = list(k.one_of)
    if k.applies is not None:
        out["applies"] = dict(k.applies)
        out["when"] = when(k.applies)
    if k.section == "run" and k.form is None:
        out["launchers"] = list((k.applies or {}).get("run.launcher", LAUNCHERS))
    if k.entries is not None:
        out["form"] = "named"
        out["entries"] = k.entries
    if k.expression is not None:
        out["expression"] = {"of": list(k.expression)}
    return out


def when(applies):
    """`applies` as the solver catalog's `when` text: `run.launcher = "slurm", "pbs" or "kubernetes"`."""
    parts = []
    for key, allowed in applies.items():
        if allowed is True:
            parts.append(f"{key} is set")
            continue
        quoted = [f'"{v}"' for v in allowed]
        parts.append(f"{key} = " + (quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " or " + quoted[-1]))
    return " and ".join(parts)


ANCHORS = {"": "the-campaign-file", "axis": "axes-axis", "design": "designs-design", "run": "running-run",
           "qoi": "quantities-of-interest-qoi", "continuation": "continuation"}


def catalog():
    """`mallard campaign keys --format json`: every table and key, by path."""
    keys = {}
    for name, table in SECTIONS.items():
        if name:
            keys[name] = entry(table)
        keys.update({k.path: entry(k) for k in KEYS if k.section == name})
    return {"schema": SCHEMA, "version": VERSION, "keys": keys}
