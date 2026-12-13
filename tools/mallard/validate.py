"""`mallard validate`: every published validation number, rerun and compared with its reference by one command.

Each case is a `[[case]]` of a `validate.toml` in its directory (`examples/<case>/validate.toml`): the runs, the
scripts that post-process them, and each metric with its reference and tolerance, as data
(docs/guide/validation.md). The front end, `mallard validate`, runs `python -m mallard.validate` with this package
and Mallard's data directory (MALLARD_DATA_DIR) and executable (MALLARD_EXECUTABLE).

A case's scripts report their metrics through `verdict`, which, run by hand, also compares them with the case's
tolerances; under `mallard validate` it hands them to the runner, which compares them.
"""
import argparse
import base64
import datetime
import glob
import html
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from . import _lib

FILE = "validate.toml"
REPORT = "validate.json"
METRICS_ENV = "MALLARD_VALIDATE_METRICS"
LAUNCHER_ENV = "MALLARD_VALIDATE_LAUNCHER"
KOKKOS_ENV = "MALLARD_VALIDATE_KOKKOS"
FIGURES = "figures"
IMAGE_TYPES = {".png": "image/png", ".svg": "image/svg+xml"}
REFERENCE_KINDS = ("exact", "theory", "experiment", "dns", "code", "cantera")
CASE_KEYS = {"name", "title", "validates", "reference", "reference_kind", "tags", "dim", "ranks", "cost",
             "cpu_minutes", "gpu_hours", "docs", "run", "post", "metric", "reduced"}
REDUCED_KEYS = {"cost", "cpu_minutes", "run", "post", "metric"}
METRIC_KEYS = {"name", "quantity", "unit", "reference", "abs", "rel", "min", "max"}
RUN_KEYS = {"input", "set"}


class CaseError(ValueError):
    """A validate.toml that does not describe its cases as docs/guide/validation.md says."""


def data_dir():
    """Mallard's data directory (examples, tools): MALLARD_DATA_DIR, else the source tree of this package."""
    return os.environ.get("MALLARD_DATA_DIR") or os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _number(where, key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CaseError(f"{where}: {key} must be a number, not {value!r}")
    return float(value)


def _unknown(where, table, allowed):
    extra = sorted(set(table) - allowed)
    if extra:
        raise CaseError(f"{where}: unknown key{'s' if len(extra) > 1 else ''} {', '.join(extra)} "
                        f"(accepted: {', '.join(sorted(allowed))})")


def _metric(where, m):
    if not isinstance(m, dict):
        raise CaseError(f"{where}: each [[case.metric]] is a table")
    _unknown(where, m, METRIC_KEYS)
    for key in ("name", "quantity"):
        if not isinstance(m.get(key), str) or not m[key]:
            raise CaseError(f"{where}: {key} is required, as a string")
    where = f"{where} {m['name']}"
    for key in ("reference", "abs", "rel", "min", "max"):
        if key in m:
            _number(where, key, m[key])
    if not any(key in m for key in ("abs", "rel", "min", "max")):
        raise CaseError(f"{where}: give its tolerance: abs or rel (about a reference), or min or max")
    return dict(m)


def _runs(where, runs):
    out = []
    for r in runs:
        r = {"input": r} if isinstance(r, str) else r
        if not isinstance(r, dict) or not isinstance(r.get("input"), str):
            raise CaseError(f"{where}: each run is an input file, or a table with input (and set)")
        _unknown(where, r, RUN_KEYS)
        if not all(isinstance(s, str) and "=" in s for s in r.get("set", [])):
            raise CaseError(f"{where}: set is a list of \"KEY=VALUE\", as mallard --set takes")
        out.append({"input": r["input"], "set": list(r.get("set", []))})
    return out


def _posts(where, posts):
    if not all(isinstance(p, list) and p and all(isinstance(a, str) for a in p) for p in posts):
        raise CaseError(f"{where}: post is a list of commands, each a list of strings: the script and its arguments")
    return [list(p) for p in posts]


def _variant(where, c):
    """The runs, scripts, metrics and cost of a case, or of its reduced variant."""
    metrics = [_metric(where, m) for m in c.get("metric", [])]
    if not metrics:
        raise CaseError(f"{where}: no [[case.metric]]")
    names = [m["name"] for m in metrics]
    if len(set(names)) != len(names):
        raise CaseError(f"{where}: metric names repeat: {', '.join(sorted(n for n in set(names) if names.count(n) > 1))}")
    if not c.get("run") and not c.get("post"):
        raise CaseError(f"{where}: give run (the input files, in the order they run) or post (scripts that run "
                        f"them with mallard.validate.run)")
    return {"run": _runs(where, c.get("run", [])), "post": _posts(where, c.get("post", [])), "metric": metrics,
            "cost": c.get("cost", ""), "cpu_minutes": c.get("cpu_minutes"), "gpu_hours": c.get("gpu_hours")}


def load(path):
    """The cases of a validate.toml, each a dict: name, title, validates, reference, reference_kind, tags, dim,
    ranks, docs, directory, full (runs, scripts, metrics, cost) and reduced (the same, or None). Raises CaseError
    when the file is not as docs/guide/validation.md describes."""
    with open(path, "rb") as f:
        doc = tomllib.load(f)
    _unknown(path, doc, {"case"})
    out = []
    for c in doc.get("case", []):
        where = f"{path}: case {c.get('name', '?')}"
        _unknown(where, c, CASE_KEYS)
        for key in ("name", "title", "validates", "reference"):
            if not isinstance(c.get(key), str) or not c[key]:
                raise CaseError(f"{where}: {key} is required, as a string")
        if c.get("reference_kind") not in REFERENCE_KINDS:
            raise CaseError(f"{where}: reference_kind is one of {', '.join(REFERENCE_KINDS)}")
        if c.get("dim") not in (2, 3):
            raise CaseError(f"{where}: dim is 2 or 3, the solver it runs on")
        full = _variant(where, c)
        if full["cpu_minutes"] is None and full["gpu_hours"] is None:
            raise CaseError(f"{where}: give its cost: cpu_minutes, or gpu_hours for a case that needs GPUs")
        reduced = None
        if "reduced" in c:
            _unknown(f"{where} reduced", c["reduced"], REDUCED_KEYS)
            reduced = _variant(f"{where} reduced", {**{k: c[k] for k in ("run", "post", "metric") if k in c},
                                                    "cost": "", "cpu_minutes": None, **c["reduced"]})
            if reduced["cpu_minutes"] is None:
                raise CaseError(f"{where} reduced: give its cost in cpu_minutes: it is the variant a CPU runs")
        elif full["gpu_hours"] is not None:
            raise CaseError(f"{where}: a case that needs GPUs has a [case.reduced] variant a CPU runs")
        out.append({"name": c["name"], "title": c["title"], "validates": c["validates"], "reference": c["reference"],
                    "reference_kind": c["reference_kind"], "tags": list(c.get("tags", [])), "dim": c["dim"],
                    "ranks": int(c.get("ranks", 1)), "docs": list(c.get("docs", [])),
                    "directory": os.path.dirname(os.path.abspath(path)), "full": full, "reduced": reduced})
    return out


def cases(root=None):
    """Every case of the validate.toml files under ROOT (default: the data directory), in the order of their
    names. Raises CaseError for a malformed file or a name used twice."""
    root = root or data_dir()
    out = []
    for path in sorted(glob.glob(os.path.join(root, "examples", "*", FILE)) +
                       glob.glob(os.path.join(root, "validation", "*", FILE))):
        out += load(path)
    seen = {}
    for c in out:
        if c["name"] in seen:
            raise CaseError(f"case {c['name']} is in both {seen[c['name']]} and {c['directory']}")
        seen[c["name"]] = c["directory"]
    return sorted(out, key=lambda c: c["name"])


def variant(case, reduced=False):
    """The variant of a case that runs: with `reduced`, its reduced variant, else (a case that runs on a CPU as
    it is) the case itself."""
    return (case["reduced"] or case["full"]) if reduced else case["full"]


def tolerance(m):
    """A metric's tolerance as text: `within 0.001`, `within 0.02 relative`, `<= 1e-10`, `0.2 to 0.3`."""
    parts = []
    if "abs" in m:
        parts.append(f"within {m['abs']:g}")
    if "rel" in m:
        parts.append(f"within {m['rel']:g} relative")
    if "min" in m and "max" in m:
        parts.append(f"{m['min']:g} to {m['max']:g}")
    elif "min" in m:
        parts.append(f">= {m['min']:g}")
    elif "max" in m:
        parts.append(f"<= {m['max']:g}")
    return ", ".join(parts)


def compare(m, value, reference=None):
    """Whether a metric's value is within its tolerance, and the reference it was compared with (the case's,
    else the script's). A NaN never passes; abs and rel need a reference."""
    ref = m.get("reference", reference)
    if value is None or math.isnan(value):
        return False, ref
    ok = True
    if "abs" in m or "rel" in m:
        if ref is None:
            return False, ref
        if "abs" in m:
            ok &= abs(value - ref) <= m["abs"]
        if "rel" in m:
            ok &= abs(value - ref) <= m["rel"] * abs(ref)
    if "min" in m:
        ok &= value >= m["min"]
    if "max" in m:
        ok &= value <= m["max"]
    return bool(ok), ref


def _normalize(metrics):
    out = {}
    for name, v in metrics.items():
        if isinstance(v, (tuple, list)):
            out[name] = {"value": float(v[0]), "reference": float(v[1])}
        else:
            out[name] = {"value": float(v), "reference": None}
    return out


def _row(m, measured):
    ok, ref = compare(m, measured["value"], measured["reference"]) if measured else (False, None)
    return {"name": m["name"], "quantity": m["quantity"], "unit": m.get("unit", ""),
            "value": measured["value"] if measured else None, "reference": ref, "tolerance": tolerance(m),
            "pass": ok}


def _print_rows(rows, out=None):
    out = out or sys.stdout
    width = max(len(r["name"]) for r in rows)
    for r in rows:
        value = "missing" if r["value"] is None else f"{r['value']:.6g}"
        ref = "" if r["reference"] is None else f"  reference {r['reference']:.6g}"
        unit = f" {r['unit']}" if r["unit"] else ""
        print(f"  {r['name']:<{width}}  {value}{unit}{ref}  ({r['tolerance']})  {'PASS' if r['pass'] else 'FAIL'}",
              file=out)


def verdict(directory, metrics):
    """Reports the metrics a case's script measured: {name: value}, or {name: (value, reference)} for a
    reference the script computes (an exact solution of the input's parameters). Under `mallard validate`,
    hands them to the runner and returns 0; run by hand, compares them with the tolerances of DIRECTORY's
    validate.toml (the full variant of the case that names them), prints each, and returns 1 if one fails."""
    measured = _normalize(metrics)
    if os.environ.get(METRICS_ENV):
        with open(os.environ[METRICS_ENV], "a") as f:
            f.write(json.dumps(measured) + "\n")
        return 0
    specs = {m["name"]: m for c in load(os.path.join(directory, FILE)) for m in c["full"]["metric"]}
    unknown = sorted(set(measured) - set(specs))
    if unknown:
        raise CaseError(f"{os.path.join(directory, FILE)} has no metric {', '.join(unknown)}")
    rows = [_row(specs[name], measured[name]) for name in measured]
    _print_rows(rows)
    return 0 if all(r["pass"] for r in rows) else 1


def run(directory, text=None, input="input.toml", log="log.txt"):
    """Runs mallard -i INPUT in DIRECTORY (made if missing), first writing TEXT to it if given, for a case's
    script that makes its own runs (resolutions, variants). Under `mallard validate` the run takes its launcher
    and Kokkos options; by hand, set them in MALLARD_VALIDATE_LAUNCHER ("mpirun -n 2") and
    MALLARD_VALIDATE_KOKKOS ("--kokkos-num-threads=4"). A run that finished with the same input is not run
    again. Returns the directory; raises RuntimeError, with the log's last error, if the run fails."""
    directory = os.path.abspath(directory)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, input)
    done = os.path.join(directory, f".{input}.done")
    if text is not None:
        if os.path.exists(done) and open(path).read() == text:
            return directory
        with open(path, "w") as f:
            f.write(text)
    if os.path.exists(done):
        os.remove(done)
    argv = (shlex.split(os.environ.get(LAUNCHER_ENV, "")) + [_lib.executable(), "-i", input] +
            shlex.split(os.environ.get(KOKKOS_ENV, "")))
    with open(os.path.join(directory, log), "w") as f:
        status = subprocess.run(argv, cwd=directory, stdout=f, stderr=subprocess.STDOUT).returncode
    if status != 0:
        raise RuntimeError(f"{shlex.join(argv)} in {directory} failed (exit status {status}): "
                           f"{_last_error(os.path.join(directory, log))}")
    with open(done, "w"):
        pass
    return directory


def figures():
    """The directory a case's script draws its figures in (made if missing): `figures` in the current directory,
    the case's directory under `mallard validate`. Its PNG and SVG files go into the report."""
    os.makedirs(FIGURES, exist_ok=True)
    return os.path.abspath(FIGURES)


def _version():
    try:
        return json.loads(subprocess.run([_lib.executable(), "version", "--format", "json"], capture_output=True,
                                         text=True, check=True).stdout)
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError, RuntimeError):
        return {}


def provenance(version, ranks, launcher, kokkos):
    """What produced a result: Mallard's version, commit and build, the hardware (the CPU or GPUs, never the
    host's name), the ranks and threads, and Python's version."""
    devices = version.get("devices", {})
    return {"mallard": version.get("mallard", {}), "build": version.get("build", {}),
            "solvers": version.get("dimensions", []), "devices": devices, "ranks": ranks,
            "launcher": launcher, "kokkos": kokkos, "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.machine()}"}


def _prepare(case, out):
    """A fresh copy of the case's directory in OUT/<name>: a run never writes into the source or install tree."""
    work = os.path.join(out, case["name"])
    if os.path.isdir(work):
        if not os.path.exists(os.path.join(work, REPORT)) and os.listdir(work):
            raise CaseError(f"{work} exists and is not a case directory of mallard validate: give another --output")
        shutil.rmtree(work)
    shutil.copytree(case["directory"], work, ignore=shutil.ignore_patterns("__pycache__"))
    return work


def _step(argv, cwd, env, log):
    start = time.monotonic()
    with open(log, "a") as f:
        f.write("$ " + shlex.join(argv) + "\n")
        f.flush()
        status = subprocess.run(argv, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    return {"command": shlex.join(argv), "status": status, "seconds": round(time.monotonic() - start, 3)}


def _last_error(log):
    """The last line of the log that names an error, with the indented lines that follow it (a Diagnostic's
    details), else its last line."""
    lines = [line.rstrip() for line in open(log) if line.strip()]
    starts = [i for i, line in enumerate(lines) if "error" in line.lower()]
    if not starts:
        return lines[-1].strip() if lines else "no output"
    out = [lines[starts[-1]].strip()]
    for line in lines[starts[-1] + 1:starts[-1] + 4]:
        if not line.startswith(" "):
            break
        out.append(line.strip())
    return " ".join(out)


def run_case(case, reduced, out, ranks=None, launcher=None, kokkos=(), version=None, echo=print):
    """Runs a case (its reduced variant with `reduced`) in OUT/<name>: its runs, its scripts and the
    comparison of every metric. Writes OUT/<name>/validate.json and validate.html, and returns the report."""
    v = variant(case, reduced)
    work = _prepare(case, out)
    ranks = ranks or case["ranks"]
    if launcher is None:
        launcher = f"mpirun -n {ranks}" if ranks > 1 else ""
    log = os.path.join(work, "validate.log")
    metrics_file = os.path.join(work, "metrics.jsonl")
    env = dict(os.environ)
    env[METRICS_ENV] = metrics_file
    env[LAUNCHER_ENV] = launcher
    env[KOKKOS_ENV] = shlex.join(kokkos)
    env["PYTHONPATH"] = os.pathsep.join([os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                         os.path.join(data_dir(), "validation")] +
                                        ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    started = datetime.datetime.now(datetime.timezone.utc)
    clock = time.monotonic()
    steps, error = [], None
    for r in v["run"]:
        argv = shlex.split(launcher) + [_lib.executable(), "-i", r["input"]]
        for s in r["set"]:
            argv += ["--set", s]
        steps.append(_step(argv + list(kokkos), work, env, log))
        echo(f"  run {r['input']}: {steps[-1]['seconds']:.1f} s" + ("" if steps[-1]["status"] == 0 else
                                                                   f", exit status {steps[-1]['status']}"))
        if steps[-1]["status"] != 0:
            error = f"the run of {r['input']} failed (exit status {steps[-1]['status']}): {_last_error(log)}; see {log}"
            break
    if error is None:
        for p in v["post"]:
            steps.append(_step([sys.executable] + p, work, env, log))
            if steps[-1]["status"] != 0:
                error = f"{p[0]} failed (exit status {steps[-1]['status']}): {_last_error(log)}; see {log}"
                break
    measured = {}
    if os.path.exists(metrics_file):
        for line in open(metrics_file):
            measured.update(json.loads(line))
    rows = [_row(m, measured.get(m["name"])) for m in v["metric"]]
    images = sorted(os.path.relpath(f, work) for f in glob.glob(os.path.join(work, FIGURES, "*"))
                    if os.path.splitext(f)[1] in IMAGE_TYPES)
    report = {"schema": "mallard-validate", "version": 1, "case": case["name"], "title": case["title"],
              "variant": "reduced" if reduced and case["reduced"] else "full", "reference": case["reference"],
              "result": "pass" if error is None and all(r["pass"] for r in rows) else "fail", "error": error,
              "metrics": rows, "figures": images, "steps": steps, "started": started.isoformat(timespec="seconds"),
              "seconds": round(time.monotonic() - clock, 3),
              "provenance": provenance(version if version is not None else _version(), ranks, launcher,
                                       list(kokkos))}
    with open(os.path.join(work, REPORT), "w") as f:
        json.dump(report, f, indent=1)
    with open(os.path.join(work, "validate.html"), "w") as f:
        f.write(html_report(report, work))
    return report


def html_report(report, directory=None):
    """The report of a case as one self-contained HTML page: the verdict, each metric, its figures (read from
    DIRECTORY) and the provenance."""
    e = html.escape
    pictures = ""
    for name in report.get("figures", []) if directory else []:
        with open(os.path.join(directory, name), "rb") as f:
            data = base64.b64encode(f.read()).decode()
        mime = IMAGE_TYPES[os.path.splitext(name)[1]]
        pictures += f'<figure><img style="max-width:100%" src="data:{mime};base64,{data}"><figcaption>{e(name)}' \
                    f'</figcaption></figure>'
    pictures = f"<h2>Figures</h2>{pictures}" if pictures else ""
    def number(x):
        return "missing" if x is None else f"{x:.6g}"

    rows = "".join(
        f"<tr><td>{e(r['name'])}</td><td>{e(r['quantity'])}</td><td>{number(r['value'])} {e(r['unit'])}</td>"
        f"<td>{'' if r['reference'] is None else number(r['reference'])}</td><td>{e(r['tolerance'])}</td>"
        f"<td class={'pass' if r['pass'] else 'fail'}>{'PASS' if r['pass'] else 'FAIL'}</td></tr>"
        for r in report["metrics"])
    prov = e(json.dumps(report["provenance"], indent=1))
    steps = "".join(f"<tr><td><code>{e(s['command'])}</code></td><td>{s['status']}</td><td>{s['seconds']:.1f} s</td>"
                    f"</tr>" for s in report["steps"])
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>mallard validate {e(report['case'])}</title>
<style>body{{font-family:sans-serif;margin:2em}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;
padding:4px 8px;text-align:left}}.pass{{color:#1a7f37}}.fail{{color:#cf222e}}</style></head><body>
<h1>{e(report['title'])} ({e(report['case'])}, {e(report['variant'])}): {report['result'].upper()}</h1>
<p>Reference: {e(report['reference'])}. Started {e(report['started'])}, {report['seconds']:.1f} s.</p>
{f"<p class=fail>{e(report['error'])}</p>" if report['error'] else ""}
<table><tr><th>Metric</th><th>Quantity</th><th>Value</th><th>Reference</th><th>Tolerance</th><th></th></tr>
{rows}</table>
{pictures}
<h2>Steps</h2><table><tr><th>Command</th><th>Exit status</th><th>Time</th></tr>{steps}</table>
<h2>Provenance</h2><pre>{prov}</pre></body></html>
"""


def describe(case):
    """A case as `--list --format json` prints it."""
    def cost(v):
        return {"text": v["cost"], "cpu_minutes": v["cpu_minutes"], "gpu_hours": v["gpu_hours"]}

    def metrics(v):
        return [{**m, "tolerance": tolerance(m)} for m in v["metric"]]

    out = {k: case[k] for k in ("name", "title", "validates", "reference", "reference_kind", "tags", "dim",
                                 "ranks", "docs")}
    out["directory"] = case["directory"]
    out["cost"] = cost(case["full"])
    out["metrics"] = metrics(case["full"])
    out["reduced"] = None if case["reduced"] is None else {"cost": cost(case["reduced"]),
                                                            "metrics": metrics(case["reduced"])}
    out["runs_on_cpu"] = case["full"]["gpu_hours"] is None
    return out


def _cost_text(v):
    if v["gpu_hours"] is not None:
        return f"{v['gpu_hours']:g} GPU-hours"
    return f"{v['cpu_minutes']:g} CPU-minutes"


def print_list(selected, out=None):
    out = out or sys.stdout
    for c in selected:
        full = c["full"]
        if c["reduced"]:
            reduced = f"reduced variant: {_cost_text(c['reduced'])}"
        else:
            reduced = "runs on a CPU as it is" if full["gpu_hours"] is None else ""
        print(f"{c['name']}  ({c['dim']}D, {_cost_text(full)}; {reduced})", file=out)
        print(f"  {c['title']}: {c['validates']}", file=out)
        print(f"  reference ({c['reference_kind']}): {c['reference']}", file=out)
        if c["tags"]:
            print(f"  tags: {', '.join(c['tags'])}", file=out)
        width = max(len(m["name"]) for m in full["metric"])
        for m in full["metric"]:
            ref = f", reference {m['reference']:g}" if "reference" in m else ""
            unit = f" [{m['unit']}]" if m.get("unit") else ""
            print(f"    {m['name']:<{width}}  {m['quantity']}{unit}: {tolerance(m)}{ref}", file=out)
        print(file=out)
    print(f"{len(selected)} case{'s' if len(selected) != 1 else ''}; mallard validate CASE runs one", file=out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mallard validate", description="Run validation cases and compare each "
                                 "published number with its reference (see mallard validate --help).")
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--tag", action="append", default=[])
    ap.add_argument("--dim", type=int, choices=(2, 3))
    ap.add_argument("--reduced", action="store_true")
    ap.add_argument("--ranks", type=int)
    ap.add_argument("--launcher")
    ap.add_argument("--output", default="validation")
    ap.add_argument("--format", choices=("text", "json"), default="text")
    args, kokkos = ap.parse_known_args(argv)
    bad = [a for a in kokkos if not a.startswith("--kokkos-")]
    if bad:
        ap.error(f"unknown option {bad[0]}")
    try:
        everything = cases()
    except CaseError as err:
        print(f"mallard validate: {err}", file=sys.stderr)
        return 1
    by_name = {c["name"]: c for c in everything}
    unknown = [n for n in args.cases if n not in by_name]
    if unknown:
        print(f"mallard validate: no case {', '.join(unknown)} (mallard validate --list lists them)",
              file=sys.stderr)
        return 2
    selected = [by_name[n] for n in args.cases]
    if args.all or args.tag:
        selected += [c for c in everything if c not in selected and
                     (args.all or set(args.tag) & set(c["tags"]))]
    if args.dim:
        selected = [c for c in selected if c["dim"] == args.dim]
    if args.list:
        shown = selected or [c for c in everything if not args.dim or c["dim"] == args.dim]
        if args.format == "json":
            json.dump({"schema": "mallard-validate-list", "version": 1, "cases": [describe(c) for c in shown]},
                      sys.stdout, indent=1)
            print()
        else:
            print_list(shown)
        return 0
    if not selected:
        print("mallard validate: name a case, or give --all, --tag or --list", file=sys.stderr)
        return 2
    if args.ranks is not None and args.ranks < 1:
        print("mallard validate: --ranks takes a positive number", file=sys.stderr)
        return 2
    version = _version()
    installed = set(version.get("dimensions", []))
    out = os.path.abspath(args.output)
    os.makedirs(out, exist_ok=True)
    text = args.format == "text"
    echo = print if text else (lambda *a, **k: None)
    reports = []
    for c in selected:
        v = variant(c, args.reduced)
        if installed and c["dim"] not in installed:
            reports.append({"case": c["name"], "result": "skipped",
                            "error": f"needs the {c['dim']}D solver, which this install does not have"})
            echo(f"{c['name']}: SKIPPED ({reports[-1]['error']})")
            continue
        if args.reduced and v["gpu_hours"] is not None:
            reports.append({"case": c["name"], "result": "skipped", "error": "needs GPUs and has no reduced variant"})
            echo(f"{c['name']}: SKIPPED ({reports[-1]['error']})")
            continue
        echo(f"{c['name']}{' (reduced)' if args.reduced and c['reduced'] else ''}: {c['title']}")
        r = run_case(c, args.reduced, out, args.ranks, args.launcher, kokkos, version, echo)
        reports.append(r)
        if text:
            _print_rows(r["metrics"])
            if r["error"]:
                print(f"  {r['error']}")
            print(f"{c['name']}: {r['result'].upper()} in {r['seconds']:.1f} s; report "
                  f"{os.path.join(out, c['name'], REPORT)}")
    passed = all(r["result"] == "pass" for r in reports)
    if args.format == "json":
        json.dump({"schema": "mallard-validate", "version": 1, "result": "pass" if passed else "fail",
                   "cases": reports}, sys.stdout, indent=1)
        print()
    elif len(reports) > 1:
        n = sum(r["result"] == "pass" for r in reports)
        print(f"{n} of {len(reports)} cases passed")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
