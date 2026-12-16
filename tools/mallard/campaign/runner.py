"""Running a campaign's points: launchers, each point's status from its run log, retries and resuming."""
import fcntl
import json
import math
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field

from .. import _lib
from . import points, spec

STATUS_FILE = "campaign.status.json"
LOG_FILE = "mallard.out"
DONE = "done"
FAILED = "failed"
RUNNING = "running"
PENDING = "pending"
WAITING = "waiting"


@dataclass
class RunConfig:
    launcher: str = "local"
    concurrency: int = 1
    ranks: int = 1
    mpirun: str = "mpirun"
    threads: int = None
    retries: int = 0
    args: list = field(default_factory=list)
    poll: float = 0.2


LAUNCHERS = {}  # name: class, registered by the modules that define them
CONFIG_READERS = []  # functions (config, [run] Table) reading launcher-specific keys


def _read_run(c, top):
    t = top.table("run")
    r = RunConfig()
    if t is not None:
        r.launcher = t.get("launcher")
        r.concurrency = t.get("concurrency")
        r.ranks = t.get("ranks")
        r.mpirun = t.get("mpirun")
        r.threads = t.get("threads")
        r.retries = t.get("retries")
        r.args = t.get("args")
        for key, low in (("concurrency", 1), ("ranks", 1), ("threads", 1), ("retries", 0)):
            if getattr(r, key) is not None and getattr(r, key) < low:
                raise t.error(key, f"must be at least {low}")
        if not all(isinstance(a, str) for a in r.args):
            raise t.error("args", "must be a list of strings")
        for reader in CONFIG_READERS:
            reader(r, t)
    c.run = r


spec.SECTIONS.append(_read_run)


def read_log(directory):
    """The records of a point's run log since its last start: (start, last progress, end), each None if absent."""
    path = os.path.join(directory, "mallard.jsonl")
    start = progress = end = None
    if not os.path.exists(path):
        return start, progress, end
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line being written
            kind = r.get("type")
            if kind == "start":
                start, progress, end = r, None, None
            elif kind == "progress":
                progress = r
            elif kind == "end":
                end = r
    return start, progress, end


def finished(end):
    return end is not None and (end.get("outcome") == "finished"
                                or (end.get("outcome") == "stopped" and end.get("cause") == "trigger"))


def read_status(directory):
    try:
        with open(os.path.join(directory, STATUS_FILE)) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def write_status(directory, record):
    tmp = os.path.join(directory, STATUS_FILE + ".partial")
    with open(tmp, "w") as f:
        json.dump(record, f, indent=1)
        f.write("\n")
    os.replace(tmp, os.path.join(directory, STATUS_FILE))


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def point_status(point, launcher=None):
    """`done`, `failed`, `running` or `pending` (summary tells `waiting` from it), with the status file's record and
    the run log's end record."""
    record = read_status(point.directory)
    _, progress, end = read_log(point.directory)
    if record.get("state") == RUNNING:
        live = launcher.alive(record) if launcher is not None else (
            record.get("pid") is not None and _alive(record["pid"]))
        if live:
            return RUNNING, record, progress, end
    if finished(end):
        return DONE, record, progress, end
    if end is not None or record.get("attempts"):
        return FAILED, record, progress, end
    return PENDING, record, progress, end


class LocalLauncher:
    """Each point a process on this machine, `mpirun -n RANKS` in front when ranks > 1."""

    def __init__(self, config):
        self.config = config

    def argv(self, point, restart):
        a = [_lib.executable(), "-i", "input.toml"]
        if restart:
            a += ["--restart", restart]
        if self.config.threads is not None:
            a.append(f"--kokkos-num-threads={self.config.threads}")
        a += self.config.args
        if self.config.ranks > 1:
            a = shlex.split(self.config.mpirun) + ["-n", str(self.config.ranks)] + a
        return a

    def start(self, point, restart):
        argv = self.argv(point, restart)
        log = open(os.path.join(point.directory, LOG_FILE), "a")
        log.write(f"$ {shlex.join(argv)}\n")
        log.flush()
        proc = subprocess.Popen(argv, cwd=point.directory, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        log.close()
        return {"pid": proc.pid, "argv": argv}, proc

    def poll(self, handle):
        """None while running, else the exit status."""
        return handle.poll()

    def alive(self, record):
        return record.get("pid") is not None and _alive(record["pid"])


LAUNCHERS["local"] = LocalLauncher

READY_HOOKS = []  # functions (campaign, point, statuses) -> True, False (not yet) or a reason it never will be
LAUNCH_HOOKS = []  # functions (campaign, point) run just before a fresh start of a point (e.g. to set its source)


class Lock:
    """One driver per campaign directory at a time."""

    def __init__(self, directory):
        os.makedirs(directory, exist_ok=True)
        self.f = open(os.path.join(directory, ".campaign.lock"), "w")

    def __enter__(self):
        try:
            fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise spec.CampaignError(f"another driver is running this campaign ({self.f.name})") from None
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def _restart_of(end):
    last = (end or {}).get("last_restart")
    return "latest" if last else None


def event_text(e):
    """The line `run` prints for an event, or None (progress)."""
    kind, name = e["type"], e.get("point")
    if kind == "started":
        return f"started  {name} (attempt {e['attempt']}{', from ' + e['restart'] if e['restart'] else ''})"
    if kind == "finished":
        return f"finished {name}"
    if kind == "failed":
        if e.get("error"):
            return f"failed   {name}: {e['error']}"
        return f"failed   {name}: {e['outcome'] or 'no end record'}" + (f" ({e['reason']})" if e["reason"] else "")
    if kind == "skipped":
        return f"skipped  {name}: {e['reason']}"
    return None


def _print(e):
    text = event_text(e)
    if text is not None:
        print(text, file=sys.stderr, flush=True)


class LogTail:
    """The newest progress record of each point's run log, read from where the last read stopped."""

    def __init__(self):
        self.offsets = {}
        self.last = {}

    def progress(self, directory):
        path = os.path.join(directory, "mallard.jsonl")
        last = self.last.get(directory)
        try:
            with open(path) as f:
                f.seek(self.offsets.get(directory, 0))
                for line in iter(f.readline, ""):
                    if not line.endswith("\n"):
                        break  # a line being written: read again next time
                    self.offsets[directory] = f.tell()
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("type") == "progress":
                        last = r
        except OSError:
            pass
        self.last[directory] = last
        return last


PROGRESS_INTERVAL = 1.0  # seconds between two progress events of a point


def run(campaign, pts, retry=False, concurrency=None, report=None, wait=True):
    """Runs every point of `pts` that is not done: at most `concurrency` at a time, each failed one again up to
    `retries` times (from its newest restart file, if it wrote one). A point that failed all its attempts in an
    earlier driver is left alone unless `retry`. Without `wait`, returns once the points it can start have
    started (submitted, for a scheduler); running it again follows them. `report` takes each event (a dict:
    `started`, `progress`, `finished`, `failed`, `skipped`, `waiting`); by default `event_text` of it goes to
    stderr. Returns {name: status}."""
    cfg = campaign.run
    launcher = LAUNCHERS[cfg.launcher](cfg)
    limit = concurrency or cfg.concurrency
    report = report or _print
    tail, reported = LogTail(), {}
    statuses, records, handles = {}, {}, {}
    queue = []
    for p in pts:
        s, record, _, end = point_status(p, launcher)
        statuses[p.name], records[p.name] = s, record
        if s == RUNNING:
            handles[p.name] = None  # started by an earlier driver: followed through its status file
        elif s == FAILED and record.get("attempts", 0) > cfg.retries and not retry:
            continue
        elif s != DONE:
            if s == FAILED and retry:
                record["attempts"] = 0
            queue.append(p)
    by_name = {p.name: p for p in pts}

    def launch(p):
        record = records[p.name]
        _, _, end = read_log(p.directory)
        restart = _restart_of(end) if record.get("attempts") else None
        if restart is None:
            try:
                for hook in LAUNCH_HOOKS:
                    hook(campaign, p)
            except spec.CampaignError as e:
                statuses[p.name] = FAILED
                report({"type": "failed", "point": p.name, "error": str(e), "outcome": None, "reason": None,
                        "attempt": record.get("attempts", 0), "retry": False})
                return
        info, handle = launcher.start(p, restart)
        record.update(state=RUNNING, attempts=record.get("attempts", 0) + 1, started=time.time(), **info)
        record.pop("returncode", None)
        write_status(p.directory, record)
        statuses[p.name] = RUNNING
        handles[p.name] = handle
        report({"type": "started", "point": p.name, "attempt": record["attempts"], "restart": restart})

    def progress(p):
        r = tail.progress(p.directory)
        now = time.monotonic()
        sent, when = reported.get(p.name, (None, -math.inf))
        if r is None or r.get("step") == sent or now - when < PROGRESS_INTERVAL:
            return
        reported[p.name] = (r.get("step"), now)
        report({"type": "progress", "point": p.name, "step": r.get("step"), "t": r.get("t"),
                "t_stop": points.t_stop(p), "wall": r.get("wall"), "dt": r.get("dt")})

    while queue or handles:
        for name in list(handles):
            p = by_name[name]
            progress(p)
            code = None
            if handles[name] is None:  # a process of an earlier driver
                if launcher.alive(records[name]):
                    continue
            else:
                code = launcher.poll(handles[name])
                if code is None:
                    continue
            del handles[name]
            record = records[name]
            _, _, end = read_log(p.directory)
            ok = finished(end)
            record.update(state=DONE if ok else FAILED, ended=time.time(), returncode=code)
            write_status(p.directory, record)
            statuses[name] = DONE if ok else FAILED
            again = not ok and record["attempts"] <= cfg.retries
            event = {"type": "finished" if ok else "failed", "point": name, "outcome": (end or {}).get("outcome"),
                     "reason": (end or {}).get("reason"), "step": (end or {}).get("step"), "t": (end or {}).get("t"),
                     "wall": (end or {}).get("wall"), "attempt": record["attempts"]}
            if not ok:
                event["retry"] = again
            report(event)
            if again:
                queue.append(p)
        progressed = True
        while queue and len(handles) < limit and progressed:
            progressed = False
            for p in list(queue):
                verdict = True
                for hook in READY_HOOKS:
                    v = hook(campaign, p, statuses)
                    if v is not True:
                        verdict = v
                        break
                if verdict is True:
                    queue.remove(p)
                    launch(p)
                    progressed = True
                    break
                if isinstance(verdict, str):
                    queue.remove(p)
                    statuses[p.name] = WAITING
                    report({"type": "skipped", "point": p.name, "reason": verdict})
        if not wait:
            break
        if queue and not handles and not progressed:
            for p in queue:
                statuses[p.name] = WAITING
                report({"type": "waiting", "point": p.name})
            break
        if handles:
            time.sleep(cfg.poll)
    return statuses


def summary(campaign, pts):
    """A row per point: name, axis values, status, attempts, t of its last record and of its end, the `t_stop` it
    runs to, wall time, exit status. A pending point that cannot start yet (a continued point whose source has not
    finished) is waiting."""
    launcher = LAUNCHERS[campaign.run.launcher](campaign.run)
    found = [point_status(p, launcher) for p in pts]
    statuses = {p.name: f[0] for p, f in zip(pts, found)}
    rows = []
    for p, (s, record, progress, end) in zip(pts, found):
        if s == PENDING and any(hook(campaign, p, statuses) is not True for hook in READY_HOOKS):
            s = WAITING
        last = end or progress or {}
        rows.append({"name": p.name, "directory": p.directory, "values": p.values, "t_stop": points.t_stop(p),
                     "continue_from": p.extra.get("continue_from"), "status": s,
                     "attempts": record.get("attempts", 0), "step": last.get("step"), "t": last.get("t"),
                     "wall": last.get("wall"),
                     "outcome": (end or {}).get("outcome"), "reason": (end or {}).get("reason"),
                     "job": record.get("job")})
    return rows
