"""Running a campaign's points: launchers, each point's status from its run log, retries and resuming."""
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field

from .. import _lib
from . import spec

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
        r.launcher = t.get("launcher", "local", str)
        r.concurrency = t.get("concurrency", 1, int)
        r.ranks = t.get("ranks", 1, int)
        r.mpirun = t.get("mpirun", "mpirun", str)
        r.threads = t.get("threads", None, int)
        r.retries = t.get("retries", 0, int)
        r.args = t.get("args", [], list)
        if r.launcher not in LAUNCHERS:
            raise t.error("launcher", f"{r.launcher!r} is not one of {', '.join(LAUNCHERS)}")
        if r.concurrency < 1 or r.ranks < 1 or r.retries < 0 or (r.threads is not None and r.threads < 1):
            raise spec.CampaignError(f"{t.path}: run: concurrency, ranks and threads must be at least 1, "
                                     "retries at least 0")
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


def run(campaign, pts, retry=False, concurrency=None, report=None, wait=True):
    """Runs every point of `pts` that is not done: at most `concurrency` at a time, each failed one again up to
    `retries` times (from its newest restart file, if it wrote one). A point that failed all its attempts in an
    earlier driver is left alone unless `retry`. Without `wait`, returns once the points it can start have
    started (submitted, for a scheduler); running it again follows them. Returns {name: status}."""
    cfg = campaign.run
    launcher = LAUNCHERS[cfg.launcher](cfg)
    limit = concurrency or cfg.concurrency
    report = report or (lambda text: print(text, file=sys.stderr, flush=True))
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
                report(f"failed   {p.name}: {e}")
                return
        info, handle = launcher.start(p, restart)
        record.update(state=RUNNING, attempts=record.get("attempts", 0) + 1, started=time.time(), **info)
        record.pop("returncode", None)
        write_status(p.directory, record)
        statuses[p.name] = RUNNING
        handles[p.name] = handle
        report(f"started  {p.name} (attempt {record['attempts']}{', from ' + restart if restart else ''})")

    while queue or handles:
        for name in list(handles):
            p = by_name[name]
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
            why = "" if ok else f": {(end or {}).get('outcome', 'no end record')}"
            if (end or {}).get("reason") and not ok:
                why += f" ({end['reason']})"
            report(f"{'finished' if ok else 'failed  '} {name}{why}")
            if not ok and record["attempts"] <= cfg.retries:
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
                    report(f"skipped  {p.name}: {verdict}")
        if not wait:
            break
        if queue and not handles and not progressed:
            for p in queue:
                statuses[p.name] = WAITING
            break
        if handles:
            time.sleep(cfg.poll)
    return statuses


def summary(campaign, pts):
    """A row per point: name, status, attempts, t of its last record and of its end, wall time, exit status. A
    pending point that cannot start yet (a continued point whose source has not finished) is waiting."""
    launcher = LAUNCHERS[campaign.run.launcher](campaign.run)
    found = [point_status(p, launcher) for p in pts]
    statuses = {p.name: f[0] for p, f in zip(pts, found)}
    rows = []
    for p, (s, record, progress, end) in zip(pts, found):
        if s == PENDING and any(hook(campaign, p, statuses) is not True for hook in READY_HOOKS):
            s = WAITING
        last = end or progress or {}
        rows.append({"name": p.name, "directory": p.directory, "status": s, "attempts": record.get("attempts", 0),
                     "step": last.get("step"), "t": last.get("t"), "wall": last.get("wall"),
                     "outcome": (end or {}).get("outcome"), "reason": (end or {}).get("reason"),
                     "job": record.get("job")})
    return rows
