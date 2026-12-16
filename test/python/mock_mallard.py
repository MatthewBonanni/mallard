"""A stand-in for the mallard executable in the campaign tests: `files`, `new` and runs, with output whose values
are known functions of the input, so that a test checks what the campaign makes of them without a build.

A run reads [run] t_stop and dt (default 0.01), [physics] mu (default 0.002), [mesh] Nx (default 64) and each
[[forces]] zone and interval, and writes forces_<zone>.csv with
    Fx_pressure = 1 + 2 / Nx^2 + 50 mu + 0.1 sin(2 pi 0.2 t),  Fx_viscous = 0.5 mu / 0.002
and mallard.jsonl (start, progress, output and end records). A [[write_data]] entry of format "restart" writes
PREFIX_<step>.restart (JSON: t, step, mu, Nx) at its interval and at the end. A remap
([initialize] type = "remap") starts at its file's step and time, or with time = "zero" at 0. [mock], which only the
mock reads, sets its behavior: fail_attempts (the first N runs in a directory fail, at step fail_at_step, default
0), sleep (seconds per run, its start and end appended to mock_times.json), progress_sleep (seconds after each
progress record) and diverge_above_mu (a run with a larger mu diverges).
"""
import json
import math
import os
import sys
import time
import uuid

try:
    import tomllib
except ImportError:
    import tomli as tomllib


def files(argv):
    path = argv[0]
    with open(path, "rb") as f:
        data = tomllib.load(f)
    out = [{"role": "input", "path": path, "exists": True}]
    mesh = data.get("mesh", {}).get("filename")
    if mesh:
        out.append({"role": "mesh", "path": mesh, "exists": os.path.exists(mesh)})
    init = data.get("initialize", {})
    if init.get("type") == "remap":
        out.append({"role": "remap_source", "path": init["file"], "exists": os.path.exists(init["file"])})
    print(json.dumps({"schema": "mallard-case-files", "version": 1, "input": path, "complete": True, "files": out}))
    return 0


def new(argv):
    template, directory = argv[0], argv[1]
    os.makedirs(directory, exist_ok=True)
    nx = 16 if "--quick" in argv else 64
    with open(os.path.join(directory, "input.toml"), "w") as f:
        f.write(f'# template {template}\n[run]\nt_stop = 1.0\n\n[mesh]\ntype = "cartesian"\nNx = {nx}\n\n'
                '[physics]\nmu = 0.002\n\n[[forces]]\nzone = "wall"\ninterval = 1\n')
    return 0


def record(f, **r):
    f.write(json.dumps(r) + "\n")
    f.flush()


def run(argv):
    path = argv[argv.index("-i") + 1]
    restart = argv[argv.index("--restart") + 1] if "--restart" in argv else None
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    mock = data.get("mock", {})
    attempts_file = ".mock_attempts"
    attempt = int(open(attempts_file).read()) + 1 if os.path.exists(attempts_file) else 1
    with open(attempts_file, "w") as fh:
        fh.write(str(attempt))
    with open("mock_argv.json", "a") as fh:
        fh.write(json.dumps(argv) + "\n")
    run_cfg = data.get("run", {})
    t_stop, dt = float(run_cfg.get("t_stop", 1.0)), float(run_cfg.get("dt", 0.01))
    mu = float(data.get("physics", {}).get("mu", 0.002))
    nx = int(data.get("mesh", {}).get("Nx", 64))
    forces = data.get("forces", [])
    restarts = [w for w in data.get("write_data", []) if w.get("format") == "restart"]
    t, step = 0.0, 0
    if restart == "latest":
        found = sorted((int(n.rsplit("_", 1)[1].split(".")[0]), n) for n in os.listdir(".") if n.endswith(".restart"))
        restart = found[-1][1] if found else None
    if restart:
        with open(restart) as fh:
            r = json.load(fh)
        t, step = r["t"], r["step"]
    init = data.get("initialize", {})
    if not restart and init.get("type") == "remap" and init.get("time", "file") == "file":
        with open(init["file"]) as fh:
            r = json.load(fh)
        t, step = r["t"], r["step"]
    log = open("mallard.jsonl", "a")
    run_id = str(uuid.uuid4())
    record(log, type="start", schema="mallard-run-log", version=2, run_id=run_id,
           restart_of={"file": restart, "step": step} if restart else None,
           provenance={"mallard": {"version": "v0.0.0-mock", "git_sha": "0" * 40},
                       "input": {"file": path, "sha256": "mock"}},
           initialize=init.get("type", "constant"), remap_file=init.get("file"))
    csvs = {}
    for fz in forces:
        name = fz.get("file", f"forces_{fz['zone']}.csv")
        new_file = not os.path.exists(name) or not restart
        fh = open(name, "w" if new_file else "a")
        if new_file:
            fh.write("step,t,Fx_pressure,Fy_pressure,Fx_viscous,Fy_viscous\n# units: 1,1,1,1,1,1\n"
                     '# mallard-run {"schema":"mallard-run"}\n')
        csvs[name] = (fh, int(fz.get("interval", 1)))
    last_restart = None
    began = time.time()
    time.sleep(float(mock.get("sleep", 0.0)))
    with open("mock_times.json", "a") as fh:
        fh.write(json.dumps([began, time.time()]) + "\n")
    fail = attempt <= int(mock.get("fail_attempts", 0))
    n_total = int(round(t_stop / dt))
    while step < n_total:
        if fail and step >= int(mock.get("fail_at_step", 0)):
            record(log, type="error", code="E-MOCK", message="mock failure")
            record(log, type="end", outcome="error", reason="mock failure", step=step, t=t, last_restart=last_restart)
            return 1
        step += 1
        t = step * dt
        if mu > float(mock.get("diverge_above_mu", math.inf)):
            record(log, type="end", outcome="diverged", reason="mock divergence", step=step, t=t,
                   last_restart=last_restart)
            return 1
        fx = 1.0 + 2.0 / nx ** 2 + 50.0 * mu + 0.1 * math.sin(2 * math.pi * 0.2 * t)
        for fh, interval in csvs.values():
            if step % interval == 0:
                fh.write(f"{step},{t!r},{fx!r},0.0,{0.5 * mu / 0.002!r},0.0\n")
        for w in restarts:
            if step % int(w.get("interval", 10 ** 9)) == 0 or step == n_total:
                name = f"{w['prefix']}_{step:06d}.restart"
                os.makedirs(os.path.dirname(name) or ".", exist_ok=True)
                with open(name, "w") as fh:
                    json.dump({"t": t, "step": step, "mu": mu, "nx": nx}, fh)
                last_restart = {"step": step, "t": t, "path": name}
                record(log, type="output", step=step, t=t, kind="restart", path=name, complete=True)
        if step % 10 == 0 or step == n_total:
            record(log, type="progress", step=step, t=t, dt=dt, wall=0.001 * step)
            time.sleep(float(mock.get("progress_sleep", 0.0)))
    for fh, _ in csvs.values():
        fh.close()
    record(log, type="end", outcome="finished", cause="t_stop", step=step, t=t, last_restart=last_restart,
           steps=step, wall=0.001 * step)
    return 0


def convergence(argv):
    """Echoes what it was given as mallard post convergence's JSON, estimates left null."""
    values = json.load(open(argv[argv.index("--values") + 1]))
    dirs = [a for a in argv[:argv.index("--values")]]
    sizes = [float(x) for x in argv[argv.index("--sizes") + 1].split(",")] if "--sizes" in argv else [None] * len(dirs)
    names = list(values[0])
    est = {k: None for k in ("order", "extrapolated", "gci", "behavior")}
    print(json.dumps({"schema": "mallard-convergence", "status": "ok", "notes": [], "input_differences": [],
                      "runs": [{"run": d, "h": h} for d, h in zip(dirs, sizes)], "argv": argv,
                      "quantities": [{"name": n, "values": [v[n] for v in values], "estimate": est, "behavior": "mock",
                                      "status": "ok", "verdict": "mock"} for n in names]}))
    return 0


def main(argv):
    if argv[:2] == ["post", "convergence"]:
        return convergence(argv[2:])
    if argv and argv[0] == "files":
        return files(argv[1:])
    if argv and argv[0] == "new":
        return new(argv[1:])
    if "-i" in argv:
        return run(argv)
    print(f"mock mallard: unsupported {argv}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
