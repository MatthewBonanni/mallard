"""Stand-ins for sbatch, squeue, qsub, qselect and kubectl in the campaign tests: a submitted job is its script
run in the background (kubectl: the manifest's container args, in its workingDir), alive while it runs.
State: FAKE_SCHEDULER_STATE, a directory of <job name>.pid files."""
import json
import os
import re
import subprocess
import sys

STATE = os.environ["FAKE_SCHEDULER_STATE"]


def spawn(name, argv, cwd):
    p = subprocess.Popen(argv, cwd=cwd, stdout=open(os.path.join(cwd, "job.out"), "a"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    with open(os.path.join(STATE, name + ".pid"), "w") as f:
        f.write(str(p.pid))
    with open(os.path.join(STATE, "submitted"), "a") as f:
        f.write(f"{name} {cwd} {' '.join(argv)}\n")


def alive(name):
    path = os.path.join(STATE, name + ".pid")
    if not os.path.exists(path):
        return False
    pid = int(open(path).read())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


def opt(argv, flag):
    for a in argv:
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return argv[argv.index(flag) + 1] if flag in argv else None


def main(tool, argv):
    if tool == "sbatch":
        name, chdir = opt(argv, "--job-name"), opt(argv, "--chdir")
        spawn(name, ["bash", argv[-1]], chdir)
        print("4242")
    elif tool == "qsub":
        name = opt(argv, "-N")
        spawn(name, ["bash", argv[-1]], os.getcwd())
        print("4243.server")
    elif tool in ("squeue", "qselect"):
        name = opt(argv, "-n" if tool == "squeue" else "-N")
        if alive(name):
            print("4242")
    elif tool == "kubectl" and argv[0] == "apply":
        text = open(opt(argv, "-f")).read()
        name = re.search(r"^  name: (\S+)", text, re.M).group(1)
        workdir = re.search(r"workingDir: (\S+)", text).group(1)
        script = json.loads(re.search(r"args: \[(\".*\")\]", text).group(1))
        spawn(name, ["bash", "-c", script], workdir)
    elif tool == "kubectl" and argv[0] == "get":
        print("" if alive(argv[2]) else "True", end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(os.path.basename(sys.argv[1]), sys.argv[2:]))
