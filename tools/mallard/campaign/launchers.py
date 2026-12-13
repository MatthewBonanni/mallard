"""Scheduler launchers: each point a job of the user's job script (a copy of one of tools/jobs/, edited for the
machine), submitted from the point's directory and followed by its job name, so that the script's own
resubmissions after a time limit count as the same point."""
import getpass
import os
import re
import shutil
import subprocess

from . import runner, spec


def _read(config, t):
    config.script = t.get("script", None, str)
    config.submit_args = t.get("submit_args", [], list)
    config.container_root = t.get("container_root", None, str)
    config.job_prefix = t.get("job_prefix", "mallard", str)
    if not all(isinstance(a, str) for a in config.submit_args):
        raise t.error("submit_args", "must be a list of strings")
    config.root = os.path.dirname(t.path)
    config.poll = float(t.get("poll", 0.2 if config.launcher == "local" else 15.0, (int, float)))
    if config.poll <= 0:
        raise t.error("poll", "must be above zero")
    if config.launcher == "local":
        for key in ("script", "submit_args", "container_root", "job_prefix"):
            if t.has(key):
                raise t.error(key, "is for the slurm, pbs and kubernetes launchers")
        return
    for key in ("ranks", "threads", "mpirun", "args"):
        if t.has(key):
            raise t.error(key, f"is for the local launcher; the job script sets how a {config.launcher} job runs")
    if config.script is None:
        raise t.error("script", f"the {config.launcher} launcher needs the job script each point runs "
                                "(a copy of one of Mallard's tools/jobs/, edited for the machine)")
    config.script = os.path.join(os.path.dirname(t.path), config.script)
    if not os.path.exists(config.script):
        raise t.error("script", f"{config.script} does not exist")
    if config.launcher == "kubernetes" and config.container_root is None:
        raise t.error("container_root", "the kubernetes launcher needs the campaign directory's path in the "
                                        "container, for each point's workingDir")


runner.CONFIG_READERS.append(_read)


def _run(argv, **kw):
    try:
        return subprocess.run(argv, capture_output=True, text=True, **kw)
    except FileNotFoundError:
        raise spec.CampaignError(f"{argv[0]} is not on PATH") from None


class SchedulerLauncher:
    """A job per point; alive while the scheduler has a job of its name."""

    def __init__(self, config):
        self.config = config

    def job_name(self, point):
        return f"{self.config.job_prefix}-{point.name}"

    def copy_script(self, point):
        dest = os.path.join(point.directory, os.path.basename(self.config.script))
        shutil.copyfile(self.config.script, dest)
        os.chmod(dest, 0o755)
        return dest

    def start(self, point, restart):
        script = self.copy_script(point)
        name = self.job_name(point)
        p = _run(self.submit_argv(point, name, script), cwd=point.directory)
        if p.returncode != 0:
            raise spec.CampaignError(f"submitting {point.name} failed: {p.stderr.strip() or p.stdout.strip()}")
        job = p.stdout.strip().split(";")[0].split()[-1] if p.stdout.strip() else name
        return {"job": job, "job_name": name, "pid": None}, name

    def poll(self, handle):
        return None if self.alive({"job_name": handle}) else 0

    def alive(self, record):
        name = record.get("job_name")
        return bool(name) and bool(self.jobs(name))


class SlurmLauncher(SchedulerLauncher):
    def submit_argv(self, point, name, script):
        return ["sbatch", "--parsable", f"--job-name={name}", f"--chdir={point.directory}",
                *self.config.submit_args, script]

    def jobs(self, name):
        return _run(["squeue", "-h", "-u", getpass.getuser(), "-n", name, "-o", "%i"]).stdout.split()


class PbsLauncher(SchedulerLauncher):
    def submit_argv(self, point, name, script):
        return ["qsub", "-N", name, *self.config.submit_args, os.path.basename(script)]

    def jobs(self, name):
        return _run(["qselect", "-u", getpass.getuser(), "-N", name]).stdout.split()


def _k8s_name(text):
    text = re.sub(r"[^a-z0-9-]+", "-", text.lower()).strip("-")
    return text[:63].rstrip("-") or "mallard"


class KubernetesLauncher(SchedulerLauncher):
    """The job manifest with `{name}` (the job's name) and `{workdir}` (the point's directory in the container)
    replaced; Kubernetes retries evicted pods itself, and the job ends when the run does."""

    def job_name(self, point):
        return _k8s_name(f"{self.config.job_prefix}-{point.name}")

    def copy_script(self, point):
        rel = os.path.relpath(point.directory, self.config.root)
        workdir = os.path.join(self.config.container_root, rel)
        with open(self.config.script) as f:
            text = f.read().replace("{name}", self.job_name(point)).replace("{workdir}", workdir)
        dest = os.path.join(point.directory, os.path.basename(self.config.script))
        with open(dest, "w") as f:
            f.write(text)
        return dest

    def submit_argv(self, point, name, script):
        return ["kubectl", "apply", *self.config.submit_args, "-f", os.path.basename(script)]

    def jobs(self, name):
        p = _run(["kubectl", "get", "job", name, *self.config.submit_args, "-o",
                  'jsonpath={.status.conditions[?(@.type=="Complete")].status}'
                  '{.status.conditions[?(@.type=="Failed")].status}'])
        return [name] if p.returncode == 0 and "True" not in p.stdout else []


runner.LAUNCHERS.update(slurm=SlurmLauncher, pbs=PbsLauncher, kubernetes=KubernetesLauncher)
