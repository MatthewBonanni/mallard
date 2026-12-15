# Running and controlling jobs

A running `mallard` takes requests from signals, from `mallard ctl` and, optionally, from files. Every rank acts on them after the same step: the requests travel with the time step's global reduction, so they cost no communication of their own.

| Request | Effect |
|---|---|
| `SIGUSR1` | Write a restart after the current step and continue |
| `SIGTERM`, `SIGINT`, `SIGUSR2` | Write a restart and the final output after the current step, then exit with status 3. A second `SIGINT` (Ctrl-C twice) exits at once. Before the time loop starts, these signals end the run at once |
| `mallard ctl <run-dir> status` | Step, `t`, `dt`, CFL number, progress, wall time per step, cells per second, ETA, memory of rank 0's process (and of its GPU), the diagnostics of the last progress row, and the state of each [trigger](#triggers) |
| `mallard ctl <run-dir> checkpoint` | As `SIGUSR1`; replies with the restart file once it is written |
| `mallard ctl <run-dir> stop` | As `SIGTERM`; replies with the restart file once the run has ended |
| `mallard ctl <run-dir> set <key>=<value> ...` | Change settings from the next step on: `n_steps`, `t_stop`, `t_wall_stop` (0 removes a limit; one must remain; times in seconds or with a unit, e.g. `t_wall_stop=2h`), `check_interval`, `control_file_interval`, `write_data.<prefix or index>.interval` or `.time_interval` (whichever the writer has), `probes.<name>.interval` or `.time_interval`, `forces.<zone>.interval`, `integrals.interval`. `mallard ctl` refuses other keys, and values of the wrong type, before sending; `mallard version --format json` lists the keys under `control.settings` |
| `STOP`, `CHECKPOINT` files | With `[run] control_file_interval`, as `stop` and `checkpoint` (and at the same step as they would act); the file is removed once seen |
| `SET` file | With `[run] control_file_interval`, as `set`: lines of `key = value`, the keys `set` takes; the file is removed once read, and the run log is the reply |
| `mallard -i input.toml --set <key>=<value>` | As `set`, before the first step: the same keys and checks, a refused one an error. Repeat it for several |

```bash
$ mallard ctl runs/cylinder status
state: running
step: 12400
t: 0.8214
dt: 6.62e-05
cfl: 1
progress: 41.07%
...
$ mallard ctl runs/cylinder set t_stop=3.0 write_data.flow.time_interval=0.05
$ mallard ctl runs/cylinder stop
stopped at step 12415, t = 0.82239; restart: restart_012415.restart
```

Restarts on request go to the `[[write_data]]` restart writers, or to `restart_<step>.restart` in the working directory if there is none. On rank 0's node, `mallard ctl` talks to the run through the Unix-domain socket `mallard.sock` in the directory the run was started from, readable and writable by its owner only; from anywhere else it finds its own way to the run (below). `[run] control_socket = false` turns the socket off.

### Controlling a run from anywhere

`mallard ctl` takes a run directory or a run ID, and needs neither a login on rank 0's node nor control files:

```bash
$ mallard ctl 3a256c99-a024-4845-8b46-5848d430e28b stop
stopped at step 20481, t = 1.2742; restart: solut/restart_020481.restart
$ mallard ctl runs/cylinder checkpoint --wait accepted --format json
{"schema":"mallard-run-control","version":2,"id":"c1a7...","route":"srun","status":"accepted",...}
```

<a id="the-endpoint-record"></a>**The endpoint record.** At start, before its setup, rank 0 writes `mallard.run.json` in the run directory: the run ID, the `mallard` executable, rank 0's host and PID, the number of ranks, the socket, the scheduler job (Slurm job and step, PBS or LSF job, or the Kubernetes pod and namespace, from `MALLARD_POD` and `MALLARD_NAMESPACE` or the pod's own), the run log, and the state: `setup`, `running` (from the first status it publishes, after the start's output), then `ended` with the outcome. A copy goes to the run registry, `$XDG_STATE_HOME/mallard/runs/<run_id>.json` (`~/.local/state/mallard/runs`, shared by a cluster's nodes with the home directory), so that the run ID alone finds the run; entries of runs ended more than 30 days ago are removed. `MALLARD_RUN_REGISTRY` names another directory, or `off`.

**Routes.** `mallard ctl` tries these in order and takes the first that reaches the run:

| Route | When | How |
|---|---|---|
| Socket | on rank 0's host | `mallard.sock` |
| Slurm | a Slurm job, `srun` here | `srun --jobid=JOB --overlap -w NODE mallard ctl --direct DIR ...` |
| Kubernetes | a pod, `kubectl` here | `kubectl exec -n NAMESPACE POD -- mallard ctl --direct DIR ...` |
| SSH | a PBS or LSF job on another node | `ssh NODE mallard ctl --direct DIR ...` |
| Signal | `stop` (`SIGUSR2`) and `checkpoint` (`SIGUSR1`) | `kill` on rank 0's host, else `scancel --signal`, `qsig -s`, `bkill -s` |
| Control file | only with `--allow-files`, and `[run] control_file_interval` set | `STOP`, `CHECKPOINT` in the run directory |

When the program of a route is not where `mallard ctl` runs (a GUI on a laptop, a run in a pod), the error names the command to run where it is (`route_hint`).

**Acknowledgments.** Each request has an ID (`--id`, or a new UUID). The run answers on the socket at once (`accepted`, with the step), then once it has acted (`done`, with the restart file or each setting's result) or `refused` (with the reason). `--wait accepted` returns after the first answer; the default waits for the second. Every request is a `control` record of the run log, with its ID, action, source (`socket`, `signal`, `file`), status, step, `t` and result; for a signal or file, which carry no ID, `mallard ctl` waits for the record of that action after it sent it. `--timeout` bounds the wait (default 30 s for `accepted`, none for `done`). The JSON (`--format json`, and the session's [`run.control`](session.md#requests)) follows the schema `mallard-run-control`, version 2.

**Detached runs.** `mallard -i input.toml --detach` starts the run in a session of its own, with its output in `mallard.out`, and returns once the endpoint record is written, printing the run ID, directory and PID as JSON (schema `mallard-run-launch`). The session's [`run.launch`](session.md#requests) does the same, also under `mpirun`, `mpiexec` or `srun`.

Control files work from anywhere the run directory is visible (a login node, a GUI, a job script), without a process on rank 0's node. Rank 0 looks for them in the directory the run was started from every `[run] control_file_interval` steps; left out, it never does (`set control_file_interval=0` turns them off again), and `--set control_file_interval=10` turns them on without editing the input. A `SET` file holds one setting per line, `#` starting a comment; write it under another name and rename it to `SET`, so the run never reads half of it:

```bash
$ mallard -i input.toml --set control_file_interval=10 --set t_wall_stop=11h
$ printf 't_stop = 3.0\nwrite_data.flow.time_interval = 50 ms\n' > SET.new && mv SET.new SET
```

Each setting applied, from `mallard ctl set`, a `SET` file or `--set`, is a line of the log and an `event` record of kind `set` in [`mallard.jsonl`](output.md#run-record-mallardjsonl), with its `source` (`"mallard ctl"`, `"SET file"`, `"--set"`) and the `setting` as given (`"t_stop=3.0"`). A `SET` file's refused settings are a warning ([`W-SET-REFUSED`](#w-set-refused)) of the log and the run log; the others are applied. The run block keeps the input as the run read it: [`mallard pack`](output.md#sharing-a-run-mallard-pack) repeats `--set` in its rerun command, and lists the later changes in its notes.

Exit statuses are 0 at a [stop condition](#stop-conditions) (`n_steps`, `t_stop`, `t_wall_stop`, a [trigger](#triggers)), 1 on errors (including divergence) and 3 when stopped on request. The run record's [end record](output.md#run-record-mallardjsonl) says which, as its `outcome`, with the last snapshot and restart file written; `mallard info <run-dir>` shows it. `t_wall_stop` is reached on whichever rank gets there first, and every rank stops after the same next step.

## Stop conditions

```toml
[run]
t_stop = 0.2       # and/or n_steps, t_wall_stop
```

| Key | Default | Meaning |
|---|---|---|
| `t_stop` | none | Stop at this time; the last step is shortened to land on it |
| `n_steps` | none | Stop after this many steps |
| `t_wall_stop` | none | Stop after this many seconds of wall time |

At least one stop condition is required; the first one reached ends the run.
`mallard ctl set` changes them during the run, and [triggers](#triggers) add
conditions of their own.

## Triggers

A `[[triggers]]` entry is a request the run makes of itself: a condition on
the run, and what to do once it is true. Use one to stop a run when it has
reached what it was for (a temperature, a force that has settled), to keep a
restart or a snapshot of the moment something happens, to start the
statistics once the flow has developed and stop them at a time, or to note an
event in the log or change a setting (an output's interval) when it happens.

```toml
[[probes]]
name = "outlet"
point = [0.9, 0.5]
fields = ["T"]
interval = 1

[[triggers]]
name = "ignition"
when = "outlet_T > 1500"          # a kexpr expression
do = ["checkpoint", "write flow"] # the prefix of a [[write_data]] entry

[[triggers]]
name = "settled"
when = "t > 0.02 and abs(forces_cylinder_F_X_PRESSURE) < 1e-3"
for = 0.005                       # held this long (seconds of simulated time)
do = "stop"

[[triggers]]
name = "window"
when = "t >= 0.05"                # a step lands on t = 0.05 exactly
do = ["stop statistics", "log averages from 0 to {t} s", "set write_data.flow.time_interval=1e-3"]
```

| Key | Meaning |
|---|---|
| `when` | The condition, in [kexpr](expressions.md); true when not 0. Required |
| `do` | An action, or a list of them done in order: `"stop"`, `"checkpoint"`, `"write <prefix>"` (that `[[write_data]]` entry, now), `"start statistics"`, `"stop statistics"`, `"log <message>"`, `"set <key>=<value> ..."`. Required |
| `name` | In the log, the run record and restart files; letters, digits and `_`. Default `trigger_<index>` (from 0) |
| `for` | Seconds of simulated time the condition must hold before the trigger fires, counted from the step it last turned true. Default 0 |
| `repeat` | `false` fires once; `true` fires again each time the condition turns true after being false. Default `false` |

**Names in `when`.** `t` (s), `step`, `dt` (the last step's, s) and `wall`
(seconds since the solver started, rank 0's), and the latest value of every
monitored quantity, named after its file's column with the monitor's name in
front (columns are uppercase, like field names):

| Monitor | Names |
|---|---|
| `[integrals]` | `integrals_<column>`, e.g. `integrals_KINETIC_ENERGY` |
| `[[forces]]` | `forces_<zone>_<column>`, e.g. `forces_cylinder_F_X_PRESSURE`, `forces_wall_Q` |
| `[[probes]]` reductions | `<probe>_<REDUCTION>_<variable>`, e.g. `combustor_MAX_T`, `inlet_INTEGRAL_MASS_FLUX` |
| `[[probes]]` of one point | `<probe>_<variable>`, e.g. `outlet_T` |
| [`[statistics.convergence]`](statistics.md#convergence-statisticsconvergence) | `convergence_<column>`, e.g. `convergence_STATIONARY`, `convergence_CONVERGED`, `convergence_integrals_KINETIC_ENERGY_CI` |
| [Residuals](output.md#run-health-events) of the progress rows (`health.residuals`) | `residuals_RHO`, `residuals_MOMENTUM`, `residuals_ENERGY` |

Characters other than letters, digits and `_` in these names become `_`.

**Residuals.** The residuals are computed at progress rows (every
`[output] check_interval` steps), on the host, and a condition reads those of
the last row from the step after it, so a trigger such as `when =
"residuals_RHO < 1e-8 and residuals_MOMENTUM < 1e-8 and residuals_ENERGY <
1e-8"` stops a steady run one step after the row that meets it. Before the
first row with residuals they are unknown, and a condition reading them is
false. On GPUs the steps queued ahead of the host stop at each row while a
trigger reads them. They need `[output] health` and `[run] keep_last_good`
(both on by default); a condition that reads them in a run with either off is
an input error.

```toml
[[triggers]]
name = "steady"
when = "residuals_RHO < 1e-8 and residuals_MOMENTUM < 1e-8 and residuals_ENERGY < 1e-8"
do = "stop"
```

**Reductions over a region.** `<reduction>(<field>, "<region>")` reduces a
field over a region at every step without a `[[probes]]` entry:
`max(T, "domain") > 2500`, `integral(RHO, "combustor") < 0.1`, `{mean(P,
'inlet')}` in a log message. The reductions are those of region probes,
`integral`, `mean`, `favre`, `min`, `max` and `rms`; the field is any field a
probe takes, one component of a vector (`U_X`); the region is `"domain"`, a
named region, a cell zone or a boundary zone. The run reduces the fields each
region is read with in a probe of its own, every step and on the device as
other probes, and writes it nowhere; the `values` of a firing name it as the
condition does. In TOML, write the condition in single quotes (`when =
'max(T, "domain") > 2500'`) or the region in them (`"max(T, 'domain') >
2500"`). A probe of a large region reduced every step costs a reduction of
its cells per step; a `[[probes]]` region probe written every n steps is the
cheaper choice when the condition can wait for it.
A misspelled name is an input error (also of `mallard check`) that lists
the names the run has.

**Steps land on the times a condition names.** Every number a condition
compares `t` with (`t >= 0.05`, `0.05 <= t`, `t == 0.05`, also inside a longer
condition) is a time a step ends at, as `t_stop` and time-based outputs are:
the step before it is shortened to end there, so `t >= 0.05` holds at
`t = 0.05` exactly, not at whichever step passes it. Only comparisons of `t`
itself with a number count (not `t - 0.05 >= 0`), and only while the trigger
can still fire. In single precision the step ends at the first `float` at or
after the number.

**When conditions are evaluated.** After every step, once that step's
monitors and probes are written, from the values they wrote: a monitor
written every 10 steps keeps its value in between. A condition that reads a
monitor before its first value is false. On GPUs the device evaluates the
conditions of `t`, the step, `dt`, `wall` and the monitors at every step, and
the steps queued ahead of the host (`[run] step_queue`) stop only at a step a
trigger fires at; every rank holds the same values, so every rank acts after
the same step. There `wall` is rank 0's as its host last posted it before the
step. The device also reduces the probes a condition reads at their writes,
time-averaged probes and probes of `[statistics]` outputs included, to the
values the host writes, so they do not stop the queue either, except probes
reading cell data: the steps queued ahead stop at their writes, where rank 0's host reduces them and sends their
values to every rank.

**Actions.** `stop` ends the run after that step as `t_stop` would: the
final output and a restart are written, the exit status is 0 and the log
says which trigger stopped it. `checkpoint` writes a restart (as `mallard ctl
checkpoint`). `write <prefix>` writes that `[[write_data]]` entry's file at
once, besides its own schedule. `start statistics` discards the averages so
far and starts them at that step, in `[statistics]` and its `spectra` and
`phase`: they wait for the trigger, so `t_start` cannot be given as well.
`stop statistics` stops their sampling after that step: the averages keep
the values they had there, the same bit for bit as those of a run that ended
at that step, and later output and restart files carry them (also of a run
resumed from those files). A later `start statistics` starts them afresh.
Time-averaged probes follow neither. `log <message>` writes the message as a
line of the log and an `event` record of kind `log` (with the `trigger`'s
name); `{<name>}` in it is replaced by the value of any name a condition can
read, e.g. `"log outlet at {outlet_T} K"`. `set <key>=<value> ...` changes
settings from the next step on, exactly as [`mallard ctl set`](#running-and-controlling-jobs)
does and with the same keys (`n_steps`, `t_stop`, an output's or probe's
`interval` or `time_interval`, ...), each recorded as an `event` of kind
`set`; a key or value `mallard ctl set` would refuse is an input error.

**Record.** Each firing is a line of the log and an `event` record of kind
`trigger` in [`mallard.jsonl`](output.md#run-record-mallardjsonl), with the
trigger's `name`, its `firing` (1 for the first) and the `values` its
condition read. Restart files carry each trigger's state (fired, how many
times, since when its condition has held), so a resumed run neither fires a
`repeat = false` trigger again nor restarts a `for` clock.

**State.** `mallard ctl <run-dir> status` ends with a line per trigger:
`trigger <name>: armed` (with `condition true since t = ... s` while a `for`
clock runs, and when it will fire), `fired 2x, last at step 1200, t = 0.012
s; armed` for one with `repeat`, `...; done` once a `repeat = false` trigger
has fired. It is the state at the last step the host took; with the steps
queued on a GPU, the clock of a holding condition can lag by the queue.

**Checks.** `mallard check` reports a misspelled name or action, a `set` it
would refuse and a `{<name>}` of a `log` that is not a name as input errors,
and warns (`W-TRIGGER-NEVER`) of a trigger that cannot fire before `t_stop`:
one whose `for` is longer than the run, or whose condition reads only `t`,
compared with numbers, and is false at every time to `t_stop` (`t >= 5` in a
run to 0.5 s: milliseconds meant?).

Pitfalls: a run still needs `n_steps`, `t_stop` or `t_wall_stop` in
`[run]`, the limit if no trigger fires (built-in triggers that stop the run
as they always have; a trigger's `set` changes them); `wall` is only as reproducible as
the machine's speed; `==` on `t` holds only for a number the condition
compares `t` with (a landing time), so prefer `>=`.

## Job scripts

The [Running on a cluster](../tutorials/cluster.md) tutorial goes through all of this on a case that runs on a laptop: sizing the run, a job script, the rank report, `mallard ctl`, and a stop and resume.

[`tools/jobs/`](https://github.com/MatthewBonanni/mallard/tree/main/tools/jobs) has a script for each way of launching Mallard (installed with Mallard in `share/mallard/tools/jobs/`). Copy one into the case directory, fill in the lines marked `<...>` (nodes, GPUs, cores, time limit, the modules Mallard was built with) and submit it:

| Script | Launches with | Submit |
|---|---|---|
| `slurm_single_node.sh` | `srun`, one node | `sbatch slurm_single_node.sh` |
| `slurm_multi_node.sh` | `srun`, several nodes | `sbatch slurm_multi_node.sh` |
| `pbs.sh` | `mpirun` under PBS Pro or Torque | `qsub pbs.sh` |
| `kubernetes_job.yaml` | `mpirun` in one pod of the [release container](https://github.com/MatthewBonanni/mallard#container) | `kubectl apply -f kubernetes_job.yaml` |
| `mpirun.sh` | `mpirun` on the machine you are on | `./mpirun.sh` |

All of them run one rank per GPU (on CPUs, one rank per group of cores, with `OMP_NUM_THREADS` threads each), bind each rank to cores of its own ([GPUs and cores](parallel.md#gpus-and-cores)), and run `mallard -i input.toml --restart latest`: the first job starts from the input's `[initialize]`, and every later one resumes from the newest complete restart file ([resuming](initialization.md#resuming-from-the-newest-restart)), with the same command. They also stop runs cleanly, with the [requests above](#running-and-controlling-jobs):

- **Time limits.** Slurm sends `SIGUSR2` five minutes before the limit (`#SBATCH --signal=B:USR2@300`), and the PBS script does the same from a timer set to the walltime. Mallard writes a restart after the current step and exits with status 3; the script then submits its continuation, which resumes from that restart, up to `MAX_JOBS` times. Choose the margin longer than a step plus a restart write.
- **Preemption and cancellation.** A `SIGTERM` from the scheduler, or the pod's termination, becomes a stop request, because `mpirun` would end the ranks at once on `SIGTERM`: the Slurm scripts pass it on to `srun` as `SIGUSR2`, and the `mpirun` scripts ask through the control socket (`mallard ctl . stop`), since some `mpirun` wrappers (the NVIDIA HPC SDK's) pass no signal on, falling back to `SIGUSR2` before the time loop opens the socket. The Kubernetes Job starts a new pod after an eviction or preemption (`podFailurePolicy`), which resumes from the restart, but ends after an error or divergence (status 1) or a stop you asked for (status 3). Give the scheduler's grace period (`terminationGracePeriodSeconds`, Slurm's `KillWait` or `GraceTime`) the same margin.
- **Ctrl-C** under `mpirun.sh` writes a restart and stops; a second Ctrl-C stops at once.

## MPI launchers and Slurm

`mpirun` and `mpiexec` forward `SIGUSR1` and `SIGUSR2` to every rank, but Open MPI ends the job on `SIGTERM` and `SIGINT` without letting the ranks finish their step: send `SIGUSR2` to `mpirun` to stop, or use `mallard ctl`. Some MPI distributions start the real launcher from a wrapper that does not pass signals on: the NVIDIA HPC SDK's `mpirun` runs HPC-X's `ompi/bin/.bin/mpirun` from a script, and a signal to the wrapper ends the wrapper and leaves the run going. Signal the launcher it starts, or use `mallard ctl`. Slurm's `scancel` signals every task directly, so `scancel --signal=TERM` works, as does `#SBATCH --signal=USR2@120` for a restart two minutes before the time limit. A run reads the job's end from `SLURM_JOB_END_TIME` and warns ([`W-HEALTH-JOB-TIME`](output.md#w-health-job-time)) when the job will end before the run does.

## Kubernetes

The [container images](https://matthewbonanni.github.io/mallard/docs/installation/#container) run as Kubernetes workloads. The manifests are in [`tools/jobs/`](https://github.com/MatthewBonanni/mallard/tree/main/tools/jobs), with the [job scripts](#job-scripts):

| File | What |
|---|---|
| `kubernetes_pvc.yaml` | The volume for the cases and their output |
| `kubernetes_job.yaml` | A `Job` on one GPU node: `mpirun` with one rank per GPU |
| `kubernetes_mpijob.yaml` | An `MPIJob` over several GPU nodes |
| `kubernetes_files.yaml` | A pod to copy cases in and results out with `kubectl cp` |

```sh
kubectl apply -f kubernetes_pvc.yaml -f kubernetes_files.yaml
kubectl cp my_case mallard-files:/work/case
kubectl apply -f kubernetes_job.yaml
kubectl logs -f job/mallard
kubectl cp mallard-files:/work/case/solut solut
```

The `Job` runs the case in its `workingDir` (`/work/case`) on the volume. `NRANKS` and `nvidia.com/gpu` set the ranks and GPUs, and `THREADS` and `cpu` the host threads of each rank and the cores. The cluster needs the [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin) (or the GPU Operator).

**Restarts.** When the pod is preempted, evicted or deleted, its `SIGTERM` stops the run with `mallard ctl stop`, which writes a restart file (with `mpirun`, `SIGTERM` alone would end the ranks without one); `terminationGracePeriodSeconds` must exceed a step plus that write. An eviction or preemption does not count as a failure (`podFailurePolicy`), so the `Job` starts a new pod, which resumes with `--restart latest` from the newest complete restart file the run wrote ([resuming](initialization.md#resuming-from-the-newest-restart)). An error or divergence (status 1) or a stop you asked for (status 3) ends the `Job`; a new `Job` resumes from the restart file.

**Several nodes.** The images' Open MPI starts ranks on other pods over SSH, as the [Kubeflow MPI Operator](https://github.com/kubeflow/mpi-operator) (v2beta1) does: `kubernetes_mpijob.yaml` runs `mpirun` in a launcher pod and 4 ranks in each of 2 worker pods, with sshd as root. Halos go between GPUs with NCCL. The volume must be `ReadWriteMany` (e.g. NFS), at the same path in every pod. To stop, `SIGUSR2` to `mpirun` (the launcher's `preStop` hook) writes a restart file, from which the launcher's next attempt resumes. This manifest has not been tested yet.

**Pulling the images.** The packages on GHCR are public from 0.9.0 on. Before that, or for a private fork, pull with a token that has `read:packages`:

```sh
kubectl create secret docker-registry ghcr --docker-server=ghcr.io \
    --docker-username=<github-user> --docker-password=<token>
```

and uncomment `imagePullSecrets: [{name: ghcr}]` in the manifests (add it to `kubernetes_job.yaml`'s pod spec).

## Divergence

Every step's time-step reduction also tells whether any owned cell holds a non-finite value. The run then stops with the number of such cells and the first ones by global cell id (variable, value, cell, centroid and rank), and the most likely cause with what to try:

```text
error E-DIVERGED: Solution diverged at step 9, t = 0.707496: 48 cells have a non-finite value: RHO = nan in cell 38
at (0.15625, 0.40625); RHO = nan in cell 41 at (0.15625, 0.59375); RHO = nan in cell 54 at (0.21875, 0.40625). The
last valid state (step 8, t = 0.632983) is in restart_000008.restart. Most likely cause: time step too large (the
failing step ran at CFL 3 (run.cfl = 3), above 1.2, the largest stable value of SSPRK3 for smooth flow); try: lower
run.cfl to 1. divergence_report.txt has the evidence and other causes. See docs/guide/running.md#divergence.
  docs/guide/running.md#e-diverged
```

It writes the state at the start of the step before, the last valid one (all `[[write_data]]` outputs and a restart; see [`keep_last_good`](../input.md#run)), and exits with status 1. The invalid state is found one step after it appears, or right after its step with `[numerics] check_nan`; without `check_nan`, the outputs and `[statistics]` samples of that step may hold it (resume from the last valid state with `[statistics] reset = true` if its averages are not finite).

### The divergence report

Before it stops, the run diagnoses the failure from the failing state and the last valid one, and prints the
report; it also writes it as `divergence_report.txt` and `divergence_report.json` (`[output] divergence_report`
sets the prefix, `""` none), as a `divergence` record of the [run record](output.md#run-record-mallardjsonl),
and a snapshot of the failure's neighborhood for ParaView. It is gathered only once the run has failed, from
what the run already keeps: a healthy run does nothing more per step, and its results do not change. The report
is in sections and tables, with the case's units in the column headers and units columns (none in a
nondimensional case); `divergence_report.json` gives them as `units`.

- **What and where:** the step, the cells that became invalid (non-finite, or a non-positive density or
  pressure) by global id, with their rank on several ranks, what failed first in them (density, pressure,
  temperature, a mass fraction, velocity), their extent, and the cell that was closest to failing in the last
  valid state.
- **Likely causes, most likely first**, each with a weight from 0 to 1, the evidence behind it and what to try:

    | Cause | Evidence |
    |---|---|
    | Time step | The failing step's CFL number against the integrator's largest stable one for smooth flow (1.2 for SSPRK3, 1.35 for RK4, 2.2 for SSPRK54, CK45 and RDPK3Sp35, 1 for FE; [table](../numerics/overview.md#time-step)), and how many cells exceeded it: many is the time step, a few is the cells (next row) |
    | Mesh | The [quality](meshes.md#mesh-quality) of the invalid cells and their neighbors, against the questionable values and the mesh's worst; stronger when the CFL excess or the failure is confined to those cells |
    | Boundary condition | Invalid cells within two cells of a boundary zone, and the exterior state of its faces there (inflow, far field, Dirichlet, outlet pressure) against the cell next to it: not a valid state, or a pressure or density ratio above 10, or a velocity jump above 3 sound speeds |
    | Initial state | Cells of the initial state (or the restart's) with a non-positive density or pressure, a failure within ten steps of the start, and neighbors that differ by more than a factor 100 |
    | Chemistry | Reacting runs: a temperature or mass fraction that failed first, a cell that needed ten times the mean chemistry sub-steps, rejected Rosenbrock sub-steps |
    | Scheme | [Repairs](output.md#numerical-repairs) in the invalid cells since the last progress row, TENO's troubled cells and the MUSCL limiter there; always listed last, as the general remedy (`numerics.preset = "second_order"`, or `"first_order"` as the last resort) |

- **Evidence:** a table of the cell closest to failing, its face neighbors and the next invalid cells in the last
  valid state (density, speed, pressure, temperature, local CFL number), with their centroids, quality metrics,
  the nearest boundary zone, repairs, TENO and limiter activity and chemistry sub-steps; the domain means.
- **Progress rows before the failure:** `dt`, CFL number, minimum density and pressure, and temperature for
  mixtures.
- **Reproduce:** the restart of the last valid state to resume from (`mallard -i input.toml --restart FILE`,
  with `[numerics] check_nan = true` and `[output] check_interval = 1` to follow it step by step), and
  `divergence_report_neighborhood_<step>.vtkhdf` (`.vtu` in builds without HDF5): the invalid cells and three
  layers of cells around them, with the last valid state's density, velocity, pressure, temperature, local CFL
  number and mass fractions, `DIVERGED` (1 in the invalid cells) and the four mesh-quality fields.

An inflow that the flow next to it cannot take, for example:

```text
== Likely causes ==========================================================================
  Most likely first. The weight (0 to 1) ranks the causes of this failure; it is not a
  probability.
  #  cause                                         weight  evidence, and what to try
  1  boundary condition of left (inlet_mass_flow)  0.90    - its exterior state is far from the flow next to it: p
                                                           11.2049 Pa and rho 11.2049 kg/m^3 outside, against p 1 Pa and
                                                           rho 1 kg/m^3 in the cell next to it (ratio 11.2, velocity
                                                           jump 7.29 sound speeds)
                                                           - 12 of the 12 invalid cells are within two cells of left
                                                           Try: check the values of left (units and signs), or start
                                                           from a state closer to them
  2  initial state                                 0.35    - the run failed 1 step after its start, before the flow
                                                           could develop
                                                           Try: check [initialize]: units, signs and the regions of its
                                                           expressions (density, pressure and temperature must be
                                                           positive everywhere)
```

and a cell squeezed to a sliver, at a fixed `dt` that suits the rest of the mesh:

```text
== Likely causes ==========================================================================
  Most likely first. The weight (0 to 1) ranks the causes of this failure; it is not a
  probability.
  #  cause                weight  evidence, and what to try
  1  poor cells           0.98    - cell 135 at (0.439063, 0.53125) m, which became invalid, has volume ratio 39
                                  (questionable above 10; the mesh's worst is 39)
                                  - only 6 cells exceeded the stable CFL number: the time step suits the rest of the
                                  mesh
                                  Try: improve cells 119, 134, 135, 136, 151 (mallard check input.toml --mesh-fields
                                  mesh writes the metrics for ParaView), or lower the time step to suit them
  2  time step too large  0.55    - the failing step ran at CFL 3.08, above 1.2, the largest stable value of SSPRK3 for
                                  smooth flow
                                  - 6 of 256 cells (2%) were above it: the excess is local, so look at those cells first
                                  Try: lower run.dt below 0.00357 (CFL 1 at the last valid state), or set run.cfl
                                  instead of run.dt
  3  initial state        0.35    - the run failed 6 steps after its start, before the flow could develop
                                  Try: check [initialize]: units, signs and the regions of its expressions (density,
                                  pressure and temperature must be positive everywhere)
```

The weights rank the causes of one failure; they are not probabilities. A pressure that becomes negative
without becoming non-finite does not stop a run (the [run health](output.md#run-health) warns of it); the
report covers the cells that do.

## Warnings and errors

Every warning and error a run prints has a stable code that scripts can match, from the one catalog
`mallard check` uses ([its codes](input_files.md#diagnostics): `E-INPUT`, `W-KEY-DEPRECATED`, `W-ENV-PLACEMENT`, ...),
and a line with the docs that explain it:

```text
warning W-HEALTH-MARGIN: density -1.82 is below 1e-3 of its mean at step 1, x = (0.4583, 0.15, 0)
  docs/guide/running.md#w-health-margin
```

The [run record](output.md#run-record-mallardjsonl)'s `warning` and `error` records give the same `code` and
`docs`, and the [run report](output.md#run-report-reporthtml) lists the warnings with their codes. Errors (`E-`)
end the run with exit status 1; warnings (`W-`) do not.

| Code | What it means | What to do |
|---|---|---|
| <a id="e-run"></a>`E-RUN` | The run stopped on an error after its setup: a file it cannot write, memory it cannot allocate, a failure of a library | The message says what failed |
| <a id="e-diverged"></a>`E-DIVERGED` | The solution diverged: cells with a non-finite value, or a non-positive density or pressure ([Divergence](#divergence)) | The [divergence report](#the-divergence-report) ranks the likely causes, each with what to try |
| <a id="w-health-margin"></a>`W-HEALTH-MARGIN` | At a progress row, a density or pressure below 1e-3 of its mean, or a negative mass fraction: the run is close to failing there ([Run health](output.md#run-health)) | Look at the place the message gives; the remedies are those of a divergence |
| `W-HEALTH-CFL-LIMIT`, `W-HEALTH-CFL-SPIKE`, `W-HEALTH-DT-COLLAPSE`, `W-HEALTH-REJECTED-STEPS`, `W-HEALTH-STALL`, `W-HEALTH-JOB-TIME`, `W-HEALTH-LEDGER`, `W-HEALTH-NONFINITE` | The [run health events](output.md#run-health-events): the CFL number above its limit or spiking, the stable time step collapsing, rejected steps, a steady run's residual stalling, the scheduler's job ending before the run, the conservation ledger, a monitored value that is not finite | What the table there says for each |
| <a id="w-restart-skipped"></a>`W-RESTART-SKIPPED` | `--restart latest` passed over a restart file it cannot read, or one that is truncated | None needed: the run starts from the newest complete one |
| <a id="w-mesh-differs"></a>`W-MESH-DIFFERS` | A restart file, or the snapshot `mallard post` reads, was written on a mesh file of other contents with as many cells | Check that the case's mesh is the run's |
| <a id="w-particles-outside"></a>`W-PARTICLES-OUTSIDE` | A `remap` start found particles of the restart file outside the new mesh: they are dropped and counted as lost ([Restarts](particles.md#restarts)) | None needed if the new mesh is meant to cover less; otherwise check `[initialize.mesh]` and the run's `[mesh]` |
| <a id="w-snapshot-index"></a>`W-SNAPSHOT-INDEX` | A resumed run's snapshot index lists fewer snapshots than were written up to the restart time | None needed: the numbering continues after the snapshots on disk, which are never overwritten |
| <a id="w-format-vtu"></a>`W-FORMAT-VTU` | `[[write_data]]` without a `format` writes VTU files: the default, VTKHDF, needs HDF5 (parallel HDF5 on several ranks) | Set `format = "vtu"`, or build with HDF5 ([Which format](output.md#which-format)) |
| <a id="w-key-ignored"></a>`W-KEY-IGNORED` | A key that is read but has no effect: `source.time_dependent` (expressions of `t` are evaluated at every stage) | Remove it |
| <a id="w-spectra-restarted"></a>`W-SPECTRA-RESTARTED` | A probe's time spectra got a sample that is not `dt` after the last one (a resumed run, a changed interval): its history starts afresh | Keep the probe's interval fixed over a run and its restarts ([Time spectra](probes.md#time-spectra)) |
| <a id="w-cuda-graph"></a>`W-CUDA-GRAPH` | The step could not be captured as a CUDA graph, so steps run kernel by kernel. Slower, with the same results | Report it with the message: every step is meant to be graphed |
| <a id="w-teno-cache"></a>`W-TENO-CACHE` | TENO's stencil cache file cannot be written; the next run of the mesh builds its stencils again | Check the directory and its permissions ([Reconstruction](numerics.md#reconstruction)) |
| <a id="w-quadrature-weights"></a>`W-QUADRATURE-WEIGHTS` | A quadrature rule with negative weights is in use, which can amplify rounding errors | Report it with the message |
| <a id="w-signal-handlers"></a>`W-SIGNAL-HANDLERS` | A library replaced Mallard's signal handlers during setup; they are restored | None needed |
| <a id="w-control-socket"></a>`W-CONTROL-SOCKET` | No control socket for `mallard ctl`: `mallard.sock` is not a socket, another run answers on it, or it cannot be made; or the endpoint record `mallard.run.json` cannot be written | Start each run in a directory of its own, or set `[run] control_socket = false` |
| <a id="e-control"></a>`E-CONTROL` | A control request was refused (an unknown action or setting), or the run ended before acting on it | The reply's message says which; see [Controlling a run from anywhere](#controlling-a-run-from-anywhere) |
| <a id="w-set-refused"></a>`W-SET-REFUSED` | A setting of a `SET` file was refused: a key `mallard ctl set` does not change, or a value it does not accept; the others of the file are applied | Fix the line the message names and write the file again ([Run control](#running-and-controlling-jobs)) |
| <a id="w-run-report"></a>`W-RUN-REPORT` | `report.html` cannot be written; the run goes on without it | Check the path and its permissions; `mallard info RUN_DIR --html` builds it from `mallard.jsonl` later |
| <a id="w-extract-averaged"></a>`W-EXTRACT-AVERAGED` | `mallard post extract` leaves out probes that average over the run's steps, which a snapshot cannot give | Use the probes' own files from the run |
| <a id="w-convergence-nonfinite"></a>`W-CONVERGENCE-NONFINITE` | A signal of `[statistics.convergence]` had a sample that is not finite (NaN or infinite, or so large its sums overflow): the run diverged. `CONVERGED` stays 0 for the rest of the run, `<signal>_NONFINITE` counts such samples, and they are left out of the other values | Find why the monitored value is not finite: a diverging solution, a probe without a value at a write ([Convergence statistics](statistics.md#convergence-statisticsconvergence)) |
| <a id="w-pack-rerun"></a>`W-PACK-RERUN` | `mallard pack` wrote the archive, but a rerun from it may differ from the run: a file it read is outside the run directory or named by an absolute path, a setting changed while it ran, or the run did not end | Copy the files into the run directory and use relative paths; repeat `mallard ctl` changes by hand; pack a run that ended |

The other commands' errors have codes too, printed the same way: `error E-USAGE: mallard check: unknown option
--x (see mallard check --help)` and its docs line. Usage errors exit with status 2, the others with the
command's own failure status (1, or 3 for `mallard diff`; [Command line](cli.md)).

| Code | What it means | What to do |
|---|---|---|
| <a id="e-usage"></a>`E-USAGE` | A command or option `mallard` does not know, a missing argument, or a value an option does not take | Follow the message and the command's `--help` |
| <a id="e-dimension"></a>`E-DIMENSION` | `mallard` cannot tell from the case's mesh whether to run `mallard2d` or `mallard3d` | State it with `--dim 2` or `--dim 3` |
| <a id="e-executable"></a>`E-EXECUTABLE` | The solver (`mallard2d`, `mallard3d`) or the test suite a command needs is not next to `mallard`, or cannot be started | Build and install it to the same prefix, as the message says ([Installation](../installation.md)) |
| <a id="e-one-rank"></a>`E-ONE-RANK` | A command that runs on one rank (`mallard diff`, `mallard post convergence`) was started under `mpirun` | Start it without `mpirun` |
| <a id="e-info"></a>`E-INFO` | `mallard info` cannot read the file or run directory, or it lacks what was asked for (`--input` of a file without a run block, `--html` without `mallard.jsonl`) | The message names the file and what is missing |
| <a id="e-list"></a>`E-LIST` | `mallard list` cannot set up the case it lists the fields, species or keys of | Check the case with `mallard check` |
| <a id="e-diff"></a>`E-DIFF` | `mallard diff` cannot read or compare the two files (exit status 3) | The message says which file and why ([Comparing two solutions](output.md#comparing-two-solutions-mallard-diff)) |
| <a id="e-mesh-convert"></a>`E-MESH-CONVERT` | `mallard mesh convert` cannot read the mesh or write the HDF5 mesh, or the build has no HDF5 | Build with `-DMallard_ENABLE_HDF5=ON`, or follow the message |
| <a id="e-input-upgrade"></a>`E-INPUT-UPGRADE` | `mallard input upgrade` cannot open or parse the input file | Fix the file's TOML syntax at the line the message gives |
| <a id="e-extract"></a>`E-EXTRACT` | `mallard post extract` cannot set up the case or read its output | The message names the input key or file ([Probes of existing output](probes.md#probes-of-existing-output)) |
| <a id="e-convergence"></a>`E-CONVERGENCE` | `mallard post convergence` cannot read a run or compare the runs | The message names the run ([Grid convergence](convergence.md)) |
| <a id="e-signal"></a>`E-SIGNAL` | `mallard post signal` cannot read the file, or it lacks the column, point or samples asked for | The message names the option and what it accepts ([Spectra and statistics of a column](output.md#spectra-and-statistics-of-a-column-mallard-post-signal)) |
| <a id="e-pack"></a>`E-PACK` | `mallard pack` cannot write the archive, or `--verify` finds one that is not of `mallard pack` or of a newer version | The message names the file |
| <a id="e-table"></a>`E-TABLE` | `mallard table check` refused the table, or the build has no HDF5 | The message is the reason a run would give ([Tabulated chemistry](flamelet.md#checking-a-table-mallard-table-check)) |
| <a id="w-option-deprecated"></a>`W-OPTION-DEPRECATED` | An option that is being removed: `mallard check --quality`, `mallard info --quality`, `mallard new --list` | Use the option the message names |

## compute-sanitizer

To check a CUDA build's kernels with NVIDIA's `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`,
`initcheck`), turn the step graphs off so that the steps run kernel by kernel, with the same results:

```toml
[run]
cuda_graphs = false
```

```bash
compute-sanitizer --tool memcheck mallard2d -i input.toml   # mallard3d in 3D
```

With step graphs on, each step runs in the body of a CUDA graph conditional node, and compute-sanitizer
(tested with 2026.4 on driver 595) misreports kernels there: `synccheck` and `initcheck` stop correct kernels
with an illegal memory access or report divergent barriers, `racecheck` reports hazards across `__syncthreads()`
or aborts with heap corruption in its own library, and `memcheck` reports reads of a kernel's own parameters.
A body of two kernels is enough; the same kernels in a graph without conditional nodes, or launched one by one,
are clean ([#1076](https://github.com/MatthewBonanni/mallard/issues/1076)). Reports on the step graph's
kernels (a host backtrace through `cuGraphLaunch`) are therefore not to be trusted: check those kernels with
`cuda_graphs = false`.

The test suite takes `MALLARD_TEST_CUDA_GRAPHS=off` to run every test's solver this way;
`tools/dev/gpu_runtime_tests.sh` checks a CUDA build so ([Contributing](../../CONTRIBUTING.md)).
