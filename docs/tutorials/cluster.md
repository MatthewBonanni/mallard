# Running on a cluster

A cluster run is the same `mallard -i input.toml` as on a laptop, with four
more questions: how many ranks and GPUs to ask for, how to launch them, how to
watch and steer the run while it goes, and how to carry on when the job ends
before the run does (a time limit, a preemption, a node lost). This tutorial
answers them on a double Mach reflection that runs in a few minutes on a laptop
CPU, through the same job script that the cluster templates are built on. Every
command and output below is from such a run, on 2 MPI ranks of 2 threads each.

You will use: `mallard check` to size a run, the job scripts of
[`tools/jobs/`](../../tools/jobs), the rank report and automatic GPU and core
binding, `mallard ctl` (`status`, `checkpoint`, `stop`), stopping a run as a
scheduler does and resuming it from its newest restart file, the progress rows
of the log, the run health and the run record `mallard.jsonl`. Files:
[`tutorials/cluster/`](../../tutorials/cluster). Setup: [Tutorials](index.md),
with an MPI build, and the `mallard` of that build on the `PATH`:

```bash
export PATH=$MALLARD/build/src:$PATH
```

## 1. The case

A Mach 10 shock meets a wall at 60° and reflects off it in a double Mach
stem (Woodward & Colella, 1984). [`input.toml`](../../tutorials/cluster/input.toml)
is the [`double_mach`](../../examples/double_mach) example with half the cells in
each direction, 480 × 120 squares split into 115,200 triangles, with fifth-order TENO-E,
up to t = 0.2. One table matters for a cluster run, a restart writer:

```toml
[[write_data]]
prefix = "restart"
format = "restart"
time_interval = 0.02
```

It writes `restart_<step>.restart` every 0.02 time units: a job that ends
without warning (a node failure, `kill -9`) loses at most that much. Restarts
asked for with a signal or `mallard ctl` go to the same writer, so every
restart file of the run matches `restart_*.restart`, the pattern the job
scripts resume from. Choose the interval so that a restart is written every
half hour or so of wall time: restart files hold the whole solution (here
3.7 MB each, gigabytes on large meshes) and are written in the background.

```bash
mkdir -p run/cluster && cd run/cluster
cp $MALLARD/tutorials/cluster/input.toml $MALLARD/tools/jobs/mpirun.sh .
```

## 2. Size the run

How many ranks, how much memory and how much time: `mallard check` sets the
case up without running it and answers all three. `--steps N` times N steps
after an untimed one; under `mpirun -n N` it checks the run on N ranks:

```bash
mpirun -n 2 mallard check input.toml --steps 20 --kokkos-num-threads=2
```

```text
== Check ================================================================================ ok
  Result: ok, 0 errors and 0 warnings (exit status 0)
  Input: input.toml, set up on 2 ranks
  Units: SI (m, s, kg, K) wherever a column or a value names none; bytes with decimal
  prefixes (1 GB = 10^9 B)
...
== Time step ============================================================================ ok
  At the initial state, t = 0 s.
  status  quantity                      value           units          target  basis
          time step dt                       0.0002196  s                      run.cfl times the time step at CFL 1
  ok      CFL number                         1          dimensionless  <= 1.2  SSPRK3's stability limit for smooth flow
          time step at CFL 1                 0.0002196  s                      the smallest over the cells
          CFL-limiting cell             16,247          global id              at (0.5611, 0.6972) m
          cells within 10% of its step  13,136          cells                  in (0.002778, 0.002778) m to (0.7389,
                                                                               0.9972) m
...
== Memory =============================================================================== ok
  Kokkos allocations in host memory per rank, of the rank with the largest peak (with
  --ranks from a serial check, scaled to the largest part the partitioner makes); peak:
  during the setup and the timed steps.
  status  run         ranks  owned cells  halo cells  after setup  peak    peak of the device
          this check  2      57,600       1,920       498 MB       506 MB  -
...
== Cost ===================================================================================
  Throughput of one rank alone: 241k cells/s (measured over 20 steps on 2 ranks).
  Step time of the largest part: s (owned + 1.52 halo cells) + 23.6 ms + 11.7 ns per
  particle slot (+ 7.88 ms with particles on several ranks), s the seconds per cell of one
  rank alone; Apple M4 Pro, 2026-11-23, fitted to 15 measured step times of 4 cases (9.2%
  rms; 32.6% on cases left out: cpu-ns2d-muscl-384@13327c0 30.0%, cpu-ns2d-teno5-256@13327c0
  24.2%, cpu-ns3d-muscl-48@13327c0 24.2%, cpu-ns3d-teno5-32@13327c0 49.2%). Ranks per node:
  as this check's ranks are placed.
  On 2 ranks, at the initial time step: efficiency 91%; wall times +-33% (one standard
  deviation of the throughput and the step-time model); core-hours: ranks times threads
  times wall hours.
  period                   simulated time [s]  steps    wall time  core-hours
  per unit simulated time  1                   4,555    20m 50s    1.39
  per flow-through time    1.06                4,828    22m 05s    1.47
  to run.t_stop            0.2                   910.9  4m 10s     0.278
...
  Result: ok, 0 errors and 0 warnings (exit status 0)
```

The cost comes from the time step of the initial state. Here the flow speeds
up behind the reflected shock, and the run below takes 1,167 steps rather
than 911: ask the scheduler for a generous margin, and let the restarts catch
the rest. Steps timed on a machine busy with other jobs also run slower than
they will on the cluster's own nodes.

You need not have the cluster at hand to size a run on it. `--ranks N`
scales a serial check to N ranks (memory, and the cost of the largest part
the partitioner would make), and `--memory a100-80` sizes it for an A100:
the cost then takes an A100's measured throughput for this case (2D TENO-E,
Euler) and the parallel efficiency of its parts on each rank count from a
model fitted to measured runs ([the cost estimate](../guide/parallel.md#the-cost-estimate)).
`--throughput R` gives the cells per second of one rank yourself instead,
for example from the summary of an earlier run (its `Throughput` divided by
its ranks). The full-size example on 4 GPUs:

```bash
mallard check $MALLARD/examples/double_mach/input.toml --ranks 4 --memory a100-80
```

```text
== Memory =============================================================================== ok
  Kokkos allocations in host memory per rank, of the rank with the largest peak (with
  --ranks from a serial check, scaled to the largest part the partitioner makes); peak:
  during the setup.
  status  run         ranks  owned cells  halo cells  after setup  peak     peak of the device
          this check  1      460,800          0       3.96 GB      3.96 GB  -
          --ranks 4   4      115,200      7,680       1.06 GB      1.06 GB  -
...
== GPU sizing =========================================================================== ok
  The largest rank's predicted peak (the larger of the setup's and the steady state's, plus
  the memory outside Kokkos) against the memory per GPU, for --memory or this build's GPU.
  status  quantity                            value         units                 basis
          memory per GPU                             85.1   GB                    A100-80GB
          kept free                                   5     % of the memory       fragmentation and allocations during
                                                                                  the run
          outside Kokkos per GPU                      1.60  GB                    typical: CUDA's context and kernels'
                                                                                  local memory on an A100
  ok      most cells per GPU                  9,226,381     owned and halo cells  8.59 kB per cell + 3.43 MB, at the
                                                                                  setup's peak
  ok      fewest GPUs                                 1     GPUs                  largest part 460,800 owned + 0 halo
                                                                                  cells, predicted peak 5.56 GB (from
                                                                                  the partitioner)
          most GPUs with halo < 10% of owned          4     GPUs                  doubling from the fewest
          wall time per unit simulated time          30.0   s                     on 4 GPUs, by the cost model (Cost)

== Cost ===================================================================================
  Throughput of one rank alone: 53.5M cells/s (measured: 2D TENO-E 5, Euler on
  A100-SXM4-80GB (teno5_2d, 2026-11-09; +-20% between cases of one key)).
  Step time of the largest part: s (owned cells) + 1.14 ms + 37.7 ns per halo cell owned on
  another node, s the seconds per cell of one rank alone; NVIDIA A100-SXM4-80GB, 2026-11-22,
  fitted to 22 measured step times of 5 cases (1.9% rms; 20.1% on cases left out:
  es-air_dyn-plain@9da4ab1 41.3%, ws64-main@9da4ab1 1.5%, ws128-main@a7a5432 5.6%,
  ws64-main@a7a5432 1.2%, st128-main@a7a5432 2.9%). Ranks per node: 8 GPUs per node.
  On 4 ranks, at the initial time step: efficiency 74%; wall times +-28% (one standard
  deviation of the throughput and the step-time model); GPU-hours: GPUs times wall hours.
  period                   simulated time [s]  steps   wall time  GPU-hours
  per unit simulated time  1                    9,109  30.0  s    0.0334
  per flow-through time    1.135               10,340  34.1  s    0.0379
  to run.t_stop            0.2                  1,822   6.00 s    0.00667

  By rank count, to run.t_stop: the largest part the run's partitioner makes (owned cells;
  halo over owned; parts its halo comes from) and its step time; efficiency: one rank's step
  time over ranks times this one's.
  ranks         nodes  owned cells  halo / owned  neighbors  efficiency  wall time  GPU-hours
   1            1      460,800       0.0%         0          100%        17.8  s    0.00494
   2            1      230,400       1.7%         1           90%         9.93 s    0.00551
   4 (--ranks)  1      115,200       6.7%         2           74%         6.00 s    0.00667
   8            1       57,600      13.3%         2           55%         4.04 s    0.00898
  16            2       28,800      20.7%         5           36%         3.06 s    0.0136
```

(From a CPU build; a GPU build counts GPU-hours and device memory.) Seconds
on 4 GPUs: this case does not need a cluster, and at 115,000 cells per GPU
would not use 4 GPUs well. Rules of thumb for choosing the ranks:

- **GPUs:** one rank per GPU, and enough cells per GPU to keep it busy:
  at 1M cells per GPU, 2D TENO-E scales at 93% from 1 to 16 GPUs, while a
  1M-cell mesh on 16 GPUs (62,500 cells each) runs at 39% efficiency
  ([Multi-GPU scaling](../guide/performance.md#multi-gpu-scaling)). Below a few
  hundred thousand cells per GPU, use fewer GPUs.
- **Memory:** `--memory` (a GPU such as `a100-80`, or a size per rank) gives
  the fewest GPUs the mesh fits on and the most cells per GPU, from the peak
  per rank (setup or steady state) and the memory CUDA itself takes, 1.5 to
  2.1 GB on an A100.
- **CPUs:** ranks × threads at most the cores of the node, typically one rank
  per socket or NUMA node, or per 8 cores, with `OMP_NUM_THREADS` threads each.
- **Time:** the job's time limit from the `to t_stop` line with a margin; a
  run longer than the queue allows runs as a chain of jobs (section 5).

## 3. Launch with a job script

[`tools/jobs/`](../../tools/jobs) has one script per launcher (they are also
installed in `share/mallard/tools/jobs/`):

| Script | Where | Launches with | Submit |
|---|---|---|---|
| `mpirun.sh` | The machine you are on | `mpirun` | `./mpirun.sh` |
| `slurm_single_node.sh` | One node under Slurm | `srun` | `sbatch slurm_single_node.sh` |
| `slurm_multi_node.sh` | Several nodes under Slurm | `srun` | `sbatch slurm_multi_node.sh` |
| `pbs.sh` | PBS Pro or Torque | `mpirun` | `qsub pbs.sh` |
| `kubernetes_job.yaml` | One Kubernetes pod with several GPUs | `mpirun` in the [release container](https://github.com/MatthewBonanni/mallard#container) | `kubectl apply -f kubernetes_job.yaml` |

They all do the same four things: start one rank per GPU (on CPUs, one per
group of cores), bind each rank to cores of its own, resume from the newest
`restart_*.restart` if there is one, and turn the scheduler's warnings into a
clean stop with a restart file. `mpirun.sh` runs on a laptop, so it is the one
to try first; without GPUs it starts one rank per 8 cores, and `NRANKS` and
`THREADS` override that:

```bash
NRANKS=2 THREADS=2 ./mpirun.sh > run.log 2>&1 &
```

The log starts with the header and, for parallel runs, where each rank runs:

```text
  Mallard            v0.8.0-90-g44aa87db
  Build              2D, double precision, Release, AppleClang 21.0.0.21000334
  Kokkos             5.2.2, Threads (2 threads)
  Device             Apple M4 Pro
  MPI                2 ranks, GPU-aware no
  ...
== Ranks ==================================================================================
  rank  host          CPUs  NUMA  threads
  0     laptop        -     -     2
  1     laptop        -     -     2
```

On a GPU node the same table names each rank's GPU, its PCI bus and NUMA
node, and the cores the rank is bound to. Mallard gives every rank its own GPU
by itself, the one nearest the rank's cores: there is nothing to set but one
rank per GPU and the core binding the scripts already do. If the placement
wastes hardware (two ranks on one GPU, a rank's cores on the other socket from
its GPU, more threads than cores), warnings follow the table, each with its
usual cause and fix in [the rank report](../guide/parallel.md#the-rank-report).
macOS cannot bind processes to cores, hence the `-` here.

`mallard check` before a long job, and the rank report in its first minute,
catch most of what goes wrong on a cluster before it costs a queue wait.

## 4. Watch and steer the run

Every `[output] check_interval` steps (50 here) the log prints a progress row.
Each column keeps one unit, given in the row under the names (`-` for the
simulated quantities of this nondimensional case), so a column reads straight
down; `written` counts the files written since the previous row, and a request
acted on prints a remark between the rows:

```text
== Run ====================================================================================
  done: of the run, by the stop that comes first; wall/step and throughput (cell updates per
  second): time stepping since the previous row; ETA: wall time to the stop; min and max:
  over the cells; troubled: cells where TENO selects stencils (shocks); written: files since
  the previous row, named in mallard.jsonl and the summary (--verbose: a line each).
  Nondimensional case (physics.units): no units.
         step           t        dt   done    wall/step  throughput        ETA     min rho       min p   max Ma  troubled  written
            -           -         -      %           ms     cells/s    h:mm:ss           -           -        -         %  files
            0  0.0000e+00  2.20e-04    0.0            -           -          -   1.400e+00   1.000e+00    1.827      0.00  1 vtu, 1 restart
           50  1.0258e-02  1.91e-04    5.1       107.00    1.08e+06    0:01:39   1.399e+00   9.987e-01    2.148      1.44  -
          100  1.9370e-02  1.81e-04    9.7       109.00    1.06e+06    0:01:41   1.399e+00   9.929e-01    2.463      1.57  -
```

What to look for in a long job:

- **`done` and `ETA`:** progress by whichever stop condition comes first, and
  the wall time left at the current rate. An ETA beyond the job's time limit
  means a chain of jobs (section 5).
- **`wall/step` and `throughput`:** the speed, in cell updates per second. Divided by the ranks, it is
  what `mallard check --throughput` takes for the next run. A drop partway
  through points at the machine (a slow node, a shared file system writing
  output) more often than at the solver.
- **`min rho`, `min p`, `max Ma`:** a minimum density or pressure heading
  for zero warns of a crash before it happens. A non-finite value stops the run
  with the last valid state written ([Divergence](../guide/running.md#divergence)).
- **`troubled`:** with TENO, the share of cells at shocks; it grows here as
  the reflected shocks lengthen.
- **`written`:** the files since the previous row, by kind; the summary and
  `mallard.jsonl` name them, and `--verbose` prints a line for each.

The same rows go, as JSON, to `mallard.jsonl` ([the run record](../guide/output.md#run-record-mallardjsonl)),
for scripts and dashboards. While the run goes, `mallard ctl` asks it directly,
through the socket `mallard.sock` in the case directory:

```bash
mallard ctl . status
```

```text
state: running
step: 107
t: 0.02054644664
dt: 0.000183095
cfl: 1
progress: 10.27%
stop_at: t_stop = 0.2
wall: 22.3 s
wall_per_step: 112 ms
cells_per_second: 1.03M
eta: 1m 41s
cells: 115200
ranks: 2
memory_host: 734.70 MiB (peak 928.89 MiB, rank 0)
monitors_step: 100
min_rho: 1.39867
min_p: 0.992887
max_mach: 2.46259
troubled_cells: 0.0157465
```

`checkpoint` writes a restart after the current step and carries on,
for instance before trying something risky with `mallard ctl . set`:

```bash
mallard ctl . checkpoint
```

```text
checkpoint at step 110, t = 0.0210926: restart_000110.restart
```

and the log shows it, with the restart counted in the next row:

```text
  >> step 110, t = 0.0210926: checkpoint: requested by mallard ctl
          150  2.8399e-02  1.81e-04   14.2        113    1.02e+06    0:01:40   1.397e+00   9.922e-01    2.756      1.74  2 restart
```

`mallard ctl` must run on the node of rank 0, in the directory the run was
started from (or with its path): on a cluster, log in to the job's first node
(`ssh`, or `srun --jobid=<job> --overlap` under Slurm), and in Kubernetes,
`kubectl exec job/mallard -- mallard ctl /work/case status`.
`mallard ctl . set` changes the stop time, wall-time limit and output
intervals of the running job; [Running and controlling jobs](../guide/running.md)
lists what it accepts.

### Run health

The progress rows say how fast the run goes; the run health says whether it
is still right. At each progress row Mallard also records, in the row's
`health` in `mallard.jsonl`, the smallest density, pressure and temperature
with the cell and step where they occurred, the troubled cells per rank, the
output time per step, and a conservation ledger: the change of the total
mass, momentum and energy against what crossed the boundaries. The log ends
with a summary of it, here at the end of the third job of section 5:

```text
== Health =================================================================================
  Lowest values at the progress rows, over the cells:
  quantity  value  units  step   at
  rho       1.39   -        850  (2.081, 0.2444)
  p         0.982  -        800  (1.981, 0.1361)
  T         0.703  -      1,000  (2.414, 0.1528)

  Shares of the cells at the last progress row:
  activity        all ranks [%]  least rank [%]  most rank [%]
  troubled_cells  5.36           3.97            6.75

  Conservation: the change of each total that the boundaries, sources and repairs do not
  explain, relative to the total's scale:
  total       unexplained change [-]
  mass        -1.6e-13
  momentum_x   9.6e-15
  momentum_y   1.8e-15
  energy       2.2e-13

  output        per step, slowest rank [ms]
  output_sync   0.738
  output_async  0.162
```

- **Lowest values:** the smallest value over the job, the step and the cell
  centroid where it occurred: where to look in the next snapshot. Mallard
  warns once in the log when the density or pressure falls below
  10<sup>-3</sup> of its domain mean, before it reaches zero.
- **Shares of the cells:** the troubled cells over the domain, then on the
  least and the most active rank. With MUSCL it is `limited_cells`, the
  cells whose limiter is below 0.9 (shocks and steep gradients).
- **Conservation:** the change of each total that the boundaries, sources
  and repairs do not explain, relative to the total. Round-off, as here, is a
  healthy run; Mallard warns above 10<sup>5</sup> machine epsilons, and
  anything near that is a bug to report, not a setting to tune.
- **`output`:** the time per step spent writing files, by the time loop
  (`output_sync`) and by the background writers (`output_async`), on the
  slowest rank. Next to `wall/step` it should stay small; when it grows on a
  cluster, the shared file system is the bottleneck.

Mixtures add `Repairs` (the composition clips of the chemistry) and
`Elements`; [Run health](../guide/output.md#run-health) has every field.
`mallard.jsonl` is flushed at each row, so a script can follow the health
while the job runs, from any node that sees the case directory:

```python
import json
for line in open("mallard.jsonl"):
    r = json.loads(line)
    if r["type"] == "progress" and "health" in r:
        h = r["health"]
        print(r["step"], h["margins"]["p"]["value"], h["activity"]["troubled_cells"]["rank_max"],
              max(abs(b["relative"]) for b in h["balance_run"].values() if b["checked"]))
```

```text
453 0.987578570833254 0 0
500 0.9896149397360391 0.05876736111111111 1.032430645373206e-13
...
1167 0.9859356686108751 0.06746527777777778 2.2217150853661987e-13
```

## 5. Stop, and resume from the newest restart

A scheduler ends a job with a signal: Slurm with `SIGUSR2` five minutes before
the time limit (`#SBATCH --signal=B:USR2@300` in the scripts), with `SIGTERM`
when it preempts or cancels the job, Kubernetes with `SIGTERM` when it evicts
the pod. The scripts turn each into a stop request: Mallard finishes the
current step, writes a restart and the final output, and exits with status 3.
Do here what the scheduler would, `SIGTERM` to the job script (Ctrl-C in a
terminal does the same):

```bash
kill -TERM %1
```

```text
          350  6.2896e-02  1.70e-04   31.4        126    9.13e+05    0:01:30   1.397e+00   9.895e-01    3.337      2.42  1 restart
Stopping after the current step (Ctrl-C again to stop now)
  >> step 364, t = 0.0652797: stop: stop requested by mallard ctl
          364  6.5280e-02  1.70e-04   32.6        126    9.18e+05    0:01:29   1.397e+00   9.904e-01    3.331      2.46  1 vtu, 1 restart

== Summary ================================================================================
  Ended (stopped): stop requested by mallard ctl, at step 364, t = 0.0652797
  phase          wall time [s]  of the total [%]
  setup          10.63           19.8
  time stepping  42.92           80.0
  diagnostics     0.003741        0.0
  output          0.0213          0.0
  total          53.65          100.0

  quantity            value       units    basis
  throughput            9.77e+05  cells/s  over 364 steps
  wall time per step  118         ms       time stepping
  written              43.5       MB       in 0.0228 s of writing, in the background

  Files (-: one file, appended to as the run goes):
  kind     files  index, or file
  vtu      3      solut/dmr.pvd
  restart  6      last restart_000364.restart
```

The stop says `mallard ctl` because that is how `mpirun.sh` asks: `mpirun`
would end the ranks at once on `SIGTERM`, so the script asks through the
socket instead (or with `SIGUSR2`, which `mpirun` forwards, before the time
loop has opened it). Open MPI then reports that a rank exited with status 3;
that is the stop, not an error. A scheduler's grace period between its
`SIGTERM` and the kill must cover a step plus a restart write.

Resuming is running the same script again. Its command line has `--restart
latest`, which on the first run found no restart file and started from
`[initialize]`; now it finds the newest complete one, `restart_000364.restart`,
and starts from it in place of the input's `[initialize]` table:

```bash
NRANKS=2 THREADS=2 ./mpirun.sh > run.log 2>&1 &
```

```text
  Initial state      restart from restart_000364.restart (step 364, t = 0.0652797)
  ...
         step           t        dt   done    wall/step  throughput        ETA     min rho       min p   max Ma  troubled  written
            -           -         -      %           ms     cells/s    h:mm:ss           -           -        -         %  files
          364  6.5280e-02  1.70e-04   32.6            -           -          -   1.397e+00   9.904e-01    3.331      0.00  -
          400  7.1405e-02  1.70e-04   35.7       127.00    9.05e+05    0:01:37   1.393e+00   9.906e-01    3.355      2.58  -
```

This time stop it with `mallard ctl`, which replies once the run has ended:

```bash
mallard ctl . stop
```

```text
stopped at step 453, t = 0.0803399; restart: restart_000453.restart
```

and run the script a third time, in the foreground, to the end:

```bash
NRANKS=2 THREADS=2 ./mpirun.sh > run.log 2>&1; echo "exit $?"
```

```text
exit 0
```

```text
  Ended (finished): t_stop = 0.2 reached, at step 1,167, t = 0.2
  phase          wall time [s]  of the total [%]
  setup           12.23          10.9
  time stepping   99.69          88.9
  diagnostics      0.03069        0.0
  output           0.03783        0.0
  total          112.1          100.0

  quantity            value       units    basis
  throughput            8.25e+05  cells/s  over 714 steps
  wall time per step  140         ms       time stepping
```

The exit status tells a job chain what to do next: 0, finished; 1, an error
or divergence (look before resubmitting); 3, stopped on request (resume).
Under Slurm and PBS the scripts resubmit themselves after a stop at the time
limit, up to `MAX_JOBS` times, so a run of days goes as a chain of
24-hour jobs with no one watching. After a preemption or `scancel` they do not:
resubmit the same script (or let the site's requeue do it), and it resumes
the same way. The Kubernetes Job starts a new pod after an eviction, which
resumes; an error, or a stop you asked for, ends the Job.

The three jobs leave one history: `mallard.jsonl` gets a `start` record at
each resume and an `end` record with the reason at each stop.
`plot_run.py` reads it and the last snapshot:

```bash
python3 $MALLARD/tutorials/cluster/plot_run.py . --out .
```

```text
job 1: steps 0 to 364, t = 0 to 0.06528: stop requested by mallard ctl
job 2: steps 364 to 453, t = 0.06528 to 0.08034: stop requested by mallard ctl
job 3: steps 453 to 1167, t = 0.08034 to 0.2: t_stop = 0.2 reached
```

![Top: density at t = 0.2 with the two ranks' halves of the domain. Bottom: simulated time against wall time over the three jobs, with the checkpoint and the two stops](../images/tutorials/cluster_run-light.svg#gh-light-mode-only)
![Top: density at t = 0.2 with the two ranks' halves of the domain. Bottom: simulated time against wall time over the three jobs, with the checkpoint and the two stops](../images/tutorials/cluster_run-dark.svg#gh-dark-mode-only)

The gaps between the jobs are their setups, about 11 s each here (mostly the
TENO stencils and the deeper halo they need): a chain of jobs pays the setup once per job, so make each job
long against it. The result does not depend on the stops: the solution in
`restart_001167.restart` is bit for bit that of an uninterrupted run on 2 ranks
(the files differ only in their run and snapshot block trailers, which record
when and where each was written, and by which run). A run can also resume on a different number of ranks
([Restarts](../guide/parallel.md#restarts)), for instance on whatever GPUs the
queue has free.

Restart files pile up, one per interval and per stop: keep the newest two
and delete the others as the run goes. A job killed while writing one leaves
a `.restart.partial` file, which `--restart latest` ignores; it also skips,
with a warning, a `.restart` file that does not read completely
([resuming](../guide/initialization.md#resuming-from-the-newest-restart)).

## 6. On a real cluster

Copy the script for the scheduler into the case directory and fill in the
lines marked `<...>`: nodes, GPUs and cores per node, the time limit, the
modules Mallard was built with, and `MALLARD` if `mallard` is not on the
`PATH`. For the full-size case on one node of 4 GPUs under Slurm:

```bash
cp $MALLARD/examples/double_mach/input.toml .
cp $MALLARD/tools/jobs/slurm_single_node.sh .
# set --ntasks-per-node=4, --gpus-per-node=4, --cpus-per-task=<cores / 4>, --time
sbatch slurm_single_node.sh
```

and add a `[[write_data]]` restart writer to the input as in section 1. Then:

- **Several nodes:** `slurm_multi_node.sh`, from a directory every node sees.
  Build with `-DMallard_GPU_AWARE_MPI=ON` or `-DMallard_ENABLE_NCCL=ON` so
  halos go between GPUs directly; the script has the environment variables
  some MPIs need for it.
- **PBS:** `pbs.sh` does the same, with a timer for the walltime since PBS
  warns too late to write a restart.
- **Kubernetes:** `kubernetes_job.yaml` runs one pod with several GPUs on a
  persistent volume (`kubernetes_pvc.yaml`), `kubernetes_files.yaml` copies
  cases in and results out, and `kubernetes_mpijob.yaml` (Kubeflow MPI
  Operator) runs over several nodes; [Kubernetes](../guide/running.md#kubernetes)
  describes them.

In each, check the rank report in the first minute (one rank per GPU, no
warnings), then follow the progress rows or `mallard ctl status` as above, and
read the run health at the end of each job.
[Job scripts](../guide/running.md#job-scripts) has the scripts' details:
signals and grace periods; [GPUs and cores](../guide/parallel.md#gpus-and-cores)
has binding with other MPIs.

## 7. Things to try

- **Resume on another rank count.** Stop the run, then resume with
  `NRANKS=1` or `NRANKS=3`: the log reports the new partition and the run
  carries on from the same state.
- **A file-based stop.** With `[run] control_file_interval = 10`, `touch STOP`
  in the case directory stops the run as `mallard ctl . stop` does, from any
  node that sees the directory.
- **Change the run as it goes.** `mallard ctl . set t_stop=0.25` extends the
  run; `set write_data.solut/dmr.time_interval=0.01` writes snapshots twice as
  often.
