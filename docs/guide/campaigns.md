# Campaigns

A campaign runs one case at many points of a parameter space: a sweep over a
Reynolds number, a sampled design over several parameters, a mesh or time-step
refinement study, or a mix of them. One file declares it: the base case, the axes,
the quantities to keep. `mallard campaign` then writes a case directory
per point, runs the points (on this machine or as Slurm, PBS or Kubernetes jobs),
picks up where it stopped when run again, and reduces every run to one table.
The solver is the same `mallard -i input.toml` as for a single case.

```toml
# campaign.toml
base = "input.toml"

[[axis]]
name = "Re"
values = [60, 80, 100, 130, 160]
set = {"physics.mu" = "0.2 / Re"}

[[qoi]]
name = "Cd"
file = "forces_cylinder.csv"
value = "(F_X_PRESSURE + F_X_VISCOUS) / 0.02"
window = ["stationary", "end"]
```

```bash
mallard campaign run campaign.toml       # run every point, two at a time with concurrency = 2
mallard campaign status campaign.toml    # what each point is doing
mallard campaign results campaign.toml   # campaign.results.csv: a row per point
```

The [campaigns tutorial](../tutorials/campaigns.md) runs the cylinder at five
Reynolds numbers and on three meshes, end to end; the
[sampling tutorial](../tutorials/sampling.md) samples the oblique shock over two
parameters with a Sobol design, against theory, and continues each point from its
nearest neighbor.

## Commands

| Command | Does |
|---|---|
| `plan` | Writes every point's directory (its `input.toml`, `point.json` and links to the base case's files) and lists the points; runs nothing. `--force` |
| `run` | Plans, then runs the points that are not done, `[run] concurrency` at a time, retrying failures; `--only PATTERN`, `--retry`, `--concurrency N`, `--no-wait`, `--force` |
| `status` | Each point's state (`pending`, `running`, `done`, `failed`), attempts, time reached, wall time and outcome; `--only PATTERN` |
| `results` | The table of QoIs: `NAME.results.csv` next to the campaign file `NAME.toml`, or `--output FILE` (`.parquet` with pyarrow); `--only PATTERN` |
| `convergence` | Observed order, extrapolated value and GCI of each QoI over the refinement axis, per group of the other axes (`--axis NAME`, `--order P`) |

`--only PATTERN` keeps the points whose names match a shell pattern (`'Re-1*'`;
repeat it for several), `--retry` runs again the points that used up their
attempts in an earlier `run`, `--concurrency N` overrides `[run] concurrency`,
`--no-wait` returns once what can start has started, and `--force` starts afresh
the points whose input the campaign changed (see
[Running and resuming](#running-and-resuming)). `run` exits with 1 when a point
failed (with `--no-wait`, only when one has failed so far), `convergence` when a
group could not be studied. Every command takes the campaign file and
`--format json` (one JSON object, for scripts). `mallard campaign` runs the driver of the
[Python package](python.md) the install has, `python -m mallard.campaign`, with
`python3` or the interpreter `MALLARD_PYTHON` names; it needs only numpy. Either
form takes the same commands and options; run directly, the driver runs the
`mallard` that `MALLARD_EXECUTABLE` names, else the one on `PATH`.

## The campaign file

The file is checked like an input: a key no table reads is an error that names
it. Paths are relative to the campaign file.

| Key | Default | Meaning |
|---|---|---|
| `base` | required (or `template`) | The input file every point starts from |
| `template` | | Instead of `base`: a [`mallard new`](cli.md#mallard-new) template, made once into `DIRECTORY/_base` |
| `quick` | `false` | With `template`: its quick version |
| `prepare` | | A shell command run once in the base case's directory before planning (e.g. making the mesh); it leaves a `.prepared` file there, and runs again once that file is deleted |
| `directory` | `"points"` | Where the point directories go |
| `links` | the files `mallard files` lists | Files (or shell patterns) of the base case's directory each point links to; without it, the relative paths [`mallard files`](cli.md#mallard-files) lists for the base input (its mesh, tables, profiles) |

### Axes: `[[axis]]`

| Key | Default | Meaning |
|---|---|---|
| `name` | required | The axis (letters, digits and `_`, and `.` and `[]` for a solver key); also the solver key it sets when there is no `set` (`"physics.mu"`) |
| `values` | | The values: numbers, strings or booleans |
| `range` | | Instead of `values`: `[low, high]`, with `n` points in a product design, or sampled by a sampled design |
| `n` | | Points of a `range` in a product design, evenly spaced from `low` to `high` (by the logarithm with `"log"`); a sampled design takes no `n` here |
| `spacing` | `"linear"` | `"log"`: a range spaced (and sampled, and measured for continuation) by its logarithm |
| `set` | the key `name` | Solver keys and their values for this axis (`{}`: none, for an axis only other expressions read) |
| `kind` | `"parameter"` | `"mesh"` or `"time"`: a [refinement axis](#refinement-studies) |
| `command` | | A shell command run in each point's directory when it is written, e.g. to make its mesh, with `{...}` replaced as in `set`; it runs again only when its text changes |

A key of `set` is a path into the input: `physics.mu`, `run.t_stop`, and an
entry of an array of tables by its index or by its `name`, `zone` or `prefix`:
`boundaries[farfield].u`, `write_data[0].time_interval`. A value is a number,
boolean or list as written; a string that reads an axis is arithmetic of the
axes (`"0.2 / Re"`, with `sqrt`, `exp`, `log`, `sin`, `cos`, `round`, `min`,
`max`, `pi` ...); a string with `{...}` is text with each braced expression
replaced by its value (`"mesh_{round(96 / h)}.msh"`); any other string is
itself (`"HLLC"`). Lists apply this to each element, so `["U", 0.0]` is a vector
of the axis `U` and zero.

### Designs: `[design]`

| Key | Default | Meaning |
|---|---|---|
| `type` | `"product"` | `"product"`: every combination of the axes' values. `"latin-hypercube"` or `"sobol"`: `n` samples of the `range` axes, times every combination of the `values` axes |
| `n` | | Samples of a sampled design |
| `seed` | `1` | The Latin hypercube's random seed (the same seed, the same design) |

The Latin hypercube ([McKay et al. 1979](../references.md#mckay-1979)) puts one sample in each of `n` equal
intervals of every axis. The Sobol points are unscrambled, from the direction numbers of
[Joe and Kuo (2008)](../references.md#joe-kuo-2008), up to
10 sampled axes; take `n` a power of two for their balance. Points are named by
their values (`Re-100`, `mu-0.001_h-0.5`), sampled points also by their index.

### Running: `[run]`

| Key | Default | Meaning |
|---|---|---|
| `launcher` | `"local"` | `"local"`, `"slurm"`, `"pbs"` or `"kubernetes"` |
| `concurrency` | `1` | Points running (or jobs queued) at once |
| `retries` | `0` | Runs again of a failed point, from its newest restart file when it wrote one |
| `ranks` | `1` | (local) MPI ranks per point, under `mpirun` |
| `mpirun` | `"mpirun"` | (local) The MPI launcher command |
| `threads` | | (local) `--kokkos-num-threads` of each point |
| `args` | `[]` | (local) More arguments for `mallard` |
| `script` | | (schedulers) The job script each point runs: a copy of one of the [job scripts](parallel.md#job-scripts) edited for the machine |
| `submit_args` | `[]` | (schedulers) More arguments for `sbatch`, `qsub` or `kubectl` |
| `job_prefix` | `"mallard"` | (schedulers) Job names are `PREFIX-POINT` |
| `container_root` | | (kubernetes) The campaign directory's path in the container |
| `poll` | 0.2 s local, 15 s schedulers | Seconds between checks of the running points |

### Quantities of interest: `[[qoi]]`

| Key | Default | Meaning |
|---|---|---|
| `name` | required | The QoI's column in the results table: letters, digits and `_`, not the name of an axis or of another QoI |
| `file` | required | A CSV file a run writes, relative to its directory: forces, integrals, probes |
| `value` | required | An expression of the file's columns and the axes, e.g. `"(F_X_PRESSURE + F_X_VISCOUS) / 0.02"` |
| `reduce` | `"mean"` | `mean`, `last`, `min`, `max`, `rms`, `std`, `amplitude` (half the peak-to-peak), `frequency` (of the largest spectral peak) |
| `window` | the whole run | `[start, end]`: times, `"stationary"` as the start (the end of the initial transient), `"end"` as the end |
| `scale` | `1` | Multiplies the result: a number or an expression of the axes (a frequency times D / U is a Strouhal number) |

## Running and resuming

A point's state comes from its own [run record](output.md#run-record-mallardjsonl)
(`mallard.jsonl`): `done` when its last part ended with outcome `finished` (or
was stopped by a trigger), `failed` when it ended otherwise or has no end record
and is not running. Each point also keeps `campaign.status.json` (its attempts,
process or job, times) and `mallard.out` (what it printed). So `run` resumes:
points done are left alone, points still running from an earlier `run` are
followed, and the rest start. A failed point gets `retries` more attempts in each
`run`, each from its newest restart file when it wrote one (`mallard --restart
latest`); once out of attempts it waits for `run --retry`.

Changing the campaign changes the inputs of the points it plans. A point that has
already run keeps its directory, and `plan` and `run` refuse to change its input:
move it aside, or `--force` to move it to `NAME.<date>-<time>` and start it
afresh. One driver at a time works on a campaign directory: `run` holds a lock,
`DIRECTORY/.campaign.lock`.

With a scheduler, each point's job is the `script` submitted from its directory
(`sbatch --job-name=PREFIX-POINT --chdir=DIR`, `qsub -N PREFIX-POINT`, `kubectl
apply` of the manifest with `{name}` and `{workdir}` replaced), and the point is
running while the scheduler has a job of that name (`squeue -n`, `qselect -N`,
or for Kubernetes a job that has not completed or failed). The scripts of `tools/jobs/`
resubmit themselves after a time limit and resume from the newest restart; that
stays the same point. `run --no-wait` submits what can start and returns; `status`
and `run` follow the jobs later.

## Results

`results` reduces every finished point. The table has one row per point: its
name, its axis values, its status, each QoI and, for a mean, `<name>_ci`, the
half-width of a 95% confidence interval from 20 batch means, then the provenance:
the run's `run_id`, `mallard_version` and `mallard_git_sha` (from its run
record), `t_end`, `wall`, the SHA-256 of its `input.toml` and its directory. A
QoI of a point not done is empty.

The samples of a run are correlated in time, so the interval is not that of
independent samples. The window's $n$ samples (the last $20m$ of them, $m = \lfloor n/20 \rfloor$)
are cut into 20 consecutive batches of $m$; for batches much longer than the
correlation time their means $\bar y_1, \dots, \bar y_{20}$ are nearly independent,
and the interval is

$$
\bar y \pm t_{0.975,\,19} \frac{s_b}{\sqrt{20}}, \qquad t_{0.975,\,19} = 2.093,
$$

with $s_b$ the standard deviation of the batch means. A window too short for
batches longer than a period of the flow gives too narrow an interval.

A `"stationary"` window starts where MSER-5 ([White 1997](../references.md#white-1997))
puts the end of the initial transient. Of the means $Z_1, \dots, Z_k$ of batches
of 5 samples, it drops the leading $d$ that minimize the variance of the mean of the rest,

$$
d^\ast = \arg\min_{0 \le d \le k/2} \frac{1}{(k-d)^2} \sum_{i=d+1}^{k} \left(Z_i - \bar Z_{d}\right)^2,
\qquad \bar Z_d = \frac{1}{k-d} \sum_{i=d+1}^{k} Z_i,
$$

and the window starts at sample $5 d^\ast$: a long transient raises the spread of
what is kept, a short series the factor $1/(k-d)^2$, and the minimum balances them. `frequency` takes the spectrum of the signal
resampled uniformly over the window, its mean removed and a Hann window applied,
and places the largest peak between bins by a parabola through the log magnitudes.

## Refinement studies

A `kind = "mesh"` axis lists relative cell sizes, `h`, from coarse to fine in any
order. Without `set`, it scales the base mesh's `Nx`, `Ny` and `Nz` by `1 / h`; a
mesh file is made per point by `command` instead, such as
`gmsh cylinder.geo -2 -setnumber refine {1 / h} -o cylinder.msh`. A
`kind = "time"` axis scales `[run] dt`, or `cfl`, by its value.

`convergence` groups the points by the other axes and runs
[`mallard post convergence`](convergence.md) on each group's finished points, with
their QoIs given through `--values`: the order, extrapolated value, GCI and verdict
of each QoI are that command's, by the procedure of
[Celik et al. (2008)](../references.md#celik-2008). A mesh study's
sizes are the runs' $(1/N)^{1/d}$ from their cell counts; a time study gives its
values as `--sizes`. The reports go to `NAME.convergence/<group>.json` next to the campaign file
`NAME.toml`, and the values to `NAME.convergence/<group>.values.json`.

## Continuation

```toml
[continuation]
weights = {h = 0.2}   # optional: how much each axis counts in the distance (default 1)
```

With `[continuation]`, every point but the first of each set starts from the
final state of its nearest point: the last restart file that point wrote, remapped
onto its mesh ([`[initialize] type = "remap"`](initialization.md#remap-from-another-mesh)),
so a point at a new Reynolds number or on a finer mesh skips most of its
transient. Distances are over the numeric axes, each scaled to its range (log
axes by their logarithm) and weighted; points that differ in a non-numeric axis
never continue each other. The sources form a tree grown from the first point
(each point's source is the nearest one already in it), so a point waits only
for its source, and points with finished sources run concurrently. A point whose
source failed starts from the base input's initial state. The base input needs a
`[[write_data]]` entry with `format = "restart"`. Each continued point's
`point.json` records its source, and its `input.toml` the remap it starts from.

| Key | Default | Meaning |
|---|---|---|
| `from` | `"nearest"` | `"nearest"`: continue each point from its nearest point; `"none"`: start every point from the base input, as without the table |
| `weights` | 1 for every axis | A table of axis names and weights, at least 0: how much each axis counts in the distance (0: not at all) |
| `degree` | 2 | The remap's `degree`: of each source cell's least-squares polynomial |
| `limiter` | `"bounds"` | The remap's `limiter`: `"bounds"` (no new extrema) or `"none"` |

## Pitfalls

- **One driver.** `run` holds a lock on the campaign directory; a second `run`
  of the same campaign refuses to start. `status` and `results` are always safe.
- **Windows and transients.** A mean over a window that starts in the transient
  is biased. Use `"stationary"`, or a start after it, and check `<name>_ci`.
- **Too few samples.** `frequency` needs several periods in the window; its
  resolution is about one over the window's length, refined by the peak fit.
- **The time of a continued point.** A remap continues the source's step and time, so the end time
  grows along a chain of continued points; give `t_stop` room for the whole chain (or stop each run by a
  [trigger](running.md#triggers)). A point that starts at or past `t_stop` runs no steps, and its QoIs
  are `nan`.
- **Continuation that does not pay.** A flow that forgets its initial state quickly, such as a supersonic
  one, can take longer from a neighbor's state than from its own initial state; measure it on a few
  points first, as the [sampling tutorial](../tutorials/sampling.md#5-continuation) does.
- **A string that is not meant as arithmetic.** A `set` string that reads an
  axis is evaluated; spell such a value with braces, `"{Re}"`, if you want text.

## See also

- [Campaigns tutorial](../tutorials/campaigns.md): a Reynolds-number sweep and a mesh study of the cylinder
- [Sampling tutorial](../tutorials/sampling.md): a Sobol design over two parameters against theory, with continuation
- [Grid convergence](convergence.md): the method of `convergence`
- [Parallel runs](parallel.md): the job scripts the schedulers run
- [Python package](python.md): reading the points' output
- [Design note](../design/campaigns.md)
