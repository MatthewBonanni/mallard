# Simulation campaigns

Status: proposed ([#438](https://github.com/MatthewBonanni/mallard/issues/438)).
A campaign is one base case run at many points of a parameter space: a sweep, a
sampled design, a mesh or time-step refinement study, or a combination. Today
each one is a bespoke script (`examples/premixed_flame/flame_sweep.py`, the
validation drivers, the API cookbook's `sweep.py`). This note decides how
`mallard campaign` turns that into one declared, resumable workflow with one
results table.

## What exists

Every piece a campaign needs at a point is already in the solver or the package,
so the solver does not change:

| Need | Existing piece |
|---|---|
| A base case | an input file, or `mallard new` templates ([#368](https://github.com/MatthewBonanni/mallard/issues/368)) |
| A point's input | `--set key=value`, `mallard input resolve` (every key explicit) |
| Launching | `tools/jobs/` scripts: `mpirun`, Slurm, PBS, Kubernetes ([#330](https://github.com/MatthewBonanni/mallard/issues/330)); copy-and-edit, no submit layer |
| Continuation | `--restart FILE` on the same mesh; `[initialize] type = "remap"` across meshes ([#323](https://github.com/MatthewBonanni/mallard/issues/323)); `mallard check --restart` for what a changed key does ([#1534](https://github.com/MatthewBonanni/mallard/pull/1534)) |
| Raw QoIs | the run log `mallard.jsonl` and run record ([#376](https://github.com/MatthewBonanni/mallard/pull/376)); monitors (integrals, forces, probe reductions); `mallard post extract` |
| Stationarity, CIs | `[statistics.convergence]` (MSER-5, batch-means CIs, [#337](https://github.com/MatthewBonanni/mallard/issues/337)) |
| Observed order, GCI | `mallard post convergence` ([#338](https://github.com/MatthewBonanni/mallard/issues/338)) |
| Reading output from Python | `mallard.run_record`, `mallard.open`, `mallard.command` ([#340](https://github.com/MatthewBonanni/mallard/issues/340)) |

What is missing is the layer over them: expanding axes into points, running
them with bounded concurrency, status, retries and resume, choosing a
continuation source, reducing each run to declared QoIs, and the study-level
analysis.

## Decisions

1. **Points are processes, not in-process solvers.** Each point is a case
   directory (`<campaign>/points/<id>/input.toml`, resolved) run by
   `mallard -i input.toml` through a launcher. Not the Python bindings
   (#1410–#1620) and not `mallard session` (#1340): a point must be able to
   take its own Slurm allocation or Kubernetes pod and its own rank count,
   survive the driver dying, and be rerun or inspected by hand as an ordinary
   case. The API cookbook's `sweep.py` stays the recipe for a handful of
   in-process runs in a script; a campaign does not depend on the bindings and
   works with any build. The campaign state lives on disk
   (`campaign.state.json` plus each point's run log), so resuming is running the
   same command again.
2. **The driver is Python, in the `mallard` package** (`mallard.campaign`), as
   the issue says: sampling designs, scheduler submission, tables and plots are
   ordinary Python, and it depends only on numpy (matplotlib and pyarrow as
   extras for plots and Parquet), run as `python -m mallard.campaign`. Whether
   `mallard campaign` also runs it is pending (below).
3. **`campaign.toml` is strict like an input.** Every key is read through one
   checked reader; an unknown or unused key is an error naming the key. Keys
   are listed with defaults on the guide page (they are not solver input keys,
   so not in `docs/input.md`'s catalog). Shape:

    ```toml
    base = "input.toml"            # or: template = "cylinder" (mallard new)
    [[axis]]                       # a named parameter and its values
    name = "Re"
    values = [50, 100, 150, 200]   # or: range = [50, 200], n = 4, spacing = "log"
    set = {"physics.mu" = "0.2 / Re"}  # solver keys as expressions of the axes
                                   # (default: the axis name is the key)
    [[axis]]
    name = "h"
    kind = "mesh"                  # refinement: generated meshes by Nx, Ny, Nz;
    values = [1.0, 0.7, 0.5]       # mesh files by a command (gmsh -setnumber refine {1 / h})
    [design]                       # optional: sample the range axes instead
    type = "sobol"                 # "product" (default), "latin-hypercube", "sobol"
    n = 32
    [run]
    launcher = "local"             # "local", "slurm", "pbs", "kubernetes"
    concurrency = 2
    retries = 1                    # a retry restarts from the point's newest restart
    [continuation]                 # optional: from the nearest finished point
    [[qoi]]
    name = "Cd"
    file = "forces_cylinder.csv"   # a CSV a run writes
    value = "(F_X_PRESSURE + F_X_VISCOUS) / 0.02"
    reduce = "mean"                # last, min, max, rms, std, amplitude, frequency
    window = ["stationary", "end"] # MSER-5's end of the transient
    ```

4. **Refinement analysis reuses `mallard post convergence`.** A mesh or
   time-step axis groups its points by the other axes and runs the existing
   command on each group, so observed order, Richardson extrapolation and GCI
   have one implementation. A QoI is an expression, a window and a reduction,
   which the command's table columns cannot express, so the command gains
   `--values NAME.json`: quantities computed elsewhere, one object per run, with
   the runs still giving cell counts, inputs and design order. Summary statistics
   and sensitivities over parameter axes are a follow-up.
5. **Continuation picks a source, the solver does the rest.** The sources are a
   nearest-neighbor tree over the axes scaled to their ranges, so a point waits
   only for its source. A continued point always starts at t = 0 from its
   source's last restart, remapped (`[initialize] type = "remap"`, exact on the
   same mesh): never `--restart`, whose continued time would shift every QoI's
   window. Without `[continuation]` every point is independent.
6. **One results table.** `NAME.results.csv` for `NAME.toml` (or `.parquet`):
   one row per point, its axis values, each QoI with the 95% batch-means interval
   of a mean, status, and provenance (input hash, run ID, Mallard version and git
   hash from the run record, end time, wall time, directory).

## The front end (pending)

Pending a decision. The driver runs as `python -m mallard.campaign`
whatever is chosen; option A is a thin last layer of the stack that can be
dropped or changed.

The CLI rule is one command table in C++ (`cli::commands()`), from which help,
docs and completion are made. A Python driver fits it in one of three ways:

- **A. A `mallard campaign` row that runs `python -m mallard.campaign`** with the
  installed package (the build already installs it; `Mallard_ENABLE_PYTHON` is
  on by default). One home, help and completion from the table; the cost is the
  first `mallard` command that needs a Python at run time, with a clear error
  when there is none. Recommended.
- **B. Python only**: `python -m mallard.campaign` or a `mallard-campaign`
  console script. No C++ change, but a second CLI outside the table.
- **C. In C++.** Keeps the solver's input reader, but rebuilds sampling,
  schedulers, tables and plots in C++ for no gain.

## Plan

A native stack, each layer tested against a mock solver (a script standing in
for `mallard` that writes a run log from its input) so tests need no build:

1. `campaign.toml` reader, axes and designs, point directories; `plan`
   (what would run).
2. Local launcher: `run`, `status`, retries, resume.
3. QoIs and the results table.
4. Refinement axes and `post convergence` per group.
5. Continuation.
6. Slurm, PBS and Kubernetes launchers from the `tools/jobs/` templates.
7. Guide page, tutorial (cylinder Reynolds sweep with St and Cd, mesh study
   with GCI, figures from real output) and a tiny example campaign in CI.
8. The front end, if option A: the `mallard campaign` row.
