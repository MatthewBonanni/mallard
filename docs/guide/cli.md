# Command line

Everything Mallard does goes through one command, `mallard`: `mallard -i input.toml`
runs a case, and subcommands create, check and control cases, convert meshes and
run the tests. `mallard --help` lists them by what they are for, and
`mallard <command> --help` (`-h` works too, anywhere in the arguments) shows a
command's page: what it does, every option with its default, examples and its
exit status. This page collects those pages as `mallard` prints them.

```sh
mallard new cylinder && cd cylinder     # a ready-to-run case
mallard check input.toml                # set it up without running: keys, mesh, time step, cost
mallard -i input.toml                   # run it
mallard ctl . status                    # from another terminal: how far it is
mallard -i input.toml --restart latest  # after a stop: resume from the newest restart file
```

A few things hold for every command:

- **Exit status:** 0 on success, 1 on failure and 2 on a usage error (an unknown
  option or command, a missing argument), which names the command's `--help`.
  A run stopped on request exits with 3.
- **Errors and warnings** go to stderr with a stable code and the docs that
  explain it (`error E-USAGE: ...`, [Warnings and errors](running.md#warnings-and-errors)).
- **Dimension:** `mallard` runs `mallard2d` or `mallard3d`, whichever the case
  needs, by its mesh; `--dim 2|3`, before or after the command, states it.
- **Parallel runs:** start `mallard` under `mpirun` (or `srun`); Kokkos options
  (`--kokkos-num-threads=8`, `--kokkos-device-id=1`) go after the command
  ([Running in parallel](parallel.md)).
- **From Python:** the commands with `--format json` (`info`, `diff`, `check`,
  `list`, `post extract`, `post convergence`, `post signal`) are functions of the
  [Python package](python.md), `mallard.info(path)` and `mallard.post.extract(files, latest=True)`,
  which run the command and return its JSON as a dict.
- **Programs that drive Mallard** (a GUI, a workflow tool) start with
  `mallard version --format json`: its build and the schema of each interface
  below. Each interface's JSON carries the same `schema` and integer `version`;
  an addition (a member, a record type) keeps the version, and a change that
  breaks a reader increments it.

| Interface | Where | Schema |
|---|---|---|
| Capabilities | `mallard version --format json` | `mallard-capabilities` |
| Key catalog | `mallard list keys [INPUT] --format json` | `mallard-key-catalog` |
| Check report | `mallard check INPUT --format json` | `mallard-check` |
| Case view | the `view` of `mallard check INPUT --view DIR --format json` and of `mallard info MESH --view DIR --format json`; each block's field data ([The case view](input_files.md#the-case-view)) | `mallard-case-view` |
| Run log | `mallard.jsonl`, its start record | `mallard-run-log` |
| Run block | every output file ([Run block](output.md#run-block)) | `mallard-run` |
| Snapshot block | every snapshot and restart file | `mallard-snapshot` |
| Probe sampling block | probe files | `mallard-probe-sampling` |
| Run directory | `mallard info RUN_DIR --format json` | `mallard-run-directory` |
| Run files | `mallard files RUN_DIR --format json\|jsonl` and `mallard files --hash FILE... --format json\|jsonl` ([Copying a run](output.md#copying-a-run-mallard-files); JSON Schema [`mallard-run-files.v1`](https://github.com/MatthewBonanni/mallard/tree/main/schemas)) | `mallard-run-files` |
| Run control | `mallard ctl`, the control socket ([Running](running.md#controlling-a-run-from-anywhere)) | `mallard-run-control` |
| Run endpoint | `mallard.run.json` and the run registry ([Running](running.md#the-endpoint-record)) | `mallard-run-endpoint` |
| Run launch | `mallard -i INPUT --detach` | `mallard-run-launch` |
| Grid convergence | `mallard post convergence --format json` | `mallard-convergence` |
| Pack manifest | `manifest.json` of `mallard pack` | `mallard-pack` |
| Gas models | `mallard list models [INPUT] --format json` ([Gas models](thermochemistry.md#gas-models); JSON Schema [`docs/schemas/gas-models.schema.json`](../schemas/gas-models.schema.json)) | `mallard-gas-models` |
| Case templates | `mallard list templates --format json` (JSON Schema [`docs/schemas/templates.schema.json`](../schemas/templates.schema.json)) | `mallard-templates` |
| Signal analysis | `mallard post signal --format json` | `mallard-signal` |
| Table check | `mallard table check FILE --format json` ([Tabulated chemistry](flamelet.md#checking-a-table-mallard-table-check)) | `mallard-table-check` |
| Expression functions | `mallard list expressions --format json` | `mallard-expressions` |
| Expression values | `mallard expression eval --format json` | `mallard-expression-eval` |

## Expressions from other programs

An editor that offers expressions (the GUI's expression builder, a script) takes
everything from Mallard rather than keeping a copy:

- **Which keys take one:** each such key of `mallard list keys --format json` (the
  catalog, or one case's keys with an input) has
  `"expression": {"variables": ["x", "y", "z", "t"]}`, or the subset it reads (`["t"]`
  for a region's motion); an array of expressions (`initialize.u`) is marked the same
  way. A case's own keys (`mallard list keys INPUT`) add `case_variables`, those
  of its species and data (`Y_O2`, `inflow_u`); the catalog lists the variables
  every case has, per build under `expression_by_dim` where 2D and 3D differ.
- **The language:** `mallard list expressions --format json` gives every function with
  `min_args`, `max_args` (`null`: any number) and a one-line description, and every
  constant with its value (`null` for `inf`), from the parser's own tables.
- **Previews:** `mallard expression eval --key KEY --expr TEXT --grid x=0:1:101`
  compiles the text as setup compiles the key's and evaluates it on the grid with the
  solver's own evaluator, on its device, so the values are the bits a run gets there;
  with `--format json` it returns the grid, its `shape` and the `values` (first
  `--grid` slowest), or the parser's `error` (`key`, `message`, `docs`) with exit
  status 1:

```sh
$ mallard expression eval --key initialize.rho --expr "1 + 0.1*x" --grid x=0:1:3 --format json
{"schema":"mallard-expression-eval","version":1,"key":"initialize.rho","expression":"1 + 0.1*x","variables":["x","y","z"],"grid":{"x":[0,0.5,1]},"shape":[3],"values":[1,1.05,1.1],"error":null}
```

## Shell completion

Tab completes `mallard`'s commands, their options and the values those take: input
files after `-i`, `latest` and `*.restart` files after `--restart`, template names
after `mallard new`, run directories and requests after `mallard ctl`, `2` or `3`
after `--dim`, sections and keys (`numerics.riemann_solver`) after `mallard list
keys`, and output fields after `--fields`, each item of the comma-separated list
(`--fields RHO,U,<Tab>`); after `mallard post derive --fields`, only the fields it
writes. An install puts the scripts where bash (with the
bash-completion package), zsh and fish look under its prefix:

| Shell | Installed as | Found without setup when |
|---|---|---|
| bash | `share/bash-completion/completions/mallard` | the prefix is `/usr` or `/usr/local`, or in `XDG_DATA_DIRS` |
| zsh | `share/zsh/site-functions/_mallard` | that directory is in `fpath` (it is for `/usr/local` on most systems) |
| fish | `share/fish/vendor_completions.d/mallard.fish` | the prefix is `/usr` or `/usr/local`, or in `XDG_DATA_DIRS` |

Otherwise, for a build tree, a Spack install or a prefix such as `~/mallard`,
load it from the shell's startup file; `mallard completion` prints it:

```sh
source <(mallard completion bash)     # ~/.bashrc
source <(mallard completion zsh)      # ~/.zshrc, after compinit
mallard completion fish | source      # ~/.config/fish/config.fish
```

The containers load the bash completion in every interactive shell. The script is
made from the same table as the help pages and from the catalogs `mallard list keys`
and `mallard list fields` print, so it completes exactly the commands, keys and
fields of the `mallard` that printed it; reload it after updating Mallard.

How the commands are laid out, and which are planned:
[design notes](../design/cli.md).

## Pages

<!-- BEGIN GENERATED pages -->

### mallard

```text
Usage: mallard -i input.toml [--restart FILE|latest] [--set KEY=VALUE...] [Kokkos options]
       mallard <command> [options]

Mallard solves the compressible Euler, Navier-Stokes and reacting-flow equations
on unstructured meshes, in 2D and 3D. mallard -i input.toml runs the case an
input file describes; the commands below create, check, control and maintain
cases.

mallard runs mallard2d or mallard3d, by the dimension of the case: that of its
mesh file, or, for a generated mesh, 3D when [mesh] sets Nz or Lz. --dim 2|3
states it.

Parallel runs start under MPI, with one rank per GPU or per group of cores:
mpirun -n 4 mallard -i input.toml. Kokkos options set the threads and devices of
each rank; on OpenMP builds, so do OMP_NUM_THREADS, OMP_PROC_BIND and
OMP_PLACES.

--restart latest resumes a run from where it stopped, whatever stopped it: a job
script runs the same command for the first job and every continuation. It skips,
with a warning, a restart file that does not read completely, and fails if no
restart file does.

Commands:
  Run
    mallard -i input.toml         Run a case
    mallard ctl                   Ask a running case for its status, a restart
                                  file or a stop, or change its settings, from
                                  anywhere
    mallard reactor               Integrate a 0D reactor, or benchmark the
                                  chemistry
    mallard campaign plan         Write the case directory of every point of a
                                  campaign (sweep, sample or refinement study)
    mallard campaign run          Run the points of a campaign that are not
                                  done, with retries; running it again resumes
    mallard campaign status       The state of every point of a campaign: done,
                                  running, failed, waiting or pending
    mallard campaign results      One table of a campaign: each point's axis
                                  values, quantities of interest and provenance
    mallard campaign convergence  Observed order, extrapolated value and GCI of
                                  each quantity of interest along a refinement
                                  axis
    mallard campaign keys         Every key of a campaign file: its type,
                                  default, accepted values and where it applies
  Set up
    mallard new                   Create a ready-to-run case from a template
    mallard input upgrade         Bring an input file from an older release up
                                  to date
    mallard input resolve         Write the input as a run uses it: every key
                                  explicit, defaults and preset included
  Inspect
    mallard check                 Set up a case without running it and report on
                                  it: keys, mesh, time step, memory, cost,
                                  environment
    mallard info                  What a mesh, snapshot, restart, probe or CSV
                                  file, or a run directory, holds
    mallard list fields           The output fields there are, or exactly those
                                  of one case
    mallard list species          The species of a case
    mallard list keys             The input keys there are, or exactly those of
                                  one case: type, units, default, values
    mallard files                 The files a case reads, or a run directory's
                                  manifest, for copying them to another machine
    mallard list units            The units quantities in input files take, with
                                  their dimensions and exact SI values
    mallard list models           The gas models a case chooses between, and the
                                  keys that select each
    mallard list expressions      The functions and constants of expressions,
                                  with their arguments
    mallard list templates        The case templates of mallard new
    mallard session               Hold a case and answer JSON-RPC requests on
                                  stdin and stdout: the interface for the GUI
                                  and scripts
    mallard expression eval       Evaluate an expression for a key on a grid of
                                  its variables, as the solver does
    mallard diff                  Compare two solutions field by field: norms of
                                  the difference, where it is largest, bitwise
    mallard table check           Check a flamelet table as a run reads it, and
                                  summarize it
  Mesh
    mallard mesh convert          Write a mesh file, or the mesh of an input
                                  file, as a Mallard HDF5 mesh
  Post
    mallard post extract          Probes, region integrals and snapshots of
                                  existing output, as the run would have written
                                  them
    mallard post derive           Derived fields of existing output (MACH, P0,
                                  Q_CRITERION, ...), as the run would have
                                  written them
    mallard post average          Means, RMS, covariances, PDFs and conditional
                                  statistics over saved snapshots, as
                                  [statistics] keeps them
    mallard post flame            Position, thermal thickness, consumption and
                                  displacement speed of a premixed flame in
                                  saved snapshots
    mallard post signal           Spectrum, autocorrelation and window
                                  statistics of a column of a probe, force or
                                  integral file
    mallard post convergence      Order of accuracy, extrapolated value and grid
                                  convergence index (GCI) of runs at several
                                  resolutions
  Share
    mallard pack                  One archive that reproduces a run, with a
                                  manifest of hashes
  Maintain
    mallard install verify        Check that this install works here: its
                                  environment, and a quick run of every solver
    mallard test                  Run the unit and regression tests
    mallard validate              Rerun validation cases and compare each
                                  published number with its reference
    mallard completion            Print the shell completion script for bash,
                                  zsh or fish
    mallard version               Print the version, or what this build supports

Options:
  -i FILE                  The input file (TOML). Required.
  --restart FILE|latest    Start from this restart file: replaces the input's
                           [initialize] with type = "restart". latest: the
                           newest complete restart file of the input's restart
                           writers (of the run that started last, then of the
                           highest step), or [initialize] if there is none.
                           Default: as [initialize] says.
  --verbose                A line for every file written, between the progress
                           rows. Default: the progress table's written column
                           counts them, and mallard.jsonl and the summary name
                           them.
  --detach                 Start the run in the background, in a session of its
                           own, and return once it has written its endpoint
                           record mallard.run.json: prints the launch as one
                           JSON object (run ID, directory, PID). The run's
                           output goes to mallard.out; mallard ctl controls it.
                           Not under mpirun: the session's run.launch starts
                           runs on several ranks.
  --log-format text|jsonl  text: the setup, the progress table and the summary
                           on stdout; jsonl: on stdout only the run record's
                           progress records, one JSON object per line as
                           mallard.jsonl has them, for live monitoring and
                           plotting, and the text on stderr. Default: text.
  --set KEY=VALUE          Change a setting before the first step, as mallard
                           ctl set does while the run goes on: the same keys
                           (n_steps, t_stop, t_wall_stop, check_interval,
                           control_file_interval, an output's or probe's
                           interval or time_interval, ...) and checks; a setting
                           it refuses is an error. Give it once per setting.
                           Each is a set event of mallard.jsonl, and mallard
                           pack's rerun command repeats it. Default: the input's
                           settings.
  --kokkos-*               Kokkos options, e.g. --kokkos-num-threads=8 (threads
                           per rank) or --kokkos-device-id=1 (the GPU; by
                           default each rank gets its own).
  -h, --help               Show this page.

Options of mallard before any command:
  --dim 2|3  --dim 2 runs mallard2d, --dim 3 mallard3d, for any command.
             Default: the dimension of the case's mesh.

Examples:
  $ mallard -i input.toml
  $ mallard -i input.toml --kokkos-num-threads=8
  $ mpirun -n 4 mallard -i input.toml
  $ mallard -i input.toml --restart solut/restart_010000.restart
  $ mpirun -n 4 mallard -i input.toml --restart latest

Exit status:
  0  the run reached a stop condition (n_steps, t_stop, t_wall_stop)
  1  an error, divergence included (the divergence report says why)
  2  usage error: an unknown option or command, no -i
  3  stopped on request (signal, mallard ctl stop, STOP file), restart written

mallard <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard
```

### mallard ctl

```text
Usage: mallard ctl <run-dir|run-id> status | checkpoint | stop [options]
       mallard ctl <run-dir|run-id> set <key>=<value> [<key>=<value> ...] [options]

Sends a request to a run and prints its reply. The run is named by its directory
or by its run ID (the run registry finds it); its endpoint record,
mallard.run.json, says where it runs, and ctl takes the first route that reaches
it: the control socket mallard.sock on the same host, srun --overlap into its
Slurm job, kubectl exec into its pod, ssh to the node of a PBS or LSF job, then,
for stop and checkpoint, a signal (SIGUSR2, SIGUSR1) by kill, scancel, qsig or
bkill. Control files only with --allow-files. Each request has an ID; the run
acknowledges it (accepted), then answers once it has acted (done), and records
both in its run log as control records.

status: step, t, dt, CFL number, progress, wall time per step, cells per second,
ETA, memory and the state of each trigger. checkpoint: write a restart file now;
the reply names it. stop: write a restart file and end the run (exit status 3).
set: change settings from the next step on: n_steps, t_stop, t_wall_stop (0
removes a limit; one must remain; times in seconds or with a unit, e.g.
t_wall_stop=2h), check_interval, control_file_interval, write_data.<prefix or
index>.interval or .time_interval, probes.<name>.interval or .time_interval,
forces.<zone>.interval, integrals.interval. ctl refuses other keys, and values
of the wrong type, before sending (mallard version --format json lists the keys
under control.settings). A SET file in run-dir does the same from anywhere the
directory is visible, with [run] control_file_interval: lines of key = value,
the run log the reply.

Options:
  --wait accepted|done  accepted: return once the run has queued the request;
                        done: once it has acted on it (the restart written, the
                        settings applied). Default: done.
  --timeout SECONDS     Give up after this long. Default: 30 s for accepted,
                        none for done (a step of a large run can take minutes).
  --format text|json    text: the run's reply; json: the result as one JSON
                        object (schema mallard-run-control), errors as {"error":
                        {...}}. Default: text.
  --id ID               The request's ID, to find its control records in the run
                        log. Default: a new UUID.
  --allow-files         If no other route reaches the run, write a STOP or
                        CHECKPOINT file in its directory (the run must poll for
                        them: [run] control_file_interval).
  --direct              Only the socket in RUN_DIR, on this host: what the
                        remote end of a route runs.
  -h, --help            Show this page.

Examples:
  $ mallard ctl runs/cylinder status
  $ mallard ctl runs/cylinder set t_stop=3.0 write_data.flow.time_interval=0.05
  $ mallard ctl 3a256c99-a024-4845-8b46-5848d430e28b stop --format json
  $ mallard ctl . checkpoint --wait accepted

Exit status:
  0  the run accepted or carried out the request
  1  no route reached the run, the run ended or refused the request, or the timeout passed
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-ctl
```

### mallard reactor

```text
Usage: mallard reactor -i input.toml [Kokkos options]

Integrates the adiabatic constant-volume reactor of the input's [reactor] table
(initial T, p and composition, end_time) with the solver's chemistry kernels,
and writes its temperature, pressure and mass fractions as CSV to reactor.output
(default reactor.csv). With a [benchmark] table, it advances states sampled
along the reactor's trajectory, replicated over many cells, and writes cells per
second to benchmark.output (default benchmark.csv). Runs on one rank.

Options:
  -i FILE     The input file, with a [reactor] table, or a [benchmark] table
              too. Required.
  --kokkos-*  Kokkos options, e.g. --kokkos-num-threads=8 (threads per rank) or
              --kokkos-device-id=1 (the GPU; by default each rank gets its own).
  -h, --help  Show this page.

Examples:
  $ mallard reactor -i input.toml
  $ mallard reactor -i benchmark.toml --kokkos-num-threads=8

Exit status:
  0  done
  1  an error in the input or the integration, or more than one rank
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-reactor
```

### mallard campaign

```text
Usage: mallard campaign <command> [options]

Simulation campaigns: parameter sweeps and samples, refinement studies,
continuation and quantities of interest.

Commands:
  mallard campaign plan           Write the case directory of every point of a
                                  campaign (sweep, sample or refinement study)
  mallard campaign run            Run the points of a campaign that are not
                                  done, with retries; running it again resumes
  mallard campaign status         The state of every point of a campaign: done,
                                  running, failed, waiting or pending
  mallard campaign results        One table of a campaign: each point's axis
                                  values, quantities of interest and provenance
  mallard campaign convergence    Observed order, extrapolated value and GCI of
                                  each quantity of interest along a refinement
                                  axis
  mallard campaign keys           Every key of a campaign file: its type,
                                  default, accepted values and where it applies

mallard campaign <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-campaign
```

### mallard campaign plan

```text
Usage: mallard campaign plan campaign.toml [--force] [--dry-run] [--format text|json]

Reads the campaign file: a base case, the axes it varies and how they are
combined or sampled. Writes one case directory per point, its input.toml the
base with the point's settings, and lists the points, running nothing. A point
that already ran keeps its directory; one whose input the campaign changed is an
error until --force moves it aside. --dry-run lists the points, their solver
keys and t_stop and writes nothing.

Runs the campaign driver, python -m mallard.campaign, with the Python package
this install has (share/mallard/tools) and this mallard for the runs. It needs
Python 3 with numpy: python3, or the interpreter MALLARD_PYTHON names. The
campaign file is described in docs/guide/campaigns.md.

Options:
  --force             Start afresh the points that already ran whose input the
                      campaign changed (their directories are moved aside).
  --dry-run           List the points, their solver keys and t_stop without
                      writing anything.
  --format text|json  text: a table; json: one JSON object, for scripts, and an
                      error as one too (its file, table, key and line). Default:
                      text.
  -h, --help          Show this page.

Examples:
  $ mallard campaign plan sweep.toml
  $ mallard campaign plan sweep.toml --dry-run --format json

Exit status:
  0  planned
  1  an error in the campaign file, or Python cannot be run
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-campaign-plan
```

### mallard campaign run

```text
Usage: mallard campaign run campaign.toml [--only PATTERN] [--retry] [--concurrency N] [--no-wait]
                           [--force] [--format text|json|jsonl]

Plans the campaign and runs every point that is not done, at most [run]
concurrency at a time, on this machine or through Slurm, PBS or Kubernetes
([run] launcher). A failed point is retried from its newest restart. A point
continued from a finished neighbor ([continuation]) waits for it. Running it
again after an interruption resumes: points done are skipped, points running are
followed.

Runs the campaign driver, python -m mallard.campaign, with the Python package
this install has (share/mallard/tools) and this mallard for the runs. It needs
Python 3 with numpy: python3, or the interpreter MALLARD_PYTHON names. The
campaign file is described in docs/guide/campaigns.md.

Options:
  --force                   Start afresh the points that already ran whose input
                            the campaign changed (their directories are moved
                            aside).
  --only PATTERN            Only the points whose names match this shell
                            pattern; repeat for several.
  --retry                   Run again the points that failed every attempt in an
                            earlier run of the campaign.
  --concurrency N           Points at a time. Default: [run] concurrency.
  --no-wait                 Return once the points that can start have started
                            (submitted, with a scheduler); mallard campaign
                            status follows them, and run again starts the rest.
  --format text|json|jsonl  text: progress lines on stderr and a table; json:
                            one JSON object, for scripts; jsonl: one JSON event
                            per line on stdout as it happens (a point started,
                            its progress, finished or failed), the last the
                            status; errors as in json. Default: text.
  -h, --help                Show this page.

Examples:
  $ mallard campaign run sweep.toml
  $ mallard campaign run sweep.toml --only 'Re-1*' --concurrency 4
  $ mallard campaign run sweep.toml --no-wait
  $ mallard campaign run sweep.toml --format jsonl

Exit status:
  0  every point is done (with --no-wait: none failed)
  1  a point failed, an error in the campaign file, or Python cannot be run
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-campaign-run
```

### mallard campaign status

```text
Usage: mallard campaign status campaign.toml [--only PATTERN] [--format text|json]

Lists each point with its axis values, state, attempts, simulated time (and the
t_stop it runs to), wall time and outcome, from the point directories and the
run records in them, without starting anything.

Runs the campaign driver, python -m mallard.campaign, with the Python package
this install has (share/mallard/tools) and this mallard for the runs. It needs
Python 3 with numpy: python3, or the interpreter MALLARD_PYTHON names. The
campaign file is described in docs/guide/campaigns.md.

Options:
  --only PATTERN      Only the points whose names match this shell pattern;
                      repeat for several.
  --format text|json  text: a table; json: one JSON object, for scripts, and an
                      error as one too (its file, table, key and line). Default:
                      text.
  -h, --help          Show this page.

Examples:
  $ mallard campaign status sweep.toml

Exit status:
  0  listed
  1  an error in the campaign file, or Python cannot be run
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-campaign-status
```

### mallard campaign results

```text
Usage: mallard campaign results campaign.toml [--only PATTERN] [--output FILE] [--format text|json]

Computes each [[qoi]] of every point from the CSV files its run wrote (an
expression of the columns over a time window, reduced to one number, with a 95%
confidence interval for a mean) and writes one row per point with its axis
values, status and provenance (input hash, run ID, Mallard version and git
hash).

Runs the campaign driver, python -m mallard.campaign, with the Python package
this install has (share/mallard/tools) and this mallard for the runs. It needs
Python 3 with numpy: python3, or the interpreter MALLARD_PYTHON names. The
campaign file is described in docs/guide/campaigns.md.

Options:
  --only PATTERN      Only the points whose names match this shell pattern;
                      repeat for several.
  --output FILE       The table: .csv, or .parquet with pyarrow. Default:
                      NAME.results.csv next to the campaign file NAME.toml.
  --format text|json  text: a table; json: one JSON object, for scripts, and an
                      error as one too (its file, table, key and line). Default:
                      text.
  -h, --help          Show this page.

Examples:
  $ mallard campaign results sweep.toml
  $ mallard campaign results sweep.toml --output sweep.parquet

Exit status:
  0  written
  1  an error in the campaign file, or Python cannot be run
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-campaign-results
```

### mallard campaign convergence

```text
Usage: mallard campaign convergence campaign.toml [--axis NAME] [--order P] [--format text|json]

Groups the points by every axis but the refinement one (a mesh or time axis) and
runs mallard post convergence on each group with the quantities of interest the
campaign computes for them, so the observed order, Richardson extrapolation and
grid convergence index come from one implementation.

Runs the campaign driver, python -m mallard.campaign, with the Python package
this install has (share/mallard/tools) and this mallard for the runs. It needs
Python 3 with numpy: python3, or the interpreter MALLARD_PYTHON names. The
campaign file is described in docs/guide/campaigns.md.

Options:
  --axis NAME         The refinement axis. Default: the campaign's only mesh or
                      time axis.
  --order P           The design order to compare with (mallard post convergence
                      --order). Default: the runs' scheme's.
  --format text|json  text: a table; json: one JSON object, for scripts, and an
                      error as one too (its file, table, key and line). Default:
                      text.
  -h, --help          Show this page.

Examples:
  $ mallard campaign convergence mesh_study.toml
  $ mallard campaign convergence mesh_study.toml --order 2 --format json

Exit status:
  0  studied
  1  a group could not be studied, an error in the campaign file, or Python cannot be run
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-campaign-convergence
```

### mallard campaign keys

```text
Usage: mallard campaign keys [--format text|json]

Lists the tables and keys of a campaign file, for an editor or a form: each
key's type, default (or what leaving it out means), accepted values, whether it
is required, and when it applies (the launchers a [run] key is for, the design
or the other key it goes with). The campaign driver reads the keys from the same
declaration, so the list is what it accepts.

Runs the campaign driver, python -m mallard.campaign, with the Python package
this install has (share/mallard/tools). It needs Python 3 with numpy: python3,
or the interpreter MALLARD_PYTHON names. The campaign file is described in
docs/guide/campaigns.md.

Options:
  --format text|json  text: a table; json: one JSON object, for scripts, and an
                      error as one too (its file, table, key and line). Default:
                      text.
  -h, --help          Show this page.

Examples:
  $ mallard campaign keys
  $ mallard campaign keys --format json

Exit status:
  0  listed
  1  Python cannot be run
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-campaign-keys
```

### mallard new

```text
Usage: mallard new <template> [directory] [--quick] [--force]
       mallard list templates

Creates a ready-to-run case from one of Mallard's examples or tutorials:
input.toml, run.sh, the mesh or initial-state script it needs, post.sh and a
README. The directory defaults to the template's name. Without a template, lists
them, as mallard list templates does.

Options:
  -l, --list  Deprecated: mallard list templates. List the templates.
  --quick     A coarse, short version that runs in seconds to a minute: for
              trying the steps, not for the physical result.
  --force     Write into a directory that is not empty.
  -h, --help  Show this page.

Examples:
  $ mallard list templates
  $ mallard new cylinder
  $ mallard new cylinder runs/cyl --quick

Exit status:
  0  the case was created, or the templates were listed
  1  the case could not be written
  2  usage error, no template given, or no template of that name

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-new
```

### mallard input

```text
Usage: mallard input <command> [options]

Commands on input files.

Commands:
  mallard input upgrade           Bring an input file from an older release up
                                  to date
  mallard input resolve           Write the input as a run uses it: every key
                                  explicit, defaults and preset included

mallard input <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-input
```

### mallard input upgrade

```text
Usage: mallard input upgrade old.toml > new.toml
       mallard input upgrade --check old.toml

Rewrites the renamed, moved and removed keys and options of an input file for
Mallard <version>, keeping its comments and layout, and writes it to standard
output; the changes go to standard error. A renamed key keeps its value and
comment, a moved key goes to the end of its new table, and a removed key is
commented out with a note. A file with nothing to change comes back byte for
byte; one with a renamed, moved or removed dotted key or key of an inline table
is reformatted, comments kept; a renamed option changes in place, also inside
inline tables.

Some renames depend on the case's dimension, which the command reads from the
input's mesh as a run does; when the mesh is not at hand, --dim states it.

Renamed keys still work, with a warning, for at least one minor release before
they are removed. mallard check lists deprecated keys as warnings and removed
ones as errors.

Options:
  --check     Write nothing: list the changes, with exit status 1 if there are
              any.
  --dim 2|3   The case's dimension, for renames that depend on it. Default: from
              the input's mesh, as a run finds it.
  -h, --help  Show this page.

Examples:
  $ mallard input upgrade old.toml > new.toml
  $ mallard input upgrade --check input.toml
  $ mallard input upgrade --dim 3 old.toml > new.toml

Exit status:
  0  the file was written (with --check: it is up to date)
  1  the file cannot be read or parsed (with --check: or it is out of date)
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-input-upgrade
```

### mallard input resolve

```text
Usage: mallard input resolve input.toml > full.toml

Writes to standard output the input the run uses: every key the setup reads,
with the value it takes, whether the input sets it, a numerics preset fills it
or it is the default. It runs the setup's input phase alone, which reads every
key and decides from them without the mesh, so it takes the same time on any
mesh and needs no mesh file (with none, --dim states the dimension); mallard
check finds the errors only the mesh shows. The errors of reads that do not
depend on each other ([run], [physics], [mesh], each [[boundaries]] and
[[write_data]] entry) are reported together. Renamed keys are under their new
names, quantities with units are plain numbers in the units the key documents,
keys are sorted and comments dropped. Keys the setup does not read are left out,
and so are tables the input leaves out, whose presence can turn a feature on.

The result runs bitwise the same as the input and resolves to itself. Every
output file's run block holds the same text (input.resolved), so a run's results
carry the full input that made them.

Options:
  --restart FILE      The input of the run as started from this restart file.
  --format toml|json  toml (default), or JSON: the resolved input as text, the
                      numerics preset as run blocks record it, the Preset row of
                      mallard check, the variables of each key that takes an
                      expression, by its path (those of its entry's data apart),
                      and complete, missing and diagnostics as mallard list keys
                      gives them (also of an input with errors).
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard input resolve input.toml > full.toml
  $ diff <(mallard input resolve a.toml) <(mallard input resolve b.toml)
  $ mallard input resolve input.toml --format json

Exit status:
  0  the resolved input was written
  1  errors in the input, or keys it does not use
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-input-resolve
```

### mallard check

```text
Usage: mallard check input.toml [options]
       mallard check [--format text|json]

Runs the whole setup of a case (mesh, partition, boundaries, numerics, initial
solution) without time stepping and without writing any file, then reports:
unknown or unused keys, boundary zones without a condition, mesh quality with
the worst cells, the stable time step and the cell that sets it, memory per
rank, and the cost: wall time, GPU- or core-hours and parallel efficiency over
rank counts, from the throughput measured on this device class for this kind of
case (or --throughput, or --steps timed here) and a step-time model of the
largest part fitted to measured runs, with its uncertainty. Each row has a
status, each error or warning a stable code (E-REGION-OUTSIDE, W-CFL-LIMIT) and
the docs that explain it. It lists every region the case uses and the mesh's own
(domain, boundary zones, cell zones) with its dimension, measure and cells, and
whether a surface or curve is exact or extracted; a region that covers no cell
is an error. Under mpirun -n N it checks the run on N ranks.

Errors in parts of the setup that do not depend on each other ([run], the mesh,
[physics], each [[boundaries]] and [[write_data]] entry) are reported together;
warnings of the setup are part of the report. With --format json every
diagnostic names its key (boundaries[1].T), line and column where known, and
whether it is a missing piece.

Without an input, checks the environment only; with one, the report ends with
the same Environment section: the build (dimension, precision, the solvers
installed), Kokkos and its execution spaces, every rank's host, device and
memory, CPUs and threads, MPI (library, ranks per host), GPU-aware MPI and NCCL
(built, and whether the run uses them), HDF5 (serial or parallel), CGNS, zlib
and KaMinPar. Each problem is a diagnostic with its fix: ranks sharing a GPU or
cores, OpenMP threads free to migrate, a GPU-aware build on an MPI that cannot
read device memory (an error), device halos staged through host memory. Run it
under the job's launcher (srun, mpirun) to check its nodes.

Options:
  -i FILE                   The input file, instead of the argument.
  --format text|json        text: a section per part of the check, each row with
                            its status (ok, WARN, ERROR) and units, then the
                            diagnostics with their codes; json: the same report
                            as one JSON object, for scripts. Default: text.
  --restart FILE|latest     Check the run as started from this restart file, or
                            as --restart latest would.
  --ranks N                 Memory and cost per rank for a run on N ranks; from
                            a serial check, memory is scaled to the largest part
                            the run's partitioner would make. Default: the ranks
                            of this check.
  --throughput CELLS_PER_S  Cost (wall time, GPU-hours and parallel efficiency
                            per unit simulated time, per flow-through and to
                            t_stop) at this many cell updates per second of one
                            rank alone: the Throughput of a single-rank run's
                            summary. Default: the throughput measured on this
                            device class for this kind of case, or fitted to
                            those measurements.
  --steps N                 Cost at the throughput measured over N steps on this
                            device, after one untimed step; the memory then
                            includes the steps' peak.
  --ranks-per-node N        Ranks on each node, for the cost's exchanges between
                            nodes. Default: as in this check under its launcher,
                            else 8 per GPU node, and every CPU rank on one node.
  --memory SIZE|GPU         Size the run for this memory per rank: a size (40GB,
                            512MiB; host memory per rank in CPU builds) or a GPU
                            (a100-40, a100-80, h100-80, h200, mi250x, mi300x):
                            the most cells per rank (within the memory and the
                            entries a multi-dimensional View addresses), the
                            fewest ranks the mesh fits on and up to how many the
                            halo stays below 10%. Default: the GPU's memory in
                            GPU builds, else none.
  --mesh-fields PREFIX      Write the mesh and stencil fields of every cell to
                            PREFIX_000000.vtkhdf (PREFIX_000000.vtu in builds
                            without HDF5), the default snapshot format: the mesh
                            quality (NON_ORTHOGONALITY, SKEWNESS, ASPECT_RATIO,
                            VOLUME_RATIO), the stencils as built for the run
                            (STENCIL_SIZE, STENCIL_SECTORS, STENCIL_DEGREE,
                            STENCIL_CONDITION, STENCIL_WALL, STENCIL_SEAM,
                            STENCIL_PARTITION), the structured fast path
                            (STRUCTURED_BLOCK, BLOCK_PATH, TENO_TABLE_GROUP) and
                            the resolution estimates (Y_PLUS, DELTA_OVER_ETA,
                            CELLS_PER_DELTA_L). Default: none.
  --stencils all            With --mesh-fields: also write every cell's
                            stencils, member by member with their roles, to
                            PREFIX_stencils.h5 (HDF5 builds); about 0.6 KB per
                            cell in 3D with TENO order 5. Default: none.
  --cells IDS               With --mesh-fields: write the stencils of these
                            cells (global ids, comma separated) to
                            PREFIX_stencils.h5, and each as a field STENCIL_<id>
                            (1 central, 2 sector, 3 both, 4 the cell itself).
                            Default: none.
  --region NAME|{TABLE}     With --mesh-fields: as --cells, for the cells of a
                            region: a name of [regions] or of the mesh, or an
                            inline table ({type = "rectangle", center = [0, 0],
                            size = [0.1, 0.1]}); STENCIL_<id> fields for the
                            first 64 cells. Default: none.
  --weights                 With --stencils, --cells or --region: add each
                            member's weights to PREFIX_stencils.h5: TENO's
                            pseudo-inverse rows, MUSCL's gradient weights.
                            Default: none.
  --quality PREFIX          Deprecated: --mesh-fields PREFIX.
  --catalog KEYS.json       Write every key the setup looked up, with its type,
                            unit, default and accepted values, as JSON. Default:
                            none.
  --initial PREFIX          Write the initial state, as the run would start from
                            it (initialize, its regions and data, or a restart),
                            to PREFIX_000000.vtkhdf (PREFIX_000000.vtu in builds
                            without HDF5), the default snapshot format: RHO, U,
                            P, T and, for mixtures, Y_*. Default: none.
  --partial                 The input is still being written: exit with 0 when
                            the only errors are missing pieces (a required key
                            or table, or a mesh file, not there yet), which the
                            JSON marks "missing": true. Default: every error
                            fails.
  --view DIR                Write the case view, without running the case:
                            DIR/case.vtkhdf for ParaView (builds without HDF5:
                            DIR/case.vtm), one block each for the mesh, every
                            boundary zone (walls with their first cells' y+ as
                            the field y_plus once it is estimated), region the
                            case uses (filled regions as their cells with their
                            fractions, surfaces and curves with their normals or
                            tangents and measures), probe and periodic pair (a
                            setup that stops draws the mesh alone); and
                            DIR/case-light.svg and DIR/case-dark.svg, the
                            annotated image (3D: an isometric view over three
                            orthographic ones) with every boundary labeled by
                            its name and condition and every region and probe by
                            its name, a legend, axes, a scale bar and the
                            domain's extent in its units. Every block carries
                            its metadata (kind, key, element, element_index,
                            zone) as field data. With --format json, the
                            report's view lists the files, every block with its
                            metadata and condition, and the frame of each
                            boundary's local coordinates: where u starts, which
                            way it grows, the inward normal and the length.
                            Default: none.
  --boundary-values DIR     Write each [[boundaries]] entry's values at its
                            faces, as the boundary evaluates them at the initial
                            time: DIR/boundaries_<index>_<zone>.csv with each
                            face's center, inward normal, the local coordinates
                            its expressions read, every key it prescribes (u, p,
                            T, p0, T0, mass_flux, q) and the velocity it
                            prescribes; for inlet_stagnation and
                            inlet_mass_flow, the density, velocity, speed, mass
                            flux into the domain (rho_u_n) and pressure it
                            settles at against the initial pressure inside,
                            estimated (the first steps' transient differs). With
                            --format json, the report's boundary_values gives
                            each file and each column's min, area mean and max.
                            Default: none.
  --geometry-only           Set up and check only what the case view draws: the
                            mesh, its zones, the boundaries' conditions, the
                            regions, probes, snapshot regions and periodic
                            pairs, without the numerics (stencils), the initial
                            state and the checks of the run (time step,
                            resolution, mesh quality, memory, cost); walls'
                            y_plus and regions defined by the solution, which
                            need the initial state, are left out, and keys are
                            not checked for use. For previews that follow each
                            edit of a large case. Default: the whole check.
  --kokkos-*                Kokkos options, e.g. --kokkos-num-threads=8 (threads
                            per rank) or --kokkos-device-id=1 (the GPU; by
                            default each rank gets its own).
  -h, --help                Show this page.

Examples:
  $ mallard check input.toml
  $ srun -N 2 --ntasks-per-node 4 mallard check   # the environment of a job
  $ mallard check input.toml --ranks 64 --memory a100-80   # cost on 64 A100s
  $ mpirun -n 4 mallard check input.toml --mesh-fields mesh
  $ mallard check input.toml --mesh-fields mesh --cells 120,4031   # their stencils
  $ mallard check input.toml --view view   # view/case-light.svg; view/case.vtkhdf in ParaView
  $ mallard check input.toml --view view --geometry-only   # the same view, set up in a fraction of the time

Exit status:
  0  no errors (there may be warnings); with --partial, none but missing pieces
  1  errors: in the input, the mesh, the setup or the environment
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-check
```

### mallard info

```text
Usage: mallard info FILE [--format text|json] [--input] [--mesh-fields PREFIX] [--view DIR]
       mallard info RUN_DIR [--format text|json] [--input] [--verify] [--html]

Reports what a file Mallard writes or reads holds, without an input file: its
kind, format and format version; the mesh (cells, points, cell types, bounds,
boundary and cell zones); its times and steps; its fields with their units,
descriptions, ranges (of the last snapshot) and stored precision; the species;
its run block, the same for every file of the run (Mallard version and commit,
build, run id and the run it restarted from, when, where and on how many ranks
it ran, the input file and mesh with their SHA-256); and the last snapshot's
block (step, time, reason, when and by which run it was written). Step, time and
run come from what the file records, never from its name. Files without a run
block (before Mallard 0.9), without snapshot blocks (before 0.10) or from a
newer Mallard are reported with a note that says what is read instead.

FILE is a snapshot (.vtkhdf, .vtu, .pvtu, .h5), a series file (.vtkhdf) or index
(.vtkhdf.series, .pvd, .xmf), a restart file (compressed too), a probe file
(.csv, .h5, .vtkhdf, .vtp, .pvd), a CSV file of forces or integrals, or a mesh
file (Gmsh or Fluent .msh, .cas, .cgns, an OpenFOAM case, a Mallard HDF5 mesh).
Output files are read by any build, of any dimension and precision; a mesh file
by the solver of its dimension, which also reports its quality as mallard check
does. For a restart file it says whether this build continues from it, and if
not why (a newer format version, precision, dimension, flow variables,
compression without zlib): continuable and incompatibilities in --format json
(mallard-file-info).

RUN_DIR is a directory a run wrote to: its start from mallard.jsonl and, from
the same records as its report.html, its outcome, health (lowest values,
repairs, conservation), cost and warnings, each with a status; then every output
file in it and one level down, one table row each (the snapshots of a series as
their index). Each file the run log records as written is checked against its
record: missing, or a size (with --verify, a SHA-256) other than the one
recorded, is reported. A file still named NAME.partial is one whose write did
not finish. With --html, writes the run report instead: a page of the run's
outcome, identity, configuration, health, monitors, cost and output, built from
mallard.jsonl alone.

Options:
  --format text|json    text: sections and tables, with the units of every
                        quantity; json: the same as one JSON object, for
                        scripts. Default: text.
  --input               Print the input file that produced the file, from its
                        run block: the resolved input (every key the run read,
                        defaults filled in) for files of Mallard 0.10 and later,
                        the input as written for 0.9. For a run directory, its
                        run's.
  --mesh-fields PREFIX  Mesh files: write the mesh-quality fields to
                        PREFIX_000000.vtkhdf (PREFIX_000000.vtu in builds
                        without HDF5), as mallard check --mesh-fields does; the
                        stencil fields need the case, from mallard check.
                        Default: none.
  --view DIR            Mesh files: write the case view of the mesh alone (its
                        cells, boundary and cell zones and periodic pairs) to
                        DIR, as mallard check --view does: DIR/case.vtkhdf
                        (DIR/case.vtm without HDF5), DIR/case-light.svg and
                        DIR/case-dark.svg. Default: none.
  --quality PREFIX      Deprecated: --mesh-fields PREFIX.
  --verify              Run directories: also check each file's contents against
                        the SHA-256 its output record holds, not only its size;
                        reads every file once. Default: sizes only.
  --html                Run directories: write RUN_DIR/report.html, the run
                        report, from RUN_DIR/mallard.jsonl, the page the run
                        writes itself: for a run still going, killed, or of a
                        Mallard before 0.10; with --format json, prints its path
                        as {"directory", "report"}. Default: off.
  --kokkos-*            Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                        rank) or --kokkos-device-id=1 (the GPU; by default each
                        rank gets its own).
  -h, --help            Show this page.

Examples:
  $ mallard info solut/flow.vtkhdf
  $ mallard info solut/restart_001000.restart --format json
  $ mallard info solut/restart_001000.restart --input > input.toml   # rerun it
  $ mallard info wing.msh --mesh-fields wing
  $ mallard info wing.msh --view view   # view/case-light.svg: the zones, labeled
  $ mallard info runs/cylinder
  $ mallard info runs/cylinder --html            # rebuild runs/cylinder/report.html

Exit status:
  0  the file was read
  1  a file cannot be read (missing, not Mallard's, newer but for a restart file, its write unfinished), a run directory's file differs from its output record, --input finds no run block, or --html no mallard.jsonl
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-info
```

### mallard list

```text
Usage: mallard list <command> [options]

Catalogs: the fields, species, input keys, units, expression functions and case
templates there are.

Commands:
  mallard list fields             The output fields there are, or exactly those
                                  of one case
  mallard list species            The species of a case
  mallard list keys               The input keys there are, or exactly those of
                                  one case: type, units, default, values
  mallard list units              The units quantities in input files take, with
                                  their dimensions and exact SI values
  mallard list models             The gas models a case chooses between, and the
                                  keys that select each
  mallard list expressions        The functions and constants of expressions,
                                  with their arguments
  mallard list templates          The case templates of mallard new

mallard list <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list
```

### mallard list fields

```text
Usage: mallard list fields [INPUT] [--format text|json]

Without an input file, lists every field the [[write_data]], [[probes]] and
[statistics] fields take, by group, with its units, its description and what a
case needs to have it, and the patterns (Y_<s>, MEAN_<A>, COV_<A>_<B>, ...). Its
"available in" column says where each one can be had: written by [[write_data]],
sampled by [[probes]], averaged by [statistics], or derived after the run by
mallard post derive.

With an input file, reads it and its mechanism (not its mesh, which need not
exist yet) and lists exactly the fields [[write_data]] fields accept for it: its
species, its physics, chemistry, LES and statistics, and its dimension (mallard
--dim 3 list fields for a 3D case whose mesh file does not exist yet), with
where each one can be had; then the common fields it does not have, with what
they need.

Options:
  --format text|json  text: one table per group (of fields) or table (of keys),
                      with units; json: the same as one JSON object, for
                      scripts. Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard list fields
  $ mallard list fields input.toml
  $ mallard list fields input.toml --format json

Exit status:
  0  listed
  1  the input or its mechanism cannot be read (the errors are printed)
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list-fields
```

### mallard list species

```text
Usage: mallard list species INPUT [--format text|json]

Reads the input and its mechanism (not its mesh, which need not exist yet) and
lists its species, one table row each, in the order of the mechanism: the <s> of
its Y_<s>, X_<s> and RHOY_<s> fields. A single gas has none.

Options:
  --format text|json  text: one table per group (of fields) or table (of keys),
                      with units; json: the same as one JSON object, for
                      scripts. Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard list species flame.toml
  $ mallard list species flame.toml --format json

Exit status:
  0  listed
  1  the input or its mechanism cannot be read (the errors are printed)
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list-species
```

### mallard list keys

```text
Usage: mallard list keys [SECTION] [INPUT] [--format text|json]

Without an input file, lists the key catalog docs/input-keys/: every key the
examples and tutorials read, by table, with its type, units (of a number with a
physical dimension), default (or required, or for a key with no default what
leaving it out means: unset: no wall-clock limit) and accepted values, each with
its cost (cheap, moderate or expensive) where setup rates it; (2D) or (3D) marks
a key only that dimension reads. --format json also gives what each described
value does and why it costs what it does (value_notes).

With an input file, runs the setup's input phase, which reads every key without
the mesh (as mallard input resolve does), and lists the keys it reads, the same
columns and whether the input sets each: what mallard check --catalog writes, as
tables. An input still being written (a required key or table not there yet)
lists the keys of the reads that completed, the required ones not set and the
errors; --format json adds complete, missing and diagnostics.

SECTION keeps the keys of one table (numerics, [numerics], write_data) or of one
key path (numerics.face_reconstruction). An argument that ends in .toml or names
a file is the input.

Options:
  --format text|json  text: one table per group (of fields) or table (of keys),
                      with units; json: the same as one JSON object, for
                      scripts. Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard list keys
  $ mallard list keys numerics
  $ mallard list keys write_data input.toml
  $ mallard list keys input.toml --format json

Exit status:
  0  listed, also of an input whose only errors are missing pieces
  1  the case cannot be set up (the errors are printed), or the catalog is not found
  2  usage error, or a section with no key

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list-keys
```

### mallard files

```text
Usage: mallard files INPUT [--sha256] [--format text|json]
       mallard files RUN_DIR [--format text|json|jsonl] [--pieces] [--summary] [--steps FIRST:LAST] [--times T0:T1] [--kinds K,...] [--writers W,...] [--roles R,...] [--types T,...]
       mallard files --hash FILE[:OFFSET:LENGTH]... [--chunk-bytes N] [--format text|json|jsonl]

INPUT: sets the case up as mallard check does (writing nothing) and lists the
input and every file its setup read: the mesh, mechanisms, tables and profiles,
probe points, surfaces, the restart or remap source it starts from. Each with
its role, its path as written and resolved, whether it exists and its size;
--sha256 adds its SHA-256. The list comes from what the setup read, so a file
named by a new key is never missed. An input still being written lists the files
the setup read before it stopped.

RUN_DIR: the manifest of a run directory, from its run log (mallard.jsonl) and
what the directory holds besides, for planning, resuming and verifying a copy of
it. Each entry has a type. An object is written once and identified by its hash,
as its record gives it (sha256, or sha256_tree of chunk_bytes chunks): every
output record (a snapshot with its per-rank pieces is one object, --pieces lists
them), every file the runs read (input, mesh, mechanisms, tables, restart), and
a file the run log does not name, which is hashed here. A stream only grows
while a run continues (the run log, CSV files of probes, forces and integrals):
its bytes and prefix_sha256, the SHA-256 of those bytes, which a shorter copy of
LENGTH bytes matches when its SHA-256 is that of --hash FILE:0:LENGTH here. Live
files are changed in place (a probe's HDF5 file, a running run's
mallard.run.json): their bytes only. Derived files are series indexes and
report.html, which readers regenerate; partial ones a write that has not
finished. Each recorded object and file read is present, missing, or differs
(its size is not the one recorded). Only what the run log does not record is
read in full, so a manifest costs a pass over the log and the directory. The
selections (--steps, --times, --kinds, --writers, --roles, --types) and
--summary price a copy without listing it.

--hash: each FILE as its output record gives it (sha256 for a file of one chunk,
else sha256_tree with chunk_bytes and its chunks), or the SHA-256 of LENGTH
bytes from OFFSET; a range from a chunk boundary also lists the SHA-256 of each
chunk it covers, the chunk tree's own, so a copy is verified chunk by chunk, and
resumed after the last chunk that matches.

Options:
  --sha256                  INPUT: also each file's SHA-256 (reads every file).
  --format text|json|jsonl  text: a table; json: one JSON object
                            (mallard-case-files for INPUT, else
                            mallard-run-files), for scripts; jsonl (RUN_DIR,
                            --hash): a header line, then one JSON object per
                            entry or hash, for manifests of millions of files.
                            Default: text.
  --pieces                  RUN_DIR: also every file of each object (a .pvtu's
                            per-rank pieces), with its hash and, for a
                            chunk-tree hash, its chunks.
  --summary                 RUN_DIR: counts and bytes only, in all and by type,
                            of the entries selected.
  --steps FIRST:LAST        RUN_DIR: only outputs of these steps (STEP, FIRST:,
                            :LAST too).
  --times T0:T1             RUN_DIR: only outputs of these times in seconds (T,
                            T0:, :T1 too).
  --kinds K,...             RUN_DIR: only entries of these kinds (vtu, vtkhdf,
                            restart, csv, run_log, input, mesh, mechanism, ...).
  --writers W,...           RUN_DIR: only outputs of these writers (a
                            [[write_data]] prefix, a probe).
  --roles R,...             RUN_DIR: only entries of these roles (output,
                            run_log, input, mesh, read, unrecorded).
  --types T,...             RUN_DIR: only entries of these types (object,
                            stream, live, derived, partial).
  --hash                    Hashes FILE[:OFFSET:LENGTH]... instead: a file as
                            its output record gives it, or a byte range (OFFSET
                            0: a prefix).
  --chunk-bytes N           --hash: the chunk size of chunk-tree hashes and of a
                            range's chunks, as the record's chunk_bytes.
                            Default: 67108864 (64 MiB).
  --kokkos-*                Kokkos options, e.g. --kokkos-num-threads=8 (threads
                            per rank) or --kokkos-device-id=1 (the GPU; by
                            default each rank gets its own).
  -h, --help                Show this page.

Examples:
  $ mallard files input.toml
  $ mallard files input.toml --sha256 --format json
  $ mallard files runs/cylinder
  $ mallard files runs/cylinder --format jsonl --pieces           # every file, one per line
  $ mallard files runs/cylinder --summary --steps 1000: --kinds vtu # what copying them costs
  $ mallard files --hash solut/restart_002000.restart mallard.jsonl:0:65536

Exit status:
  0  listed, also of an input whose only errors are missing pieces; every file hashed
  1  the case cannot be set up (the errors are printed); a run directory with no run log, or a recorded output missing or of another size; a file or range that cannot be read
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-files
```

### mallard list units

```text
Usage: mallard list units [--format text|json]

Lists every unit a quantity such as "1 atm" or "5 mm" may carry: its dimension,
as the key catalog's units name it, its SI value as defined (a decimal, or an
exact quotient such as 101325/760 or pi/180), the offset of an absolute
temperature, and whether it takes an SI prefix; then the prefixes. --format json
adds the exponents of each dimension and its double value, and the named
dimensions with example units.

Options:
  --format text|json  text: one table per group (of fields) or table (of keys),
                      with units; json: the same as one JSON object, for
                      scripts. Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard list units
  $ mallard list units --format json

Exit status:
  0  listed
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list-units
```

### mallard list models

```text
Usage: mallard list models [INPUT] [--format text|json]

Lists the gas models: perfect gas, frozen mixture, finite-rate chemistry,
flamelet table (FPV or FPI) and frozen flamelet table, each with the keys it
sets (and their values), the keys it requires and the keys and tables it does
not read, which switching a case to it removes before setting its keys. With an
input file, reads its keys (not its mesh or mechanism) and marks the model it
chooses. --format json gives the same as one object (schema mallard-gas-models,
version 1), for front ends that offer the choice.

Options:
  --format text|json  text: one table per group (of fields) or table (of keys),
                      with units; json: the same as one JSON object, for
                      scripts. Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard list models
  $ mallard list models flame.toml --format json

Exit status:
  0  listed
  1  the input cannot be read (the error is printed)
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list-models
```

### mallard list expressions

```text
Usage: mallard list expressions [--format text|json]

Lists every function expressions may call, with how many arguments it takes and
what it computes, and every named constant with its value, from the parser's own
tables. Operators, conditionals, local variables and loops are in
docs/guide/expressions.md; mallard list keys --format json marks the keys that
take expressions with their variables.

Options:
  --format text|json  text: a table of the functions and one of the constants;
                      json: the same as one JSON object, for scripts. Default:
                      text.
  -h, --help          Show this page.

Examples:
  $ mallard list expressions
  $ mallard list expressions --format json

Exit status:
  0  listed
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list-expressions
```

### mallard list templates

```text
Usage: mallard list templates [--format text|json]

Lists the templates mallard new creates cases from, with what each shows and
what it costs. --format json gives them as one object (schema mallard-templates,
version 1): the groups, and each template's name, group, summary, dimension,
whether that dimension's solver is installed, threads, cost, source directory,
files, results and Python packages, for front ends that create cases.

Options:
  --format text|json  text: the templates by group; json: the same as one JSON
                      object, for scripts. Default: text.
  -h, --help          Show this page.

Examples:
  $ mallard list templates
  $ mallard list templates --format json
  $ mallard new cylinder

Exit status:
  0  listed
  1  the templates cannot be found (the error is printed)
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-list-templates
```

### mallard session

```text
Usage: mallard session [INPUT] [Kokkos options]

Loads a case once and stays resident, answering JSON-RPC 2.0 requests, one JSON
object per line, on standard input; responses and notifications go to standard
output, one per line, and nothing else does (the setup's text goes to standard
error). Requests: initialize, case.open, case.update, case.close, case.check,
case.keys, keys.catalog, run.launch, run.control and shutdown; $/cancel stops a
request at its next setup phase. Each request that has a one-shot command runs
the same code: case.check is mallard check INPUT --format json, case.keys and
keys.catalog are mallard list keys --format json, run.launch is mallard -i INPUT
--detach, run.control is mallard ctl RUN ... --format json.

The session keeps what its setups built: a check after an edit (case.update with
the whole text, which the session never writes back) sets up again only the
stages whose reads changed. An edit that only [run]'s own settings read (cfl,
t_stop, ...) is checked on the setup already there; other edits outside [mesh]
set the case up again on the mesh already built; a mesh file is read again only
if it changed. It listens on no network port: run it on another machine through
ssh or kubectl exec -i. It ends at shutdown or when standard input closes.

Options:
  --kokkos-*  Kokkos options, e.g. --kokkos-num-threads=8 (threads per rank) or
              --kokkos-device-id=1 (the GPU; by default each rank gets its own).
  -h, --help  Show this page.

Examples:
  $ mallard session input.toml
  $ ssh hpc mallard session cases/cylinder/input.toml
  $ echo '{"jsonrpc": "2.0", "id": 1, "method": "initialize"}' | mallard session

Exit status:
  0  shutdown, or standard input closed
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-session
```

### mallard expression

```text
Usage: mallard expression <command> [options]

Commands on expressions: evaluate one as the solver does.

Commands:
  mallard expression eval         Evaluate an expression for a key on a grid of
                                  its variables, as the solver does

mallard expression <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-expression
```

### mallard expression eval

```text
Usage: mallard expression eval --expr TEXT --key KEY [--grid NAME=START:STOP:N...] [--format text|json]
       mallard expression eval --expr TEXT --variables LIST [--grid NAME=START:STOP:N...] [options]

Compiles the expression as setup compiles the key's (the same parser, variables
and errors) and evaluates it on the grid by the solver's own evaluator, on its
device: the values are the bits a run gets at those points. The key's variables
are those mallard list keys --format json gives it under expression; --variables
gives others.

Each --grid sets a variable's values; the expression is evaluated on every
combination of them, the first --grid varying slowest, with the variables no
--grid names at 0. Values are in the solver's units (SI, or the case's
nondimensional units). With --format json the result holds the variables, the
grid, its shape and the values in that order (null where a value is not finite),
or the parser's error instead of the values. For previews of expressions as they
are typed.

Options:
  --expr TEXT               The expression. Required.
  --key KEY                 The input key it is for (initialize.rho,
                            boundaries.u): the key catalog gives its variables,
                            and errors name it.
  --variables LIST          The variables, separated by commas (x,y,t), instead
                            of the key catalog's: for a key whose variables a
                            case adds (species, data columns).
  --grid NAME=START:STOP:N  N evenly spaced values of a variable from START to
                            STOP, both included, or NAME=VALUE for one; repeat
                            it for each variable. The values are on every
                            combination, the first --grid varying slowest;
                            variables without one are 0. Default: none, one
                            point.
  --format text|json        text: a table of the grid's points and the values;
                            json: one JSON object with the values or the error,
                            for scripts. Default: text.
  --kokkos-*                Kokkos options, e.g. --kokkos-num-threads=8 (threads
                            per rank) or --kokkos-device-id=1 (the GPU; by
                            default each rank gets its own).
  -h, --help                Show this page.

Examples:
  $ mallard expression eval --key initialize.rho --expr "1 + 0.1*x" --grid x=0:1:101
  $ mallard expression eval --key initialize.p --expr "1 + 0.1*sin(2*pi*x)*exp(-y)" --grid x=0:1:5 --grid y=0:1:3 --format json
  $ mallard expression eval --variables t --expr "t < 1 ? t : 1" --grid t=0:2:5

Exit status:
  0  evaluated
  1  the expression does not compile or its loops do not end, or the key takes no expression
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-expression-eval
```

### mallard diff

```text
Usage: mallard diff FILE_A FILE_B [--fields LIST] [--tol TOL] [--step N|--time T] [--format text|json]
       mallard diff FILE_A FILE_B --remap [--mesh-a FILE] [--mesh-b FILE] [options]

Compares two snapshot, restart, probe or CSV files of the same case, of any
format each (a restart file against a VTKHDF snapshot, say): for every field
both hold, how many values differ bit for bit, the L1, L2 and Linf norms of B -
A (mean, root mean square and max over the cells, in the field's units) and the
same relative to A's norms, and where the largest difference is (the cell, its
coordinates and both values there). Restart files are also compared bit for bit
in the rest of their state: step, time, scalar attributes, named arrays and the
face records of characteristic boundaries; the run and snapshot blocks, which
record when and where each ran, are not compared.

Each field passes if its max |B - A| / max |A| is at most --tol (0 by default),
and so does t; the result is identical (every value bitwise the same), within
tolerance or beyond it, on the first and last line and as the exit status. Cells
are matched by their global index: restart files and VTKHDF or XDMF snapshots of
the whole mesh are in the mesh's order whatever the ranks that wrote them, so a
serial run compares with an MPI run. Files on different meshes are refused,
unless --remap.

Uses: regression checks in CI, comparing two settings, checking that a restart
reproduces a run, serial against MPI, and against a finer mesh with --remap.

Options:
  --fields LIST       Compare only these fields, comma separated (RHO,P,U); each
                      file must hold them. Default: every field both files hold.
  --tol TOL           The tolerance on each field's max |B - A| / max |A|, and
                      on t relative to the larger |t|: a number for every field,
                      then FIELD=TOL for some (1e-12,P=1e-6). Restart attributes
                      and arrays take it too. Default: 0, so any difference in
                      value fails.
  --step N            Compare the snapshot of each file at this step, as the
                      files record it, for series and files of several times.
                      Default: the last snapshot.
  --time T            Compare the snapshot of each file nearest this simulated
                      time, in s; the Time table shows the times compared.
                      Default: the last snapshot.
  --snapshot N|last   Compare the snapshot of each file at this position,
                      counting from 0 (in time order); for files that record no
                      step. Default: last.
  --remap             Compare files on different meshes: B's cell values
                      remapped conservatively onto A's mesh (as [initialize]
                      type = "remap" does, degree 2, limited), then compared
                      cell by cell. Needs both meshes: as the files' run blocks
                      record them, or --mesh-a and --mesh-b.
  --mesh-a FILE       A's mesh file, where its run block does not record it or
                      the file has moved: for --remap and for the coordinates of
                      the largest differences. Default: from A's run block.
  --mesh-b FILE       B's mesh file, for --remap. Default: from B's run block.
  --format text|json  text: sections and tables, with the units of every
                      quantity; json: the same as one JSON object, for scripts.
                      Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard diff run1/solut/restart_001000.restart run2/solut/restart_001000.restart
  $ mallard diff serial/flow.vtkhdf mpi/flow.vtkhdf --tol 1e-12
  $ mallard diff a/flow.vtkhdf b/flow.vtkhdf --step 300 --fields RHO,P
  $ mallard diff fine/restart_000500.restart coarse/restart_000500.restart --remap --tol 1e-2
  $ mallard diff a.restart b.restart --format json | jq '.fields[] | {name, status}'

Exit status:
  0  identical, or every difference within tolerance
  1  a difference beyond tolerance
  2  usage error
  3  a file cannot be read, or the files cannot be compared (no field in common, different meshes without --remap)

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-diff
```

### mallard table

```text
Usage: mallard table <command> [options]

Commands on tables of tabulated chemistry (flamelet tables).

Commands:
  mallard table check             Check a flamelet table as a run reads it, and
                                  summarize it

mallard table <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-table
```

### mallard table check

```text
Usage: mallard table check FILE [--format text|json]

Reads a table of tabulated chemistry (gas = "flamelet") with the reader a run
uses, and so refuses it for the reasons a run would, with the same message: the
format (docs/design/table_format.md, version 1), and the contract of its model
and thermodynamics tags (the axes, fields, units and value ranges they need). A
table it accepts, a run reads. Without a case, it cannot check what depends on
one: the run's pressure against the table's (W-TABLE-PRESSURE).

Then it summarizes what it read: the model, thermodynamics and transport tags,
the pressure, the precision (float64, float32, or mixed when the fields differ),
the species block, the provenance (generator, creation time, mechanism and its
SHA-256, dependencies), each axis with its nodes and transform, and each field
Mallard reads with its units, axes and precision. A table whose flamelets are
not of unity Lewis number gets the warning a run gives (W-TABLE-TRANSPORT). With
--format json the report is one JSON object, also for a refused table (valid
false and the reason as error), so that a table generator can test its writer
against this Mallard. Needs a build with HDF5.

Options:
  --format text|json  text: the verdict, then the table's tags, provenance, axes
                      and fields; json: the same as one JSON object (schema
                      mallard-table-check), for scripts and table generators'
                      conformance tests. Default: text.
  -h, --help          Show this page.

Examples:
  $ mallard table check h2_fpv.h5
  $ mallard table check h2_fpv.h5 --format json | jq .valid

Exit status:
  0  a run reads the table
  1  the table is refused, cannot be read, or the build has no HDF5
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-table-check
```

### mallard mesh

```text
Usage: mallard mesh <command> [options]

Commands on meshes.

Commands:
  mallard mesh convert            Write a mesh file, or the mesh of an input
                                  file, as a Mallard HDF5 mesh

mallard mesh <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-mesh
```

### mallard mesh convert

```text
Usage: mallard mesh convert INPUT OUTPUT.h5

Writes a mesh as a Mallard HDF5 mesh file, which large runs read in parallel.
INPUT is a mesh file (Gmsh or Fluent .msh, Fluent .cas, CGNS .cgns, OpenFOAM
polyMesh directory), or an input file (.toml) whose [mesh] table describes the
mesh (with its [mesh.transform]). Under MPI, the ranks write in parallel (needs
parallel HDF5), and read a mesh file together or generate the input's mesh, each
only its block. Needs a build with HDF5.

Options:
  -h, --help  Show this page.

Examples:
  $ mallard mesh convert wing.msh wing.h5
  $ mpirun -n 8 mallard mesh convert input.toml mesh.h5

Exit status:
  0  written
  1  an error reading or writing, or a build without HDF5
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-mesh-convert
```

### mallard post

```text
Usage: mallard post <command> [options]

Commands on a run's output: probes, integrals, snapshots, derived fields and
averages of it, the speeds of a premixed flame in it, and the grid convergence
of several runs.

Commands:
  mallard post extract            Probes, region integrals and snapshots of
                                  existing output, as the run would have written
                                  them
  mallard post derive             Derived fields of existing output (MACH, P0,
                                  Q_CRITERION, ...), as the run would have
                                  written them
  mallard post average            Means, RMS, covariances, PDFs and conditional
                                  statistics over saved snapshots, as
                                  [statistics] keeps them
  mallard post flame              Position, thermal thickness, consumption and
                                  displacement speed of a premixed flame in
                                  saved snapshots
  mallard post signal             Spectrum, autocorrelation and window
                                  statistics of a column of a probe, force or
                                  integral file
  mallard post convergence        Order of accuracy, extrapolated value and grid
                                  convergence index (GCI) of runs at several
                                  resolutions

mallard post <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-post
```

### mallard post extract

```text
Usage: mallard post extract FILE... [-i input.toml] [--probe NAMES] [-o DIR]
       mallard post extract FILE... --region REGION [--fields LIST] [--reductions LIST]
       mallard post extract FILE... --snapshot vtkhdf|vtu [--fields LIST] [--region REGION]
       mallard post extract FILE... --snapshot vtu --region SURFACE [--triangles N] [-o DIR|-]

Sets up the case of a restart file, snapshot or series and writes probes of its
stored state, without rerunning: the input's [[probes]] (points, curves, cut
planes, surfaces with their fluxes, region integrals, means and extremes), a
region given with --region, or snapshots of chosen fields and regions. It runs
the run's own code, so a probe gives at each step what the run's probe gave
there: the same values for restart files and for snapshots of the conservative
variables, the same to rounding for snapshots of RHO, U and P.

FILE is a restart file, a snapshot of the whole mesh (.vtkhdf, the .h5 of XDMF
output) or a series of them (a series file .vtkhdf, .vtkhdf.series, .xmf);
several files, or a glob, extract in the order given. The case comes from -i,
else from FILE's run block, and its mesh must be the file's: run it where the
run ran, so that relative paths (the mesh file) resolve. --steps, --times,
--every and --latest choose the snapshots, by the steps and times the files
record (files written before 0.10 that record no step: by their position in
FILE).

Files go to the output directory under the names the input gives them, so a
run's files are never overwritten. The report lists each file with its times and
fields, and every reduction of the last snapshot with its units. Under mpirun -n
N the probes are evaluated on N ranks.

For viewing far from the data, --triangles decimates a surface or slice to a
triangle budget, and -o - writes it to standard output instead of a file, to
stream over ssh.

Options:
  -i FILE                   The input file of the case: its mesh, physics,
                            numerics, [regions] and [[probes]]. Default: the
                            input in the run block of FILE (Mallard 0.10 and
                            later record it resolved), whose mesh file,
                            mechanism and TENO cache_file resolve from the run's
                            directory.
  --probe NAMES             The [[probes]] of the input to extract, by name,
                            separated by commas (--probe wake,box). Default:
                            every one, unless --region or --snapshot is given.
  --region REGION           Extract a region as a [[probes]] entry of --fields
                            with this region: the name of a region of the
                            input's [regions] or of the mesh (domain, a boundary
                            or cell zone), or an inline TOML table, a region
                            ('{type = "rectangle", center = [0.5, 0.5], size =
                            [0.4, 0.2]}') or a probe type ('{type = "line",
                            start = [0, 0], end = [1, 0], n_points = 50}'). A
                            boundary zone of the input's [[boundaries]] is a
                            boundary probe (boundary = ZONE): one sample per
                            face, its face values as the run's boundary probes
                            write them, with x, y(, z), s (2D), the normal and
                            AREA, and the face quantities (CP, CF, Y_PLUS,
                            TAU_W, Q_W, ...). Default: none.
  --name NAME               The name of the --region probe and of --snapshot:
                            probe_NAME.csv, probe_NAME_reductions.csv,
                            NAME.vtkhdf. Default: extract.
  --fields LIST             The fields of --region and --snapshot, separated by
                            commas, as [[probes]] and [[write_data]] take them
                            (RHO,U,P,T,MASS_FLUX). Default: RHO,U,P,T.
  --reductions LIST         The reductions of --region, separated by commas:
                            integral, mean, favre, rms, min, max, and of a
                            boundary zone moment. Default: integral, mean, min
                            and max of a region; none of a probe type.
  --sampling cell|point     Whether --region samples cell averages or the
                            reconstruction's point values. Default: cell.
  --snapshot vtkhdf|vtu     Also write a snapshot of --fields (of --region, if
                            given) at each step extracted, as [[write_data]]
                            writes it: OUTPUT/NAME.vtkhdf, or .vtu files with a
                            .pvd index. Default: none.
  --triangles N             Decimate the --snapshot vtu of a surface --region to
                            at most N triangles, for viewing over slow links:
                            OUTPUT/NAME_<step>.vtp and NAME.pvd. The points kept
                            are points of the snapshot, with their exact values;
                            each triangle's cell values are the AREA-weighted
                            means of the faces it stands for, its AREA their
                            sum, so integrals over it are those of the snapshot
                            (docs/guide/output.md#decimated-surfaces). Default:
                            none, every face.
  --high-order on|off       With a TENO input, also write NAME_high_order: the
                            reconstruction's polynomials at the nodes of VTK
                            Lagrange cells, as [[write_data]] high_order does
                            (docs/guide/output.md#high-order-view); the whole
                            mesh only. Default: off.
  --continuity discontinuous|C0
                            Of a --snapshot of an isosurface, cut plane or
                            shape's surface --region: C0 cuts it from the
                            reconstruction averaged at the mesh nodes,
                            watertight with point data at shared vertices, as
                            [[write_data]] continuity does
                            (docs/guide/output.md#continuous-surfaces). Default:
                            discontinuous.
  --steps LIST              Extract the snapshots of these steps, separated by
                            commas (--steps 100,200). Default: every snapshot.
  --times T|T1:T2           Extract the snapshot nearest to simulated time T, or
                            every one with T1 <= t <= T2, in seconds. Default:
                            every snapshot.
  --every N                 Extract every Nth of the snapshots selected,
                            starting with the first. Default: 1.
  --latest                  Extract only the last snapshot selected.
  -o, --output DIR          The directory the files go to, under the names the
                            input gives them (a probe's file and
                            reductions_file); -: the one snapshot of a surface
                            --snapshot vtu --region, as VTP, to standard output
                            and no file (ssh host mallard post extract ... -o -
                            > wall.vtp). Default: extract.
  --format text|json        text: sections and tables, with the units of every
                            quantity; json: the same as one JSON object, for
                            scripts. Default: text.
  --kokkos-*                Kokkos options, e.g. --kokkos-num-threads=8 (threads
                            per rank) or --kokkos-device-id=1 (the GPU; by
                            default each rank gets its own).
  -h, --help                Show this page.

Examples:
  $ mallard post extract solut/flow.vtkhdf      # every [[probes]] of the run
  $ mallard post extract solut/restart_*.restart --probe wake -o wake
  $ mallard post extract solut/flow.vtkhdf --latest --region domain --fields RHO,RHOE
  $ mallard post extract solut/flow.xmf --times 0.1:0.5 --fields MASS_FLUX --reductions integral \
        --region '{type = "cut_plane", point = [0.5, 0, 0], normal = [1, 0, 0]}'
  $ mallard post extract solut/flow.vtkhdf --latest --snapshot vtkhdf --fields P,T
  $ ssh hpc mallard post extract run/solut/flow.vtkhdf --latest --snapshot vtu --region wall \
        --fields P,T --triangles 200000 -o - > wall.vtp

Exit status:
  0  every snapshot was extracted
  1  a file cannot be read, the case cannot be set up, or the file is not of its mesh
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-post-extract
```

### mallard post derive

```text
Usage: mallard post derive FILE... --fields LIST [-i input.toml] [--with-state] [-o DIR]
       mallard post derive FILE... --fields CP --reference TABLE
       mallard post derive FILE... --fields MIXTURE_FRACTION --mixture TABLE

Sets up the case of a restart file, snapshot or series and writes snapshots of
derived fields of its stored state, without rerunning, so the fields need not be
chosen before a long run. It runs the run's own code, with its reconstruction
and gradients: a field is what [[write_data]] would have written at that step,
the same values for restart files and snapshots of the conservative variables,
the same to rounding for snapshots of RHO, U and P. --fields takes the fields
mallard list fields says it writes, the gradient fields VORTICITY and
Q_CRITERION among them, not what only the run itself records (CFL, P_MAX,
TENO_SIGMA); those that need input the run did not give (the reference of CP,
the streams of MIXTURE_FRACTION) take it from --reference and --mixture.

FILE, the case and the choice of snapshots are as for mallard post extract: the
case comes from -i, else from FILE's run block, and its mesh must be the file's;
--steps, --times, --every and --latest choose the snapshots by the steps and
times the files record. The snapshots go to the output directory, so a run's
files are never overwritten. Under mpirun -n N the fields are computed on N
ranks.

Options:
  --fields LIST             The fields to write, separated by commas
                            (MACH,P0,Q_CRITERION): those mallard list fields
                            says mallard post derive writes. Required.
  -i FILE                   The input file of the case: its mesh, physics,
                            numerics and [output] reference and mixture.
                            Default: the input in the run block of FILE (Mallard
                            0.10 and later record it resolved), whose mesh file,
                            mechanism and TENO cache_file resolve from the run's
                            directory.
  --reference TABLE         The [output] reference of CP, as an inline TOML
                            table ('{rho = 1.2, u = [30, 0], p = 101325}'), in
                            place of the input's. Default: the input's.
  --mixture TABLE           The [output.mixture] table of the mixture fields,
                            inline ('{fuel = "fuel_inlet", oxidizer = {X = {O2 =
                            1, N2 = 3.76}}}'), in place of the input's. Default:
                            the input's.
  --with-state              Also write RHO, U, P and T in each snapshot, so that
                            it stands alone.
  --region REGION           Write the fields on a region only: a name of the
                            input's [regions] or of the mesh, or an inline TOML
                            table, as [[write_data]] region takes it. Default:
                            the whole mesh.
  --snapshot vtkhdf|vtu     The format of the snapshots: OUTPUT/NAME.vtkhdf, the
                            series of a file per snapshot, or .vtu files with a
                            .pvd index. Default: vtkhdf, or vtu in builds
                            without HDF5.
  --name NAME               The name of the snapshots: NAME.vtkhdf. Default:
                            derived.
  --triangles N             Decimate the --snapshot vtu of a surface --region to
                            at most N triangles, for viewing over slow links:
                            OUTPUT/NAME_<step>.vtp and NAME.pvd. The points kept
                            are points of the snapshot, with their exact values;
                            each triangle's cell values are the AREA-weighted
                            means of the faces it stands for, its AREA their
                            sum, so integrals over it are those of the snapshot
                            (docs/guide/output.md#decimated-surfaces). Default:
                            none, every face.
  --high-order on|off       With a TENO input, also write NAME_high_order: the
                            reconstruction's polynomials at the nodes of VTK
                            Lagrange cells, as [[write_data]] high_order does
                            (docs/guide/output.md#high-order-view); the whole
                            mesh only. Default: off.
  --continuity discontinuous|C0
                            Of an isosurface, cut plane or shape's surface
                            --region: C0 cuts it from the reconstruction
                            averaged at the mesh nodes, watertight with point
                            data at shared vertices, as [[write_data]]
                            continuity does
                            (docs/guide/output.md#continuous-surfaces). Default:
                            discontinuous.
  --steps LIST              Derive the snapshots of these steps, separated by
                            commas (--steps 100,200). Default: every snapshot.
  --times T|T1:T2           Derive the snapshot nearest to simulated time T, or
                            every one with T1 <= t <= T2, in seconds. Default:
                            every snapshot.
  --every N                 Derive every Nth of the snapshots selected, starting
                            with the first. Default: 1.
  --latest                  Derive only the last snapshot selected.
  -o, --output DIR          The directory the snapshots go to. Default: derived.
  --format text|json        text: sections and tables; json: the same as one
                            JSON object, for scripts. Default: text.
  --kokkos-*                Kokkos options, e.g. --kokkos-num-threads=8 (threads
                            per rank) or --kokkos-device-id=1 (the GPU; by
                            default each rank gets its own).
  -h, --help                Show this page.

Examples:
  $ mallard post derive solut/flow.vtkhdf --fields MACH,P0,Q_CRITERION
  $ mallard post derive solut/restart_*.restart --latest --fields ENTROPY,DILATATION --with-state
  $ mallard post derive solut/flow.vtkhdf --fields CP \
        --reference '{rho = 1.2, u = [30, 0], p = 101325}'
  $ mallard post derive solut/flame.vtkhdf --fields MIXTURE_FRACTION,FLAME_INDEX \
        --mixture '{fuel = "fuel_inlet", oxidizer = "air_inlet"}'

Exit status:
  0  every snapshot was derived
  1  a file cannot be read, the case cannot be set up, a field needs input it lacks, or the file is not of its mesh
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-post-derive
```

### mallard post average

```text
Usage: mallard post average FILE... [--fields LIST] [--products LIST] [--favre] [--t-start T] [-o DIR]
       mallard post average FILE... --homogeneous DIRS [--region REGION]
       mallard post average FILE... --conditional TABLE
       mallard post average FILE --statistics --homogeneous DIRS

Sets up the case of a series of restart files or snapshots and averages their
states in time, for runs without [statistics]: per cell, the means MEAN_<a> and
covariances COV_<a>_<b> that [statistics] keeps, by its own code, RMS_<a> (the
square root of a variance) and with --favre the Favre means and covariances.
Each snapshot weighs the time since the previous one, as a run's samples do, so
restart files at the run's sampling steps, with --t-start at its t_start, give
the run's averages bit for bit. --fields takes what [statistics] fields takes,
derived fields included (mallard list fields), and in reacting runs HRR and
OMEGA_<species>. --conditional adds the PDFs and conditional statistics of
[[statistics.conditional]], such as conditional means on the mixture fraction,
written as CSV.

The averages are a snapshot of the last step, OUTPUT/NAME.vtkhdf, as a run
writes its [statistics]. --homogeneous averages them further over directions in
which the flow is statistically uniform and writes a CSV profile (the kept
coordinates, N_CELLS, then the columns, described by a # mallard-profile comment
under the header: coordinates, units, source), which synthetic inflow profile
and [[boundaries.data]] read; --statistics does that to the [statistics] fields
one snapshot already holds. The states are read one at a time, so memory does
not grow with the number of snapshots.

FILE, the case and the choice of snapshots are as for mallard post extract: the
case comes from -i, else from FILE's run block, and its mesh must be the file's;
the snapshots' steps and times are those the files record, in increasing time.
Under mpirun -n N the cells are split over N ranks.

Options:
  --fields LIST          The variables to average, separated by commas, as
                         [statistics] fields takes them, derived fields included
                         (RHO,U_X,P,MACH). Default: RHO, U_X, U_Y, U_Z (3D), P
                         and T.
  --products LIST        The covariances to keep, as pairs A*B separated by
                         commas (U_X*U_Y,P*U_X), or none; a variable not in
                         --fields is averaged too. Default: the variance of
                         every field and the covariances of the velocity
                         components (the Reynolds stresses).
  --favre                Also Favre (density-weighted) means FAVRE_MEAN_<a> and
                         covariances FAVRE_COV_<a>_<b> of the fields and
                         products other than RHO, exactly, the triple
                         correlations included; adds RHO to the fields.
  --t-start T            Where the averaging window starts, in s: the first
                         snapshot weighs the time since then (each other, the
                         time since the previous one). The run's [statistics]
                         t_start reproduces its averages. Default: as long
                         before the first snapshot as the second is after it, so
                         that evenly spaced snapshots weigh the same.
  --homogeneous DIRS     Also average over these directions, separated by commas
                         (x,z: profiles in y of a channel), weighted by cell
                         volume, and write a CSV profile, OUTPUT/NAME.csv,
                         instead of a snapshot. Covariances include the
                         dispersive part, the spatial variation of the time
                         means. Default: none.
  --conditional TABLE    Also the PDF of one or two variables and conditional
                         means and variances of fields on them, as an inline
                         TOML table or an array of them, as
                         [[statistics.conditional]] takes them ({on =
                         "MIXTURE_FRACTION", fields = ["T", "HRR"]}), written to
                         OUTPUT/conditional_<on>.csv unless the table gives a
                         file. Without --fields and --products, only these.
                         Default: none.
  --statistics           Average over --homogeneous directions the [statistics]
                         fields (MEAN_, COV_) that one snapshot of FILE holds,
                         instead of averaging its states in time.
  --rtol R               With --homogeneous: cells share a row where their
                         centers agree to R times the mesh's extent in each kept
                         direction. Default: 1e-6.
  --region REGION        Average over a region only: a name of the input's
                         [regions] or of the mesh, or an inline TOML table, as
                         [[write_data]] region takes it; with --homogeneous, a
                         region of the mesh's dimension, its cells weighted by
                         the fraction of them in it. A region defined by the
                         solution (where, isosurface, or a boolean of them) is
                         placed on each snapshot's state, and the time averages
                         of the integrals, means, covariances and Favre averages
                         over it are written to OUTPUT/NAME_reductions.csv
                         instead of a snapshot, or with --homogeneous their
                         profile, each cell weighted by the time average of its
                         measure in it. Default: the whole mesh.
  --reference TABLE      The [output] reference of CP, as an inline TOML table,
                         in place of the input's, as for mallard post derive.
                         Default: the input's.
  --mixture TABLE        The [output.mixture] table of the mixture fields,
                         inline, in place of the input's, as for mallard post
                         derive. Default: the input's.
  -i FILE                The input file of the case: its mesh, physics and
                         numerics. Default: the input in the run block of FILE
                         (Mallard 0.10 and later record it resolved), whose mesh
                         file, mechanism and TENO cache_file resolve from the
                         run's directory.
  --snapshot vtkhdf|vtu  The format of the snapshot of the averages:
                         OUTPUT/NAME.vtkhdf, or a .vtu file with a .pvd index.
                         Default: vtkhdf, or vtu in builds without HDF5.
  --name NAME            The name of the output: NAME.vtkhdf, or NAME.csv.
                         Default: average.
  --steps LIST           Average the snapshots of these steps, separated by
                         commas (--steps 100,200). Default: every snapshot.
  --times T|T1:T2        Average the snapshot nearest to simulated time T, or
                         every one with T1 <= t <= T2, in seconds. Default:
                         every snapshot.
  --every N              Average every Nth of the snapshots selected, starting
                         with the first. Default: 1.
  --latest               Only the last snapshot selected (with --statistics).
  -o, --output DIR       The directory the output goes to. Default: average.
  --format text|json     text: sections and tables; json: the same as one JSON
                         object, for scripts. Default: text.
  --kokkos-*             Kokkos options, e.g. --kokkos-num-threads=8 (threads
                         per rank) or --kokkos-device-id=1 (the GPU; by default
                         each rank gets its own).
  -h, --help             Show this page.

Examples:
  $ mallard post average solut/restart_*.restart --t-start 40
  $ mallard post average solut/flow.vtkhdf --times 40:80 --favre
  $ mallard post average solut/flow.vtkhdf --fields U_X,U_Y,U_Z,MACH --homogeneous x,z
  $ mallard post average stats/channel.vtkhdf --latest --statistics --homogeneous x,z
  $ mallard post average solut/flame.vtkhdf --conditional \
        '{on = "MIXTURE_FRACTION", fields = ["T", "HRR"], weight = "mass"}'

Exit status:
  0  the averages were written
  1  a file cannot be read, the case cannot be set up, a field needs input it lacks, or the file is not of its mesh
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-post-average
```

### mallard post flame

```text
Usage: mallard post flame FILE... [--direction x|y|z] [--species NAME] [--burnt-temperature T] [--reference-speed S_L] [--surface] [-o DIR]

Sets up the case of a series of restart files or snapshots of a premixed flame,
planar on average, and measures the flame in each: its profile along --direction
(each row the mean over the other directions, weighted by cell volume), with the
fresh gas at its colder end and the burnt gas at the other, gives its position
X_F, where T is midway between the fresh temperature T_u and the burnt T_b (the
peak, or --burnt-temperature); its thermal thickness DELTA_T = (T_b - T_u) / max
|dT/dx|, and max |dT/dx| itself; its consumption speed S_C = -int omega_k dx /
(rho_u (Y_k,u - Y_k,b)) of the deficient reactant k, which in a steady flame is
the flame speed, in any frame; and its displacement speed S_D, the speed of X_F
relative to the fresh gas. With --surface, also the area of the flame surface,
the isotherm of X_F, and its wrinkling.

The production rates are the run's own: the OMEGA_* fields of snapshots that
hold them with T, RHO, the velocity and Y_* (read on the mesh alone), else
computed from each stored state by the case's chemistry (restart files,
snapshots of the state). The report gives the consumption speed and the
thickness averaged over the last third of the series and the displacement speed
from X_F fitted over its last half, which settle once the flame is steady,
against --reference-speed if given; OUTPUT/NAME.csv has a row per snapshot.

FILE, the case and the choice of snapshots are as for mallard post extract: the
case comes from -i, else from FILE's run block, and its mesh must be the file's;
the snapshots' steps and times are those the files record, in increasing time.
The states are read one at a time. Under mpirun -n N the cells are split over N
ranks.

Options:
  --direction x|y|z      The direction the flame propagates along: the profile
                         is along it, each row the mean over the other
                         directions, weighted by cell volume. Default: x.
  --species NAME         The species whose consumption gives the consumption
                         speed: the deficient reactant (H2 of a lean H2/air
                         flame, O2 of a rich one). Default: from the equivalence
                         ratio of the fresh gas in the first snapshot, the fuel
                         when it is at most 1.01, else the oxidizer; of several,
                         the one the flame depletes most, relative to its fresh
                         mass fraction.
  --burnt-temperature T  The burnt gas temperature T_b, in K, of x_f and
                         delta_T: e.g. the adiabatic equilibrium temperature,
                         where the burnt gas of a short domain has not reached
                         it. Default: the peak temperature of each snapshot.
  --reference-speed S_L  A laminar flame speed to compare with, in m/s
                         (Cantera's): the report gives the errors of the
                         consumption and displacement speeds. Default: none.
  --surface              Also the flame surface, the isotherm of X_F cut
                         watertight from the cells' linear temperature averaged
                         at the mesh nodes: its area A_F (2D: length;
                         axisymmetric: per radian), its projection A_P along
                         --direction, the wrinkling A_F / A_P and the
                         consumption speed per unit area S_C A_P / A_F.
  --rtol R               Cells share a row of the profile where their centers
                         agree to R times the mesh's extent along --direction.
                         Default: 1e-6.
  -i FILE                The input file of the case: its mesh, physics and
                         chemistry. Default: the input in the run block of FILE
                         (Mallard 0.10 and later record it resolved), whose mesh
                         file, mechanism and TENO cache_file resolve from the
                         run's directory.
  --name NAME            The name of the table: NAME.csv. Default: flame.
  --steps LIST           The snapshots of these steps, separated by commas
                         (--steps 100,200). Default: every snapshot.
  --times T|T1:T2        The snapshot nearest to simulated time T, or every one
                         with T1 <= t <= T2, in seconds. Default: every
                         snapshot.
  --every N              Every Nth of the snapshots selected, starting with the
                         first. Default: 1.
  --latest               Only the last snapshot selected.
  -o, --output DIR       The directory the table goes to. Default: flame.
  --format text|json     text: sections and tables, with the units of every
                         quantity; json: the same as one JSON object, for
                         scripts. Default: text.
  --kokkos-*             Kokkos options, e.g. --kokkos-num-threads=8 (threads
                         per rank) or --kokkos-device-id=1 (the GPU; by default
                         each rank gets its own).
  -h, --help             Show this page.

Examples:
  $ mallard post flame solut/flame.vtkhdf
  $ mallard post flame solut/flame.vtkhdf --reference-speed 2.33237
  $ mallard post flame solut/flame.vtkhdf --surface
  $ mallard post flame solut/restart_*.restart --species O2 --times 2e-4:6e-4
  $ mallard post flame solut/flame.vtkhdf --format json | jq .summary

Exit status:
  0  the flame was measured in every snapshot
  1  a file cannot be read, the case cannot be set up or has no chemistry, a snapshot holds no flame, or the file is not of its mesh
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-post-flame
```

### mallard post signal

```text
Usage: mallard post signal FILE --column NAME [--point K] [--times T1:T2] [--segment T] [--strouhal L,U] [-o DIR]
       mallard post signal FORCES.csv --column CD|CL --reference TABLE

Analyzes a column of a CSV file a run wrote ([[probes]], [[forces]],
[integrals], and the tables of mallard post extract) after the run, by the run's
own code, so that the run and a later analysis agree: MSER-5's end of the
initial transient, then, from it on, the mean, RMS and variance with their
batch-means confidence intervals and whether they are converged, as
[statistics.convergence] computes them; the autocorrelation and Sokal's
integrated autocorrelation time; and Welch's power spectral density, as the
probes' time spectra compute it, with its peak, refined by a parabola through
the logarithms of its largest bins, and the peak's amplitude, from the power
within 2 bins of it. Without an accepted transient (a signal still drifting),
every sample is analyzed, with a warning.

Each quantity has the units of the file's units line, composed: the variance in
the column's squared, the PSD in its squared per frequency; a nondimensional
run's units are 1. The spectrum needs samples equally spaced in time (a probe's
time_interval); other signals (forces, written every interval steps) get the
statistics and the autocorrelation alone. A probe file of several samples needs
--point; a [[forces]] file with --reference also has the coefficients CD and CL.
It reads the file where it is and runs on one rank.

Options:
  --column NAME             The column to analyze, as the file's header names it
                            (U_Y, INTEGRAL_P, F_Y_PRESSURE), or with --reference
                            the force coefficient CD or CL. Required.
  --point K                 In a probe file of several samples (one row per
                            sample at each time), the K-th row of each time,
                            from 0: the value of its point, face or cell column.
                            Default: the one row of each time.
  --times T1:T2             Only the rows with T1 <= t <= T2, in the file's time
                            units; either may be left out (T1:). Default: every
                            row. Rows a restarted run appended replace those of
                            the same and later times.
  --window hann|rectangular
                            The window of each segment of the spectrum. Default:
                            hann.
  --segment T               The length of each segment of Welch's spectrum, in
                            time units: its bin width is 1 / T. Default: the
                            whole signal, one segment.
  --overlap F               The fraction by which successive segments overlap,
                            from 0 to below 1. Default: 0.5.
  --detrend constant|linear|none
                            What each segment has removed before its window: its
                            mean, its least-squares line, or nothing. Default:
                            constant.
  --strouhal L,U            Add Strouhal numbers St = f L / U to the spectrum
                            and its peak. Default: none.
  --max-lag T               The autocorrelation up to lag T, in time units.
                            Default: up to Sokal's window, where the integrated
                            autocorrelation time stops.
  --batches B               The batches of the batch-means confidence intervals.
                            Default: 20.
  --confidence C            The confidence level of the intervals. Default:
                            0.95.
  --tolerance TOL           Report whether the mean is converged: its interval
                            at most TOL times its magnitude, with batches of at
                            least 10 autocorrelation times, as
                            [statistics.convergence] tolerance. Default: none.
  --variance-tolerance TOL  With --tolerance, also the variance's interval at
                            most TOL times the variance. Default: none.
  --reference TABLE         For a [[forces]] file, the reference of the
                            coefficients CD and CL, an inline TOML table: {rho,
                            u, length} in 2D (forces per unit depth), {rho, u,
                            area} in 3D; u is the free-stream velocity, along
                            which CD is, and CL is across it (u turned by +90
                            degrees in 2D), or along lift = [x, y, z]. Default:
                            none.
  -o, --output DIR          Also write DIR/statistics.csv,
                            DIR/autocorrelation.csv and DIR/spectrum.csv, each
                            with a units line. Default: none.
  --format text|json        text: sections and tables, with the units of every
                            quantity; json: everything as one JSON object, the
                            spectrum and autocorrelation included, for scripts.
                            Default: text.
  -h, --help                Show this page.

Examples:
  $ mallard post signal solut/probe_wake_point.csv --column U_Y --times 60: --strouhal 1,0.2
  $ mallard post signal solut/probe_wake_arc_reductions.csv --column MEAN_P --tolerance 0.01
  $ mallard post signal solut/probe_line.csv --column P --point 12 --segment 20 -o line_12
  $ mallard post signal solut/forces_cylinder.csv --column CD --times 60: \
        --reference '{rho = 1, u = [0.2, 0], length = 1}' --format json | jq .statistics

Exit status:
  0  analyzed
  1  the file cannot be read, has no such column or point, or holds too few samples
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-post-signal
```

### mallard post convergence

```text
Usage: mallard post convergence RUN_DIR RUN_DIR [RUN_DIR...] [--quantity NAMES] [--time T | --average T0:T1]
       mallard post convergence RUN_DIR|FILE... --field NAME [--exact EXPR]

Estimates the discretization error of a case from runs of it at several
resolutions: for each quantity, the order of accuracy the runs show, the value
extrapolated to zero cell size and the fine run's grid convergence index (GCI),
an error band, by the procedure of Celik et al. (2008) with Roache's factors of
safety. A quantity's verdict says in words whether it converges, and how far to
trust the band.

Each RUN_DIR is a directory a run ran in. What identifies it is what its run
record (mallard.jsonl) records, never its name: its run, its cell count and its
input. The runs are ordered by cell count, whatever the order given, and their
refinement ratios follow from it. The quantities are the columns of the forces,
integrals and probe tables each run wrote ([[forces]], [integrals], [[probes]]),
or mallard post extract wrote into its directory from its snapshots, by default
their last values. Inputs that differ other than in [mesh], [run], [output] and
[[write_data]] are a warning.

Three runs give an observed order; more give one per three successive runs,
which agree once the runs are in the asymptotic range. Two runs assume the
design order with a factor of safety of 3, a warning. With --field the report is
the error norms of a field against an exact solution (--exact), or against the
finest run, and their observed orders; then FILE can also be a snapshot or
restart file of the whole mesh.

Options:
  --quantity NAMES    The quantities to study, separated by commas: TABLE:COLUMN
                      (integrals:rho2, forces_wall:F_x), a column of every table
                      (F_x), or a table (forces_wall), as the report names them.
                      Default: every column of every forces, integrals and probe
                      table that all the runs wrote.
  --time T            Take each quantity at simulated time T, in seconds (a row
                      every run wrote), or with --field the snapshot of time T.
                      Default: each run's last value (snapshot).
  --average T0:T1     Take the time average of each quantity over T0 <= t <= T1,
                      in seconds (trapezoidal, over the rows of the window): for
                      unsteady flows. Default: each run's last value.
  --order P           The order of accuracy to compare the observed orders with,
                      and the order a study of two runs assumes. Default: the
                      design order of the runs' reconstruction (FO 1, MUSCL 2,
                      TENO its order).
  --safety-factor F   The GCI's factor of safety. Default: 1.25 with three or
                      more runs, 3 with two (Roache).
  --sizes LIST        A representative cell size of each run, in the order
                      given, separated by commas: for refinements that are not
                      uniform, or time-step studies. Default: (1 /
                      cells)^(1/dim) from each run's cell count.
  --values NAME.json  Quantities computed elsewhere instead of the runs' tables:
                      a JSON array with one object of names and numbers per run,
                      in the order given ([{"Cd": 1.36}, ...]), such as a
                      campaign's QoIs. The runs still give the cell counts,
                      inputs and design order.
  --field NAME        Instead of quantities, the L1, L2 and Linf errors of this
                      field of each run's last snapshot (NAME[k] for a component
                      of a vector) against --exact, or without it against the
                      finest run's, remapped conservatively onto each coarser
                      run's cells (three or more runs).
  --exact EXPR        The exact solution of --field, an expression of x, y, z
                      and t, averaged over each cell (quadrature exact to degree
                      6) at the snapshot's time. Default: the finest run is the
                      reference.
  --format text|json  text: sections and tables, with the units of every
                      quantity; json: the same as one JSON object, for scripts.
                      Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard post convergence coarse medium fine          # every force, integral and probe
  $ mallard post convergence coarse medium fine --quantity forces_cylinder:F_x
  $ mallard post convergence n32 n64 n128 --average 10:20 --quantity F_x,F_y
  $ mallard post convergence n16 n32 n64 --field RHO --exact '1 + 0.2 * sin(2 * pi * (x - t))'
  $ mallard post convergence n16 n32 n64 n128 --field RHO
  $ mallard post convergence coarse fine --order 2 --format json

Exit status:
  0  no errors (there may be warnings: oscillating, two runs, an order far from the design's)
  1  a quantity diverges, a run cannot be read, or the runs are not of one case
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-post-convergence
```

### mallard pack

```text
Usage: mallard pack RUN_DIR [-o FILE] [--with-outputs small|all|none] [--format text|json]
       mallard pack --verify FILE [--format text|json]

Packs the last run of a run directory into one tar archive, for a paper's
supplement or a bug report: what it needs to run again and what it wrote. What
goes in comes from its run record (mallard.jsonl, Mallard 0.10 and later), never
from file names: the input as the run read it (from its run block) and the
resolved input, the mesh file (a generated mesh is made again from the input),
every other file it read (mechanisms, tables, profiles, probe points, the
restart file or remap source it started from), its start record (the run block:
code, build, where and how it ran), its run record, and the outputs
--with-outputs asks for, as its output records and resolved input name them.
Each file is checked against the SHA-256 the run recorded of it, so a file
changed since the run read or wrote it is refused.

The archive holds one directory, named as the archive: manifest.json (each file
with its role, size and SHA-256, and the command that reruns the run), run.json
(the start record), resolved.toml, case/ (the input, mesh and files read, laid
out as they were around the run directory, so the input's relative paths hold)
and output/ (the outputs, by their paths in the run directory). Unpacked
anywhere with tar -xf, the rerun command of the manifest, in its directory,
reproduces the run: bit for bit on the same build and rank count. A file the
input names by an absolute path is packed too, under absolute/, but the rerun
reads it from that path.

--verify checks an archive: every file against its manifest, and the input, mesh
and files read against the run block's own hashes. The archive is
gzip-compressed in builds with zlib (Mallard_ENABLE_ZLIB), else plain tar; any
tar reads both.

Options:
  --format text|json        text: sections and tables; json: the same as one
                            JSON object, for scripts: the archive, the rerun
                            command and each file with its role, size and
                            SHA-256 (--verify: each problem, and the result).
                            Default: text.
  -o, --output FILE         The archive: .tar.gz (gzip-compressed, in builds
                            with zlib) or .tar. Default: the run directory's
                            name with .tar.gz (.tar in builds without zlib), in
                            the current directory.
  --with-outputs small|all|none
                            The run's outputs to pack besides its run record:
                            small, its forces, integrals and probes (CSV files,
                            probe snapshots, spectra); all, also its snapshots
                            and restart files; none. Default: small.
  --verify                  Check the archive FILE instead: every file against
                            the size and SHA-256 its manifest records, no file
                            missing or added, and the input, mesh and files read
                            against the SHA-256 the run recorded.
  -h, --help                Show this page.

Examples:
  $ mallard pack runs/cylinder                         # cylinder.tar.gz
  $ mallard pack runs/cylinder -o cylinder_re100.tar.gz --with-outputs all
  $ mallard pack --verify cylinder.tar.gz
  $ tar -xf cylinder.tar.gz && cd cylinder/case && mallard -i input.toml

Exit status:
  0  the archive was written, or every file of it checks
  1  the run record or a file cannot be read, a file differs from the run's record of it, or (--verify) a file is missing, added or differs
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-pack
```

### mallard install

```text
Usage: mallard install <command> [options]

Commands on this install of Mallard.

Commands:
  mallard install verify          Check that this install works here: its
                                  environment, and a quick run of every solver

mallard install <command> --help shows the page of a command.

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-install
```

### mallard install verify

```text
Usage: mallard install verify [--format text|json] [--launcher COMMAND] [--keep DIR] [Kokkos options]

Checks an install where it is, for each solver it has (mallard2d, mallard3d):
the environment, as mallard check without an input reports it (the build,
devices, MPI), with no error; and a quick run, the Sod shock tube of mallard new
sod --quick (a slab one cell thick in 3D) to t = 0.2, which must finish and
match the exact solution: the undisturbed state ahead of the shock (rho 0.125, p
0.1, within 2%) and the largest Mach number (0.929, within 0.05), from the run
log's monitors.

Run it where the install will run, as a short job on the partition the runs use:
under --launcher, each check runs on the job's ranks. The JSON verdict holds
every check with its time and why it failed, the version and the prefix; an
installer records it with the install. A few seconds per solver on a CPU.

Options:
  --format text|json  text: one row per check with its status, time and why;
                      json: the verdict as one JSON object (schema
                      mallard-install-verify), for scripts and the GUI. Default:
                      text.
  --launcher COMMAND  Run the checks under this command, split at spaces: the
                      job's launcher ("srun -n 2", "mpirun -n 2"), or a
                      container runtime. Default: none, one process.
  --keep DIR          Make the checks' cases in DIR and keep them, with their
                      logs. Default: a temporary directory, removed.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard install verify
  $ srun -n 1 -c 4 mallard install verify --format json --kokkos-num-threads=4
  $ mallard install verify --launcher "mpirun -n 2" --keep verify

Exit status:
  0  every check passed
  1  a check failed, or no solver is installed
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-install-verify
```

### mallard test

```text
Usage: mallard test [--dim 2|3] [GoogleTest options] [Kokkos options]

Runs Mallard's test suites, mallard-test2d and mallard-test3d, one after the
other: those next to mallard (an install tree) or in the test directory of its
build tree. Multi-rank tests run under MPI: mpirun -n 3 mallard test
--gtest_filter='MPITest.*'.

Options:
  --dim 2|3                Run only the 2D or the 3D suite. Default: every suite
                           there is.
  --gtest_filter=PATTERN   Tests by name: --gtest_filter='Sod*:MPI*-*Slow*'.
  --gtest_list_tests       List the tests, run none: --gtest_list_tests.
  --gtest_repeat=N         Run N times: --gtest_repeat=50.
  --gtest_fail_fast        Stop at the first failure: --gtest_fail_fast.
  --gtest_brief            Print only failures and the summary: --gtest_brief=1.
  --gtest_output=xml:FILE  A JUnit report too: --gtest_output=xml:tests.xml.
  --gtest_*                Other --gtest_* options are passed to GoogleTest.
  --kokkos-*               Kokkos options, e.g. --kokkos-num-threads=8 (threads
                           per rank) or --kokkos-device-id=1 (the GPU; by
                           default each rank gets its own).
  -h, --help               Show this page.

Examples:
  $ mallard test
  $ mallard test --dim 3 --gtest_filter='Sod*' --kokkos-num-threads=2
  $ mallard test --gtest_list_tests

Exit status:
  0  every test passed
  1  a test failed, or there is no test suite
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-test
```

### mallard validate

```text
Usage: mallard validate --list [CASE...] [--format text|json]
       mallard validate CASE... | --all | --tag TAG [--reduced] [--ranks N] [--output DIR] [Kokkos options]

Runs validation cases, each in a copy of its directory: the runs, the scripts
that post-process them, and the comparison of every metric with its reference
(an exact solution, theory, an experiment, DNS, another code or Cantera) within
its tolerance. Prints each metric's value, reference, tolerance and PASS or
FAIL, and writes the report, OUTPUT/CASE/validate.json and validate.html: the
metrics, every command with its exit status and time, and the provenance (the
version and commit of this mallard, its build, the devices, ranks and threads,
and the run time).

A case is a [[case]] of a validate.toml in its directory
(examples/<case>/validate.toml): its runs, its scripts and its metrics with
their tolerances, as data, the one source of every number the docs publish
(docs/guide/validation.md). Runs Python (python3, or MALLARD_PYTHON) with numpy,
on the runner of Mallard's tools, tools/mallard/validate.py.

Options:
  --list              List the cases instead of running them (those named, else
                      every one): what each validates, its reference, its
                      metrics with their tolerances, its cost and whether it has
                      a reduced variant.
  --all               Every case.
  --tag TAG           The cases with this tag (reacting, particles, ...); give
                      it again for more tags.
  --dim 2|3           Only the 2D or the 3D cases. Default: both.
  --reduced           Run each case's reduced variant, sized for a CPU, with its
                      own tolerances; a case without one runs as it is, if it
                      runs on a CPU. Default: the full cases.
  --ranks N           Run the cases on N MPI ranks (mpirun -n N). Default: each
                      case's own, 1 for most.
  --launcher COMMAND  Run the cases under this command, split at spaces ("srun
                      -n 4"), instead of mpirun -n N. Default: mpirun -n N for a
                      case on more than one rank, else none.
  --output DIR        Run each case in DIR/CASE, a copy of its directory, with
                      its log and report. Default: validation, in the current
                      directory.
  --format text|json  text: each metric with its value, reference, tolerance and
                      verdict; json: the reports as one JSON object (schema
                      mallard-validate; mallard-validate-list for --list).
                      Default: text.
  --kokkos-*          Kokkos options, e.g. --kokkos-num-threads=8 (threads per
                      rank) or --kokkos-device-id=1 (the GPU; by default each
                      rank gets its own).
  -h, --help          Show this page.

Examples:
  $ mallard validate --list
  $ mallard validate heated_wall --kokkos-num-threads=2
  $ mallard validate --tag particles --reduced --output /tmp/validation

Exit status:
  0  every metric of every case passed
  1  a metric failed, a case could not run or was skipped (its solver is not installed)
  2  usage error, or a case that does not exist

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-validate
```

### mallard completion

```text
Usage: mallard completion bash|zsh|fish

Prints a script that makes the shell complete mallard's commands, their options
and the values those take: input files for -i, latest and restart files for
--restart, template names for mallard new, run directories for mallard ctl and
its requests, sections and keys of the key catalog for mallard list keys, output
fields of the field catalog for --fields, each item after a comma too. It is
made from the same table as the help pages and from the catalogs mallard list
keys and mallard list fields print, so it knows every command, key and field of
this build; templates come from mallard new when completing.

An install (cmake --install, Spack, the containers, the portable binaries) puts
the scripts where the shells look: share/bash-completion/completions/mallard,
share/zsh/site-functions/_mallard and
share/fish/vendor_completions.d/mallard.fish under its prefix. For a build tree,
or a prefix the shell does not search, load it from the shell's startup file, as
the examples show.

Options:
  -h, --help  Show this page.

Examples:
  $ source <(mallard completion bash)                  # in ~/.bashrc
  $ source <(mallard completion zsh)                   # in ~/.zshrc, after compinit
  $ mallard completion fish | source                   # in ~/.config/fish/config.fish
  $ mallard completion zsh > ~/.zfunc/_mallard         # or once, into a directory of fpath

Exit status:
  0  the script was printed
  2  usage error, or a shell other than bash, zsh and fish

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-completion
```

### mallard version

```text
Usage: mallard version [--format text|json]
       mallard --version

Prints the version of this build: the git description of the commit it was built
from, else the release.

With --format json, one JSON object for programs that drive Mallard, such as a
GUI or a workflow tool, to learn what this mallard supports before using it: the
version and commit (mallard), the build (dimension, precision, Kokkos backends,
MPI, GPU-aware MPI, NCCL, HDF5, CGNS, zlib), the versions of the libraries it
uses (dependencies), the dimensions of the solvers installed with it (mallard
--dim 3 version --format json describes the 3D one's build), and under
interfaces the schema name and version of every machine-readable output: the key
catalog, the check report, the run log, the run, snapshot and probe sampling
blocks of output files, the run directory report, run control (with its commands
and control files), the run endpoint record, run launch results, the grid
convergence report and the pack manifest. Each of these carries the same schema
and version fields; an addition keeps the version, a change that breaks a reader
increments it. Also: the session's requests with the one-shot command of each
(methods), the backend's devices (each GPU visible with its name and memory, and
the host's CPU and threads), and what run control takes (control: the socket's
commands, every key ctl set accepts with its type, units and the element it
names, the control files, and the routes ctl can take from here). The session's
initialize answers the same object, with the open case.

Options:
  --format text|json  text: the version alone, as mallard --version prints it;
                      json: the version, commit, build and dependencies, the
                      dimensions of the solvers installed with it, and the
                      schema and version of every machine-readable interface,
                      for programs that drive Mallard. Default: text.
  -h, --help          Show this page.

Examples:
  $ mallard --version
  $ mallard version --format json

Exit status:
  0  printed
  2  usage error

Documentation: https://matthewbonanni.github.io/mallard/docs/guide/cli/#mallard-version
```

<!-- END GENERATED pages -->
