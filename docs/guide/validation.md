# Validation cases

Every validation number Mallard publishes, in [the examples](../../examples/README.md) and on the
website's validation page, comes from a case you can rerun with one command. The command runs the case,
post-processes it and compares each number with its reference (an exact solution, theory, an experiment,
DNS, another code or Cantera) within a stated tolerance, then says PASS or FAIL:

```bash
mallard validate --list
mallard validate heated_wall --kokkos-num-threads=4
```

Use it to check that your build reproduces Mallard's results on your machine, to check a change to the
solver against every case it touches, or to add a result of your own that stays reproducible.

## Running cases

`mallard validate --list` prints every case: what it validates, its reference, its metrics with their
tolerances, its cost, and whether it has a reduced variant. `--list --format json` gives the same as one
JSON object (schema `mallard-validate-list`).

`mallard validate CASE...` runs the cases named; `--all` runs every one, and `--tag TAG` those with a tag
(`--tag particles`). Each case runs in a fresh copy of its directory, `validation/CASE` under the current
directory (`--output DIR` puts it elsewhere), so a run never writes into the source or install tree. For
each metric it prints the value, the reference, the tolerance and the verdict:

```text
heated_wall: Heated wall
  run input.toml: 1.4 s
  energy_balance  1.97373e-16  (<= 1e-10)  PASS
  local_heat      0.00253737  (<= 0.02)  PASS
heated_wall: PASS in 1.6 s; report validation/heated_wall/validate.json
```

The exit status is 0 only if every metric of every case passed; a case whose run or script fails, or that
needs a solver the install does not have (a 3D case with only `mallard2d`), counts as failed.

| Option | Default | What it does |
|---|---|---|
| `--reduced` | the full cases | Run each case's reduced variant, sized for a CPU, with its own tolerances; a case without one runs as it is if it runs on a CPU |
| `--ranks N` | the case's `ranks`, 1 for most | Run on N MPI ranks with `mpirun -n N` |
| `--launcher COMMAND` | `mpirun -n N` on more than one rank | Run under this command instead (`"srun -n 4"`) |
| `--dim 2\|3` | both | Only the 2D or the 3D cases |
| `--output DIR` | `validation` | Where the cases run |
| `--format json` | `text` | The reports as one JSON object (schema `mallard-validate`) |
| `--kokkos-*` | | Passed to every run (`--kokkos-num-threads=4`) |

Results do not depend on the number of ranks or threads ([Reproducibility](../../CONTRIBUTING.md#reproducibility)),
so `--ranks` and `--kokkos-num-threads` change only the run time.

## The report

Each case writes `validate.json` and `validate.html` in its directory, with `validate.log` (the output of
every command) beside them. The report holds the verdict, each metric (value, reference, tolerance, pass),
every command with its exit status and time, the total run time, and the provenance: the version, commit
and build of the `mallard` that ran it (as `mallard version --format json` reports them), the CPU or GPUs,
the ranks, launcher and Kokkos options, and the Python version. It never records the host's name.

## How a case is defined

A case is a `[[case]]` of the `validate.toml` in its directory: `examples/<case>/validate.toml` for an
example compared as it is, `validation/<case>/validate.toml` for a study that varies an input (resolutions,
schemes) or runs a case of its own. It holds the runs, the scripts that post-process them, and each metric
with its tolerance, as data. It is the one source of each published number: change a tolerance there, not
in a script.

```toml
[[case]]
name = "heated_wall"
title = "Heated wall"
validates = "wall_heat_flux: the energy balance of a closed box and where the heat enters"
reference = "the heat that entered through the floor, q A t"
reference_kind = "exact"
tags = ["boundary-conditions", "heat-transfer"]
dim = 2
cost = "seconds on one CPU thread"
cpu_minutes = 0.1
docs = ["examples/README.md"]
run = ["input.toml"]
post = [["check_heated_wall.py", "solut/box"]]

[[case.metric]]
name = "energy_balance"
quantity = "largest relative difference between the energy gained and q A t"
max = 1e-10
```

| Key | Default | What it is |
|---|---|---|
| `name` | required | The case's name, unique among all cases: what `mallard validate NAME` takes |
| `title`, `validates` | required | Its title, and what it validates (the feature and the regime) |
| `reference` | required | What it is compared with, and its source |
| `reference_kind` | required | `exact`, `theory`, `experiment`, `dns`, `code` or `cantera` |
| `tags` | `[]` | Tags for `--tag` |
| `dim` | required | 2 or 3: the solver it runs on |
| `ranks` | 1 | The MPI ranks it runs on |
| `cpu_minutes`, `gpu_hours` | one required | Its cost; a case with `gpu_hours` needs a `[case.reduced]` variant |
| `cost` | `""` | Its cost in words, with the hardware it was measured on |
| `docs` | `[]` | The pages that publish its numbers |
| `run` | `[]` | The input files, run in order with `mallard -i`; a table `{input = "...", set = ["KEY=VALUE"]}` passes `--set` |
| `post` | `[]` | The scripts that post-process the runs (or make them), each a list: the script (run with the runner's Python) and its arguments; a case needs `run` or `post` |
| `[[case.metric]]` | at least one | `name`, `quantity` (what it measures), `unit` (optional), `reference` (optional; else the script's), and a tolerance: `abs` or `rel` about the reference, and `min` or `max` bounds on the value |
| `[case.reduced]` | none | The variant `--reduced` runs: `run`, `post`, `metric`, `cpu_minutes` and `cost`, each replacing the case's |

A misspelled key, a metric without a tolerance or a case without metrics is an error that names the file
and the key.

## Writing a case's script

A script computes its metrics from the runs and reports them with `mallard.validate.verdict`, giving its
own directory and a dict of metric names to values, or to `(value, reference)` for a reference the script
computes (an exact solution of the input's parameters):

```python
from mallard import validate

sys.exit(validate.verdict(os.path.dirname(os.path.abspath(__file__)), {"energy_balance": worst}))
```

Under `mallard validate`, `verdict` hands the values to the runner, which compares them. Run by hand from
the case's directory (`python check_heated_wall.py solut/box`), it compares them with the tolerances of
`validate.toml` itself, prints each and returns 1 if one fails, so the script and the command never
disagree. A metric the case declares and no script reports fails as `missing`; a NaN never passes.

A study that makes its own runs (each resolution of a convergence study, each scheme) writes their inputs
and runs them with `mallard.validate.run(directory, text)`, which runs `mallard -i` there with the launcher,
ranks and Kokkos options of `mallard validate`, and does not run again a run that finished with the same
input. Its figures go in `mallard.validate.figures()`, and the report shows every PNG and SVG there. The
scripts of `validation/` share `validation/common.py` (Mallard's runs, its output read as cells, exact
solutions, the figure style), which `mallard validate` puts on their `PYTHONPATH`; a `--reduced` flag of
a script selects the coarser runs of the case's reduced variant:

```toml
post = [["convergence.py"]]

[case.reduced]
cpu_minutes = 15
post = [["convergence.py", "--reduced"]]
metric = [{name = "order_quads_p5", quantity = "observed order, TENO-E 5, 56 to 112 cells", min = 4.25}]
```
