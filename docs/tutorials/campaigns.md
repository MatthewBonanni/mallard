# Campaigns: a Reynolds sweep and a mesh study

One run answers one question at one point. Most questions take many: how the shedding frequency of the
cylinder changes with the Reynolds number, or how much of a drag coefficient is the mesh. This tutorial
asks both of the [cylinder tutorial](cylinder.md)'s case with two campaign files: a sweep over five
Reynolds numbers, compared with Williamson's measured Strouhal curve, and a study on three meshes that
gives the observed order, the extrapolated value and the grid convergence index (GCI) of the Strouhal
number and the drag. The sweep takes about 35 minutes and the mesh study about 50 minutes on two CPU
threads of a laptop, two points at a time.

You will use: a campaign file (`[[axis]]`, `set`, `[[qoi]]`, `[run]`), `python -m mallard.campaign plan`, `run`,
`status`, `results` and `convergence`, point directories that resume when run again, quantities of interest
reduced from the forces file over a time window, with a confidence interval for a mean, and a mesh axis that
makes each point's mesh with Gmsh. Files: [`tutorials/campaign/`](../../tutorials/campaign). Setup:
[Tutorials](index.md), with the [Python package](../guide/python.md) installed. Reference:
[Campaigns](../guide/campaigns.md).

## 1. The case and the questions

The cylinder tutorial's flow: a cylinder of diameter D = 1 in a stream at U = 0.2 (Mach 0.2), density 1,
run to t = 160 (32 D / U), so the Reynolds number is Re = U D / μ = 0.2 / μ. Above Re ≈ 47 the wake sheds
vortices at a frequency f; the Strouhal number St = f D / U grows with Re, and
[Williamson (1988)](../references.md#williamson-1988) fitted the measured curve of parallel shedding,

$$
St = -\frac{3.3265}{Re} + 0.1816 + 1.6 \times 10^{-4}\, Re, \qquad 49 < Re < 178,
$$

to within 1%. The questions:

1. **The sweep.** Does the computed St follow that curve from Re = 60 to 160, and how do the mean drag and
   the lift amplitude change?
2. **The mesh study.** At Re = 100, how far from the mesh-independent value are St and the drag on the
   tutorial's mesh?

Each is a campaign: one file that names a base case, the axes it varies, and the numbers to keep.

## 2. The sweep's campaign file

Copy the cylinder tutorial's input and geometry next to the campaign files:

```bash
mkdir campaign && cd campaign
cp $MALLARD/tutorials/cylinder/input.toml $MALLARD/tutorials/cylinder/cylinder.geo .
cp $MALLARD/tutorials/campaign/*.toml .
```

[`re_sweep.toml`](../../tutorials/campaign/re_sweep.toml) reads:

```toml
base = "input.toml"
prepare = "gmsh cylinder.geo -2 -o cylinder.msh"
links = ["cylinder.msh"]
directory = "re_sweep"

[run]
concurrency = 2
threads = 1

[[axis]]
name = "Re"
values = [60, 80, 100, 130, 160]
set = {"physics.mu" = "0.2 / Re"}

[[qoi]]
name = "Cd"
file = "forces_cylinder.csv"
value = "(F_X_PRESSURE + F_X_VISCOUS) / 0.02"
window = ["stationary", "end"]

[[qoi]]
name = "Cl_amplitude"
file = "forces_cylinder.csv"
value = "(F_Y_PRESSURE + F_Y_VISCOUS) / 0.02"
reduce = "amplitude"
window = [100.0, "end"]

[[qoi]]
name = "St"
file = "forces_cylinder.csv"
value = "F_Y_PRESSURE + F_Y_VISCOUS"
reduce = "frequency"
window = [60.0, "end"]
scale = 5.0
```

- **The base.** Every point is `input.toml` with the point's settings. `prepare` runs once, before the
  first point, to make the mesh; `links` names the files each point directory links to instead of copying
  (by default the campaign links every file `mallard files` says the base reads).
- **The axis.** `Re` is not a key of the input: `set` says what it sets, `physics.mu` as an expression of
  the axis. An axis named after a key (`name = "physics.mu"`) sets that key directly.
- **The quantities.** Each `[[qoi]]` reads a CSV file the run writes, here the wall forces of the
  `[[forces]]` table, takes an expression of its columns, keeps a window of times and reduces it to one
  number. The forces divided by ½ ρ U² D = 0.02 are the coefficients. `"stationary"` starts the window
  where the initial transient ends, as MSER-5 finds it, so the mean drag leaves out the start-up;
  `amplitude` is half the peak-to-peak lift after t = 100; `frequency` is the dominant frequency of the
  lift by FFT, and `scale = 5` (D / U) makes it St.
- **The run.** Two points at a time on one thread each. `launcher = "slurm"` (or `pbs`, `kubernetes`) with
  a job script would submit each point as a job instead.

`python -m mallard.campaign plan` writes the point directories and lists the points without running anything:

```text
point   Re
Re-60   60
Re-80   80
Re-100  100
Re-130  130
Re-160  160

5 points in re_sweep
```

Each directory holds the point's `input.toml`, with `mu` set, a `point.json` recording its values and the
digest of its input, and the link to the mesh. It is an ordinary case: `mallard -i input.toml` in it runs
that point alone.

## 3. Running and resuming

```bash
python -m mallard.campaign run re_sweep.toml
```

runs the five points two at a time, each in its own directory with its log in `mallard.out`. While it
runs, `python -m mallard.campaign status re_sweep.toml` in another terminal shows each point's state, the time it
has reached and its wall time; when it is done:

```text
point   status  attempts  t    wall (s)  outcome
Re-60   done    1         160  1112.9    finished
Re-80   done    1         160  896.2     finished
Re-100  done    1         160  767.6     finished
Re-130  done    1         160  640.8     finished
Re-160  done    1         160  597.2     finished

5 done
```

The state comes from each point's run record, `mallard.jsonl`, not from the driver's memory. Stop the
driver (Ctrl-C, a lost connection, a job's time limit) and `python -m mallard.campaign run re_sweep.toml` again
skips the points that are done and runs the rest; a point that failed is run again from its newest restart
file, up to `[run] retries` times. Change the campaign file after some points ran, a new value of `Re`
say, and only the new points run; change the input of a point that already ran and the campaign stops
with an error instead of mixing two cases in one table, until `--force` moves the old directory aside.

## 4. Results

```bash
python -m mallard.campaign results re_sweep.toml
```

computes the quantities of every point and writes them, one row per point, to `re_sweep.results.csv`:

```text
point   Re   status  Cd       Cd_ci        Cl_amplitude  St
Re-60   60   done    1.43794  0.000856651  0.137112      0.13627
Re-80   80   done    1.39151  0.00177732   0.240407      0.153497
Re-100  100  done    1.36803  0.00292186   0.330021      0.165734
Re-130  130  done    1.35411  0.0050505    0.451458      0.176868
Re-160  160  done    1.35241  0.00706802   0.557607      0.185475

5 rows in re_sweep.results.csv
```

`Cd_ci` is the half-width of the 95% confidence interval of the mean drag, from batch means of the
window; a frequency or an amplitude has none. Each row also carries what made it: the SHA-256 of the
point's input, the run ID, Mallard's version and git hash, the time reached and the wall time, so the
table can be traced back to the runs after the directories are gone.

![St and the mean drag coefficient against Re: the campaign's five points on Williamson's curve, the drag falling with Re](../images/tutorials/campaign_re_sweep-light.svg#gh-light-mode-only)
![St and the mean drag coefficient against Re: the campaign's five points on Williamson's curve, the drag falling with Re](../images/tutorials/campaign_re_sweep-dark.svg#gh-dark-mode-only)

The five Strouhal numbers are within 0.9% of Williamson's curve (+0.4%, +0.4%, +0.9%, 0.0% and -0.5%
from Re = 60 to 160), the accuracy of the fit itself. The mean drag falls from 1.44 to 1.35 and flattens,
a little above incompressible references (1.33-1.35 at Re = 100) for the reasons the
[cylinder tutorial](cylinder.md) gives: Mach 0.2 and a domain of finite size. The lift amplitude grows
fourfold over the range. The confidence interval of the drag widens with Re because the shedding swings
the drag more, but stays below 0.6% of its value: the windows are long enough for the means quoted.
Re = 60 takes the longest, 19 minutes against 10 for Re = 160: its larger viscosity makes the viscous time
step limit the smaller one.

## 5. The mesh study

[`mesh_study.toml`](../../tutorials/campaign/mesh_study.toml) runs Re = 100 on three meshes:

```toml
base = "input.toml"
links = ["cylinder.geo"]
directory = "mesh_study"

[[axis]]
name = "h"
kind = "mesh"
values = [1.4, 1.0, 0.7]
command = "gmsh cylinder.geo -2 -setnumber refine {1 / h} -o cylinder.msh > gmsh.log"
```

with the same `Cd` and `St` quantities. `kind = "mesh"` makes `h` a refinement axis: the relative cell
size, 1 the tutorial's mesh. A generated mesh (`[mesh] type = "cartesian"`) is refined by the campaign
itself, which divides `Nx`, `Ny` and `Nz` by `h`; a Gmsh mesh is made by `command`, run in each point's
directory before its first run, with `{1 / h}` replaced by the point's value. `cylinder.geo` divides every
cell size by `refine`, so the three meshes have 6,708, 13,014 and 26,286 cells.

```bash
python -m mallard.campaign run mesh_study.toml
python -m mallard.campaign convergence mesh_study.toml
```

`convergence` groups the points by the other axes (here there are none, so one group, `all`), and runs
[`mallard post convergence`](../guide/cli.md#mallard-post-convergence) on it with the quantities the
campaign computed for each point, so the observed order, the Richardson extrapolation and the GCI are the
same as for runs studied by hand ([From run to figure](post_processing.md#6-how-large-is-the-discretization-error-mallard-post-convergence)):

```text
all: 3 points, h = 1.4, 1, 0.7
qoi  finest   extrapolated  order  GCI       behavior   status
Cd   1.36839  1.36848       4.62   0.00808%  monotonic  warning
St   0.16595  0.166073      2.89   0.0924%   monotonic  ok
  Cd: converging monotonically, order 4.62 (design 3), extrapolated 1.3684807; fine-grid value 1.3683922 +/- 0.00808% (GCI, Fs = 1.25); order 4.62 is more than 1 from the design order 3
  St: converging monotonically, order 2.89 (design 3), extrapolated 0.16607277; fine-grid value 0.16595015 +/- 0.0924% (GCI, Fs = 1.25)
```

![St and the mean drag against (h / h1)^p for the three meshes, the line to the extrapolated value and the GCI of the finest mesh](../images/tutorials/campaign_mesh_study-light.svg#gh-light-mode-only)
![St and the mean drag against (h / h1)^p for the three meshes, the line to the extrapolated value and the GCI of the finest mesh](../images/tutorials/campaign_mesh_study-dark.svg#gh-dark-mode-only)

The Strouhal number converges at an observed order of 2.89, close to the scheme's 3, to 0.1661; on the
tutorial's mesh (h = 1) it is 0.1657, 0.2% below the extrapolated value, and the GCI of the finest mesh
is 0.09%. The mesh is not what limits the comparison with Williamson's curve above.

The drag tells a second story. It also converges monotonically, but its changes, 0.0016 and then 0.0004,
are smaller than the uncertainty of each mean: `Cd_ci` of the sweep's Re = 100 point is 0.0029. The
observed order of 4.62, which `convergence` flags as more than 1 from the design order, is fitted to
differences of the size of the statistical noise, and its GCI of 0.008% is not an error estimate. What the
study does show is that the mesh error of the mean drag is 0.15% on the coarsest mesh and 0.03% on the
tutorial's, under its sampling uncertainty: a longer window, not a finer mesh, would sharpen it. The point at h = 1 is the
sweep's Re = 100 point made again (the same mesh and input), and its drag, 1.3680, matches.

## 6. Going further

- **More axes.** Each `[[axis]]` multiplies the points: an axis of Mach numbers next to `Re` gives every
  pair. With several continuous parameters, `[design] type = "sobol"` (or `"latin-hypercube"`) and
  `n = 32` sample their `range`s instead of taking every combination.
- **Continuation.** `[continuation]` starts each point from the last restart of its nearest finished
  point, remapped onto its own mesh, instead of from the input's initial state: in a sweep the shedding
  is already established, and a point reaches its stationary window sooner.
- **A cluster.** `[run] launcher = "slurm"` with `script = "job.sh"` (one of the
  [job scripts](cluster.md)) submits each point as a job; `python -m mallard.campaign run --no-wait` returns once
  they are submitted, and `status` follows them.
- **Scripts.** Every command takes `--format json`, and the table is a CSV (or Parquet with `--output
  results.parquet`); [`plot_campaign.py`](../../tutorials/campaign/plot_campaign.py) draws the figures
  above from `re_sweep.results.csv` and the convergence report.

## Pitfalls

- **A window that starts before the flow is established.** The drag's mean over a window with the
  start-up in it is biased; `"stationary"` cuts the transient, and a frequency needs several periods
  after the shedding has set in, which is why the windows of `St` and `Cl_amplitude` start at t = 60 and
  100.
- **A mesh study on too coarse a range.** If the three values are not in the asymptotic range, the
  observed order is meaningless; `convergence` says so in its verdict (`behavior` oscillatory or
  divergent), and its GCI is then no error estimate.
- **Editing a point's input by hand.** The campaign owns the point directories: an input changed there
  no longer matches the planned digest, and `run` stops with an error rather than overwrite it.
