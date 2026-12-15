# Sampling a design space: the oblique shock over Mach number and γ

A sweep varies one parameter at a time. With two or more, every combination of a few values of each
grows fast, and most of the points repeat the same few values of each axis. A sampled design spreads the
same number of runs over the whole space instead. This tutorial samples the
[wedge tutorial](wedge.md)'s oblique shock at 16 inflows of a Sobol design over the Mach number and the
ratio of specific heats γ, reduces each run to the pressure ratio and the Mach number behind the shock,
and checks every point against the θ-β-M relation. It then runs the same design again with continuation,
each point started from the steady state of its nearest neighbor, and measures whether that pays. Each
design takes under a minute on two CPU threads of a laptop.

You will use: `[design] type = "sobol"` and `"latin-hypercube"`, axes given as a `range`, `set` with
expressions of several axes, an `[axis.set]` table, a steady-state trigger that ends each run,
quantities of interest from a probe (`reduce = "last"`), `[continuation]`, and the `[run]` keys of the
cluster launchers. Files: [`tutorials/sampling/`](../../tutorials/sampling). Setup:
[Tutorials](index.md), with the [Python package](../guide/python.md) installed. Before this one: the
[wedge](wedge.md) and [campaigns](campaigns.md) tutorials. Reference: [Campaigns](../guide/campaigns.md).

## 1. The case and the question

Air at Mach M meets an 8° ramp, and an attached oblique shock turns the flow parallel to it. For a
perfect gas, the shock angle β, the pressure ratio p₂/p₁ across the shock and the Mach number M₂ behind
it depend on M and γ alone, through the θ-β-M relation that
[`oblique_shock.py`](../../tutorials/wedge/oblique_shock.py) solves. The question: over
1.6 ≤ M ≤ 2.6 and 1.15 ≤ γ ≤ 1.67, from a polyatomic gas to a monatomic one, does the solver give
p₂/p₁ and M₂ on the tutorial's coarse mesh, and how far off is it anywhere in that range? Every inflow of
the range has an attached shock: the largest deflection the flow can take is at least 12.5° (at M = 1.6,
γ = 1.67), above the ramp's 8°.

The base case, [`input.toml`](../../tutorials/sampling/input.toml), is the wedge tutorial's on a coarse
80 × 80 mesh of a domain 2 m tall instead of 1.5 m, so that even the steepest shock of the range
(β = 49.6° at M = 1.6, γ = 1.67) leaves through the outlet instead of reflecting from the top. It adds
three tables:

```toml
[[triggers]]
name = "steady"
when = "residuals_RHO < 1e-6 and residuals_MOMENTUM < 1e-6 and residuals_ENERGY < 1e-6"
do = "stop"

[[probes]]
name = "ramp"
point = [1.4, 0.2]
fields = ["P", "T", "U_X", "U_Y"]
interval = 10

[[write_data]]
prefix = "./solut/restart"
format = "restart"
time_interval = 0.01
```

- **The trigger** stops the run once the state no longer changes, its residuals below 10⁻⁶
  ([Triggers](../guide/running.md#triggers)), so each point runs as long as its own flow needs, up to
  `t_stop = 0.2` s, far more than any needs. A run a trigger stops counts as done.
- **The probe** sits 0.07 m above the ramp at x = 1.4 m, behind the shock for every inflow of the range,
  in the uniform state theory predicts there.
- **The restart files** are for continuation (section 5): a point continued from another starts from
  that point's last restart file.

## 2. The design

[`sobol.toml`](../../tutorials/sampling/sobol.toml):

```toml
base = "input.toml"
directory = "sobol"

[design]
type = "sobol"
n = 16

[run]
concurrency = 2
threads = 1

[[axis]]
name = "M"
range = [1.6, 2.6]
[axis.set]
"boundaries[left].u" = ["M * sqrt(gamma * 101325 / (1.225 * 298.15) * 300)", 0.0]
"initialize.u" = ["M * sqrt(gamma * 101325 / (1.225 * 298.15) * 300)", 0.0]

[[axis]]
name = "gamma"
range = [1.15, 1.67]
set = {"physics.gamma" = "gamma"}

[[qoi]]
name = "p_ratio"
file = "probe_ramp.csv"
value = "P / 101325"
reduce = "last"

[[qoi]]
name = "M2"
file = "probe_ramp.csv"
value = "((U_X**2 + U_Y**2) / (gamma * 101325 / (1.225 * 298.15) * T)) ** 0.5"
reduce = "last"
```

- **The axes are ranges.** A `range` is sampled by the design; in a product design it would need `n`
  points of its own.
- **One axis can read another.** Neither `M` nor `gamma` is a key of the input. `gamma` sets
  `physics.gamma`; `M` sets the inflow speed, M times the speed of sound √(γ R T) at T = 300 K with
  Mallard's gas constant R = p_ref / (ρ_ref T_ref), so its expressions read both axes. Each element of a
  list is an expression or a number, so `[..., 0.0]` is a vector. A `set` with several keys reads best as
  its own `[axis.set]` table.
- **The quantities** read the probe's file. `reduce = "last"` takes the final row: the steady state.
  `p_ratio` is the pressure over the inflow's; `M2` is the speed over the local speed of sound, an
  expression of the probe's columns and of the axis `gamma`.

`mallard campaign plan sobol.toml` lists the points, named by their index and values:

```text
point                       M       gamma
0000_M-1.6_gamma-1.15       1.6     1.15
0001_M-2.1_gamma-1.41       2.1     1.41
0002_M-2.35_gamma-1.28      2.35    1.28
0003_M-1.85_gamma-1.54      1.85    1.54
...
0015_M-1.6625_gamma-1.6375  1.6625  1.6375

16 points in sobol
```

![The 16 points of the Sobol design and of a Latin hypercube with seed 1 in the (M, γ) plane, with the 16 equal intervals of each axis](../images/tutorials/sampling_designs-light.svg#gh-light-mode-only)
![The 16 points of the Sobol design and of a Latin hypercube with seed 1 in the (M, γ) plane, with the 16 equal intervals of each axis](../images/tutorials/sampling_designs-dark.svg#gh-dark-mode-only)

Both designs put exactly one point in each of the 16 intervals of each axis, so each axis is sampled as
finely as a sweep of 16 values. A 4 × 4 product grid of the same cost would test only four values of
each. The Latin hypercube ([McKay et al. 1979](../references.md#mckay-1979)) places its points at random
within that constraint: `[design] seed` picks the draw, and the same seed gives the same points. The
Sobol points ([Joe and Kuo 2008](../references.md#joe-kuo-2008)) are deterministic and also balanced in
the plane: each of the 16 squares of a 4 × 4 grid holds one point. That holds for the first 2ᵏ points, so
take `n` a power of two. Point 0 of a Sobol design is the corner of the lowest values.

## 3. Running and results

```bash
mkdir -p run/sampling && cd run/sampling
cp $MALLARD/tutorials/sampling/*.toml .
mallard campaign run sobol.toml
mallard campaign results sobol.toml
```

```text
point                       M       gamma   status  p_ratio  M2
0000_M-1.6_gamma-1.15       1.6     1.15    done    1.38254  1.3757
0001_M-2.1_gamma-1.41       2.1     1.41    done    1.5656   1.803
0002_M-2.35_gamma-1.28      2.35    1.28    done    1.55807  2.0792
...
0015_M-1.6625_gamma-1.6375  1.6625  1.6375  done    1.59228  1.33057

16 rows in sobol.results.csv
```

Each run stops on its trigger after 251 to 751 steps, a second or two each: the high Mach numbers
first, whose shocks are shallow and whose flow leaves the domain sooner.

```bash
python3 $MALLARD/tutorials/sampling/plot_sampling.py . --out .
```

compares each point with the θ-β-M relation (it imports the wedge tutorial's `oblique_shock.py`):

![The error of the pressure ratio and of the Mach number behind the shock of the 16 points against the θ-β-M relation, by Mach number, colored by γ](../images/tutorials/sampling_theory-light.svg#gh-light-mode-only)
![The error of the pressure ratio and of the Mach number behind the shock of the 16 points against the θ-β-M relation, by Mach number, colored by γ](../images/tutorials/sampling_theory-dark.svg#gh-dark-mode-only)

Every point is within 0.01% of the theory's pressure ratio and 0.05% of its Mach number, on a mesh of
6,400 cells: behind a straight shock the state is uniform, which a finite-volume scheme reproduces
exactly once the shock is resolved, and the probe sits far enough from it. The Mach number's error, a
few hundredths of a percent below the theory, grows with M. That is the answer to the question: over the whole range, the coarse mesh is accurate to
a few hundredths of a percent, a statement no single run and no one-axis sweep could make.

## 4. Changing the design

The design is part of the campaign file, so changing it changes the points. `n = 32` keeps the first 16
points of the Sobol sequence, which have the same names and inputs, and adds 16: `run` runs only the new
ones. A Latin hypercube of a different `n` or `seed` is a different set of points, and so are new axis
ranges; points that already ran with another input stop `run` with an error until `--force` moves them
aside. Axes given as `values` combine with the samples: a third axis `values = ["HLLC", "Roe"]` of
`numerics.riemann_solver` would run the 16 samples with each solver, 32 points.

## 5. Continuation

Each point starts from the uniform inflow, and most of its run is the shock forming and settling.
[`sobol_continued.toml`](../../tutorials/sampling/sobol_continued.toml) is the same design with one more
table:

```toml
[continuation]
```

Now every point but the first starts from the last restart file of its nearest point in the (M, γ)
plane, remapped onto its mesh: a shock at a nearby angle that only has to move a little. Distances are
measured with each axis scaled to its range, `[continuation] weights` makes an axis count more or less,
and the sources form a tree grown from point 0, so a point waits only for its own source.

```bash
mallard campaign run sobol_continued.toml
mallard campaign results sobol_continued.toml
```

Each continued point's `point.json` records its source (`continue_from`) and the restart it started
from, and its `input.toml` the `[initialize] type = "remap"` that loads it. The quantities are the same
as without continuation to the digits printed: the steady state does not depend on where it started.

![The time steps each point took to its steady state, from the uniform inflow and continued from its nearest point](../images/tutorials/sampling_continuation-light.svg#gh-light-mode-only)
![The time steps each point took to its steady state, from the uniform inflow and continued from its nearest point](../images/tutorials/sampling_continuation-dark.svg#gh-dark-mode-only)

Here continuation does not pay: every continued point takes more steps than the same point from the
uniform inflow, 8,451 in all against 6,816 (+24%), and the points run in the order of the tree rather
than two at a time. A supersonic flow forgets its initial state in about one pass through the domain: from
the uniform inflow, the shock forms at the corner and is swept into place. A neighbor's state has a shock
at the wrong angle and a state behind it at the wrong pressure (for a new γ, the remapped energy is a
different pressure everywhere), which must be pushed out the same way, and from a worse start. The
feature works (the values are the same); the measurement is what says it does not help this case.

Continuation is meant for transients that are long compared with the change between neighbors: a
cylinder wake that takes several shedding periods to settle (the [campaigns tutorial](campaigns.md)), a
boundary layer or a recirculation that builds up slowly.
Measure it as here, on a few points, before running a large design with it.

A continued point also continues its source's simulated time: the remap starts at the source's last
step and time. Along a chain of continued points the end time grows (to 0.09 s here), so `t_stop` must
leave room for the whole chain; a point that starts at or past it runs no steps and has no values.

## 6. On a cluster

The same campaign runs each point as a batch job when `[run]` names a scheduler and a job script, a copy
of one of the [job scripts](cluster.md) edited for the machine:

```toml
[run]
launcher = "slurm"            # or "pbs", "kubernetes"
script = "slurm.sh"
concurrency = 16              # jobs queued at once
submit_args = ["--time=00:30:00", "--partition=debug"]
job_prefix = "shock"          # job names: shock-0000_M-1.6_gamma-1.15, ...
```

`mallard campaign run sobol.toml --no-wait` submits what can start and returns; `mallard campaign
status sobol.toml` shows the jobs as they run, and `run` again submits the rest, such as continued
points whose sources have finished. A point is running while the scheduler has a job of its name, and a
job script that resubmits itself after its time limit stays the same point. On Kubernetes the script is
a job manifest with `{name}` and `{workdir}` in it, and `container_root` is where the campaign directory
is mounted in the container. The local launcher's `ranks`, `threads`, `mpirun` and `args` are the job
script's business there and are errors in `[run]`.

## Pitfalls

- **A design larger than the question.** The error of this case varies slowly over the range, so 16
  points show it; a quantity with sharp features (a detachment boundary, a transition) needs points
  where they are, which a second, narrower campaign gives.
- **A probe outside the region it is meant for.** A fixed probe is behind the shock only while the shock
  angle allows it: check the extremes of the range (here M = 2.6, γ = 1.15, the shallowest shock) before
  running the rest.
- **Continuation across a change of regime.** A source with a different flow topology (an attached
  shock for a detached one) is a poor start, and a point continued from it can take longer than from
  its initial state.
- **A trigger that never fires.** A residual that stalls above the threshold runs each point to
  `t_stop`. The run log's `W-HEALTH-STALL` events say so, and `status` shows the time each point
  reached.
