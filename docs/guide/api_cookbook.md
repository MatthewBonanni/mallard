# API cookbook

Recipes for the [C++](cpp_api.md) and [Python](python.md#running-cases) APIs,
each a complete program of [`examples/api`](../../examples/api) that CI runs:
the code below is that program's, included as it is. They build on the shock
tube of the tutorials ([C++](cpp_api.md#tutorial),
[Python](python.md#tutorial-a-case-from-python)); the Python recipes import it
from [`tube.py`](../../examples/api/tube.py), a function that returns the case
with the initial state, mesh and stop time given. Each runs in seconds:

```sh
cd examples/api && python3 sweep.py --kokkos-num-threads=2
```

## Parameter sweeps

Build each case from one base with `case.set`, and give each run a directory of
its own with its input (`case.save`), run log and report: `mallard -i` on any
of those inputs reruns that run, bit for bit. Read the result from the fields
before `finish()`, which ends the run and its fields. Here the shock speed of
five pressure ratios, against the exact solution
([`sweep.py`](../../examples/api/sweep.py)):

<!-- example: examples/api/sweep.py#sweep -->
```python
import os

rows = []
for ratio in (2, 5, 10, 20, 50):
    directory = f"ratio_{ratio}"
    os.makedirs(directory, exist_ok=True)
    case = (tube(p=f"x < 0.5 ? {ratio * 1e4} : 1e4", t_stop=(0.3, "ms"), Nx=256, Ny=2)
            .set(config.Output(run_log=f"{directory}/mallard.jsonl", report=f"{directory}/report.html"))
            .save(f"{directory}/input.toml"))
    solver = mallard.Solver(case)
    solver.set_log(lambda message: None)               # quiet: the run log has it all
    while solver.step():
        pass
    x = solver.field("CENTROID")[:, 0]
    shock = x[solver.field("RHO") > 1.05 * 0.125].max()  # the farthest gas the shock compressed
    rows.append((ratio, (shock - 0.5) / solver.time(), exact_shock_speed(ratio)))
    solver.finish()

print("p_left/p_right  shock speed [m/s]  exact [m/s]")
for ratio, speed, exact in rows:
    print(f"{ratio:14d}  {speed:17.1f}  {exact:11.1f}")
np.savetxt("sweep.csv", rows, delimiter=",", header="ratio,shock_speed,exact", comments="")
```

```text
p_left/p_right  shock speed [m/s]  exact [m/s]
             2              371.1        368.8
             5              462.2        449.8
            10              566.4        554.1
            20              722.7        715.2
            50             1074.2       1057.5
```

The runs share one process and one session, one after another. To run them at
once, see [Batch runs for a dataset](#batch-runs-for-a-dataset). The C++ API
sweeps the same way ([Building a case in code](cpp_api.md#building-a-case-in-code)).

## Coupling through callbacks

A per-step callback runs between two steps with the solver's state at hand:
it reads monitors (the same on every rank) and fields (this rank's cells),
hands them to the other model, and sets the state the next step starts from
(`writable_field`, `commit_state`; the run log records each `state_set`). Here
a lumped model of a tank closes the right end of the tube: after every step it
takes the mean pressure of the last tenth of the tube from a probe, advances,
and pulls the last cells toward its own pressure by scaling their conservative
variables, which changes density and pressure at the same velocity and
temperature ([`coupling.cpp`](../../examples/api/coupling.cpp)):

<!-- example: examples/api/coupling.cpp#coupling -->
```cpp
const mallard::Case c = shock_tube().set(
    config::Probes(0).name("end").region(config::Region().type("half_space").point({0.9, 0.0}).normal({-1.0, 0.0}))
        .fields({"P"}).reductions({"mean"}).interval(1));
mallard::Solver solver(c);
solver.set_log([](const mallard::LogMessage &) {});

struct Tank {
    double p = 1e4;               // Pa
    double time_constant = 2e-4;  // s
    double advance(double p_tube, double dt) { return p += (p_tube - p) * dt / time_constant; }
} tank;
double last_time = 0.0, last_print = -1.0;

solver.on_step([&](mallard::Solver & s) {
    const double p_end = s.monitor("end_MEAN_P")->value;  // the same on every rank
    tank.advance(p_end, s.time() - last_time);
    last_time = s.time();

    const mallard::Field p = s.field("P", mallard::Memory::host);
    const mallard::Field centroid = s.field("CENTROID", mallard::Memory::host);
    mallard::Field state = s.writable_field("conservatives", mallard::Memory::host);
    const double relaxation = 0.1;  // of the gap to the tank's pressure, per step
    if (state.type == mallard::ScalarType::float64) {
        scale_cells<double>(state, centroid, 0.97, [&](int64_t i) {
            return 1.0 + relaxation * (tank.p / value<double>(p, i) - 1.0);
        });
    } else {
        scale_cells<float>(state, centroid, 0.97, [&](int64_t i) {
            return 1.0 + relaxation * (tank.p / value<float>(p, i) - 1.0);
        });
    }
    s.commit_state();

    if (root && s.time() - last_print >= 1e-4) {
        std::cout << "t = " << s.time() * 1e3 << " ms: tube end " << p_end << " Pa, tank " << tank.p << " Pa\n";
        last_print = s.time();
    }
});
const int status = solver.run();
```

```text
t = 0.747697 ms: tube end 13551.9 Pa, tank 10481.8 Pa
t = 0.850578 ms: tube end 25295.2 Pa, tank 14600.7 Pa
t = 0.953252 ms: tube end 35275.5 Pa, tank 21540.7 Pa
the tank reached 24935.7 Pa
```

The program runs unchanged on several processes (`mpirun -n 2 ./coupling`),
with the same results: each rank scales its own cells, and the monitor gives
every rank the same pressure. A callback that only reads keeps the run bit for
bit that of `mallard -i`. To couple with a code that has ranks of its own, give
Mallard a communicator of some of them
([MPI](cpp_api.md#mpi), [Python](python.md#running-cases)).

## Setting the state from external data

After `setup()`, the state is the input's initial state; overwrite it with
data from elsewhere (a measurement, another code's solution, a model) and
`commit_state()`. Interpolate onto the cell centroids (`CENTROID`), and set
every conservative variable. Here a pressure pulse given as a table
([`external_state.py`](../../examples/api/external_state.py)):

<!-- example: examples/api/external_state.py#external -->
```python
profile = np.loadtxt("profile.csv", delimiter=",", skiprows=1)  # x [m], p [Pa]
solver = mallard.Solver(tube(rho=str(rho0), p=str(p0), t_stop=(0.6, "ms"), Nx=200, Ny=2))
solver.set_log(lambda message: None)
solver.setup()
cells = solver.field("CENTROID", memory="host")[:, 0]
p = np.interp(cells, profile[:, 0], profile[:, 1])
rho = rho0 * (p / p0) ** (1 / gamma)                     # isentropic, so the pulse is purely acoustic
solver.writable_field("RHO", memory="host")[:] = rho
solver.writable_field("RHOU_X", memory="host")[:] = 0.0
solver.writable_field("RHOE", memory="host")[:] = p / (gamma - 1)  # at rest: all internal energy
solver.commit_state()                                     # the run log records a state_set event
while solver.step():
    pass
```

```text
the right-going wave is at x = 0.707 m; at the speed of sound, 0.704 m
```

`memory="host"` makes this work on a GPU build too, through a copy; on a CPU
build it is the solver's own memory. The output written at setup holds the
input's initial state, and the run log names the fields set, so the run's
record says where it departed from its input. An initial state that is a
function of position is simpler as an [expression](expressions.md) in
`[initialize]`, and one from a file of another mesh as `type = "remap"`
([input reference](../input.md)).

## Notebooks

[`notebook.ipynb`](../../examples/api/notebook.ipynb) runs a shock tube in the
notebook's kernel and plots an x-t diagram of the pressure and the final
density, with nothing written to disk:

```sh
uv pip install matplotlib jupyterlab && jupyter lab examples/api/notebook.ipynb
```

- **One session per kernel.** Kokkos starts once per process: create the
  `Session` in the first cell, and restart the kernel to change its threads. Run
  as many solvers in it as you like, one after another.
- **Quiet solvers.** `solver.set_log(lambda message: None)` keeps the progress
  tables out of the cells' output; `check(log=...)` does the same for a check.
- **Fields are views.** `field()` is the solver's memory, valid until the next
  step: copy what you keep (`np.array(solver.field("P"))`), as the notebook does
  for each row of its diagram.
- **Order.** Cells are in the mesh's order, not along `x`: sort by
  `CENTROID` (or `GLOBAL_ID`) to plot a profile.

## Batch runs for a dataset

To run many cases at once, as for the training data of a surrogate model, run
each in a worker process with its own session: a process runs one session, and
its solvers one at a time. Start workers with `spawn`, so that none inherits
its parent's Kokkos, and give each run its own run log and report, so that runs
at once write different files ([`batch.py`](../../examples/api/batch.py)):

<!-- example: examples/api/batch.py#batch -->
```python
def start_worker():
    mallard.Session(["--kokkos-num-threads=1"])  # one session per worker process: Kokkos starts once per process


def simulate(i, ratio):
    case = (tube(p=f"x < 0.5 ? {ratio * 1e4} : 1e4", t_stop=(0.3, "ms"))
            .set(config.Output(run_log=f"runs/{i}.jsonl", report=f"runs/{i}.html")))  # files of its own
    solver = mallard.Solver(case.save(f"runs/{i}.toml"))  # and its input, to rerun any of them
    solver.set_log(lambda message: None)
    while solver.step():
        pass
    order = np.argsort(solver.field("GLOBAL_ID", memory="host"))  # the mesh's order, whatever the partition
    p = np.array(solver.field("P", memory="host"))[order]
    solver.finish()
    return p


if __name__ == "__main__":
    os.makedirs("runs", exist_ok=True)
    ratios = np.linspace(2.0, 30.0, 8)
    context = multiprocessing.get_context("spawn")       # a fresh process, without the parent's Kokkos
    with concurrent.futures.ProcessPoolExecutor(2, mp_context=context, initializer=start_worker) as pool:
        fields = list(pool.map(simulate, range(len(ratios)), ratios))
    np.savez("dataset.npz", ratio=ratios, p=np.stack(fields))
    print(f"dataset.npz: {len(fields)} runs of {fields[0].size} cells")
```

Each worker takes 1 thread here; give each `cores / workers`. Sorting by
`GLOBAL_ID` puts every field in the mesh's order, the same for every run, so
the fields stack into one array. On a cluster, a job array of such scripts, or
one MPI job with a communicator per group of ranks
([Python](python.md#running-cases)), scales the same pattern past one node.
