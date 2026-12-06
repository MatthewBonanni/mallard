# C++ API

Mallard is also a library: a C++ program can run a case itself, step by step,
instead of starting `mallard -i input.toml`. Use it to couple Mallard with
another code, to run your own control logic between steps (an optimization
loop, a controller acting on a probe), or to embed a solver in a larger
application. The run is the same run: the same setup, the same output files,
run log and restart files, and the same results bit for bit as `mallard -i` on
the same input.

<!-- example: examples/api/first_run.cpp#all -->
```cpp
#include <iostream>
#include <mallard/mallard.h>

int main(int argc, char ** argv) {
    mallard::Session session(argc, argv);  // MPI and Kokkos; takes --kokkos-num-threads=N out of argv
    mallard::Solver solver(mallard::Case::from_toml_file(argc > 1 ? argv[1] : "input.toml"));
    const int status = solver.run();  // setup, every step to the case's stop condition, the final output
    std::cout << solver.step_count() << " steps to t = " << solver.time() << " s\n";
    return status;
}
```

The [tutorial](#tutorial) goes from an install to a case built, run and read in
code, on one process and on several; the [API cookbook](api_cookbook.md) has
recipes for sweeps, coupling, external data, notebooks and batch runs. Every
class, function and member:
[C++ API reference](cpp_api_reference.md). Every program of this page is in
[`examples/api`](../../examples/api), which each build of Mallard compiles and
CI runs. The design: [The C++ library API](../design/cpp_api.md).

## Tutorial

One program, [`examples/api/tutorial.cpp`](../../examples/api/tutorial.cpp),
builds the [Sod shock tube](https://matthewbonanni.github.io/mallard/docs/examples/#sod) in code, checks it, runs it
with callbacks and reads its fields, then runs again on two processes. It
takes about a second. The [Python tutorial](python.md#tutorial-a-case-from-python)
is the same program in Python, and gives the same results.

### Installing Mallard

Build and install Mallard with MPI ([from source](../installation.md#from-source)
has the details and the options), here into `~/mallard`:

```sh
git clone --recursive https://github.com/MatthewBonanni/mallard.git
cmake -S mallard -B mallard/build -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_KOKKOS=OFF \
      -DKokkos_ENABLE_THREADS=ON -DMallard_ENABLE_MPI=ON
cmake --build mallard/build -j
cmake --install mallard/build --prefix ~/mallard
```

### A first run

In a new directory, copy [`first_run.cpp`](../../examples/api/first_run.cpp)
and [`tutorial.cpp`](../../examples/api/tutorial.cpp) from `examples/api`, and
write a `CMakeLists.txt` that finds the installed package
([Building against Mallard](#building-against-mallard)):

```cmake
cmake_minimum_required(VERSION 3.21)
project(tutorial LANGUAGES CXX)
find_package(Mallard REQUIRED COMPONENTS 2d)
add_executable(first_run first_run.cpp)
add_executable(tutorial tutorial.cpp)
target_link_libraries(first_run PRIVATE Mallard::mallard2d)
target_link_libraries(tutorial PRIVATE Mallard::mallard2d)
```

`first_run.cpp`, the program at the top of this page, runs an input file as
`mallard -i` does. Build both programs and run the first on the Sod case:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=~/mallard && cmake --build build
~/mallard/bin/mallard new sod sod && cd sod
../build/first_run input.toml --kokkos-num-threads=2
```

It prints the setup, the progress table and the summary of `mallard -i`, then
`... steps to t = 0.2 s`, and writes `solut/` and the run log `mallard.jsonl`,
the same files bit for bit as `mallard -i input.toml`.

### A case in code

`tutorial.cpp` writes the case itself. It starts with the headers and a helper
that reads an element of a field in either precision:

<!-- example: examples/api/tutorial.cpp#includes -->
```cpp
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <mallard/config.h>
#include <mallard/mallard.h>

namespace config = mallard::config;
using config::Expression;
using mallard::Quantity;

/** @brief Element (i, j) of a field in host memory, whatever the build's precision. */
double at(const mallard::Field & f, int64_t i, int64_t j = 0) {
    const int64_t k = i * f.strides[0] + (f.shape.size() > 1 ? j * f.strides[1] : 0);
    if (f.type == mallard::ScalarType::float32) return static_cast<double>(static_cast<const float *>(f.data)[k]);
    return static_cast<const double *>(f.data)[k];
}
```

A `Session` starts MPI and Kokkos for the whole program; `session.rank()`
lets the program print once, from rank 0:

<!-- example: examples/api/tutorial.cpp#session -->
```cpp
mallard::Session session(argc, argv);  // MPI and Kokkos; takes --kokkos-num-threads=N out of argv
const bool root = session.rank() == 0;  // print once, from rank 0
```

The case starts empty and gets each table from a
[typed config](#typed-configs): a setter per key, typed by the key (a
`Quantity` for a key with a unit, `config::Expression` for one that takes an
[expression](expressions.md) of `x`, `y`, `t`). The probe `tube` integrates the
density and takes the largest pressure over the domain at every step, as the
monitors `tube_INTEGRAL_RHO` and `tube_MAX_P`:

<!-- example: examples/api/tutorial.cpp#case -->
```cpp
mallard::Case shock_tube() {
    mallard::Case c = mallard::Case::from_toml("")
                          .set(config::Run().t_stop(Quantity(0.4, "ms")).cfl(0.8))
                          .set(config::Mesh().type("cartesian").Nx(64).Ny(4).Lx(Quantity(1.0, "m")).Ly(Quantity(62.5, "mm")))
                          .set(config::Physics().type("euler").gamma(1.4).p_ref(Quantity(1.0, "atm"))
                                   .T_ref(Quantity(288.15, "K")).rho_ref(1.225))
                          .set(config::Initialize().type("analytical").u({0.0, 0.0})
                                   .rho(Expression("x < 0.5 ? 1.0 : 0.125")).p(Expression("x < 0.5 ? 1e5 : 1e4")));
    const std::vector<std::string> zones = {"left", "right", "bottom", "top"};
    for (std::size_t i = 0; i < zones.size(); i++) c = c.set(config::Boundaries(i).name(zones[i]).type("symmetry"));
    return c.set(config::Probes(0).name("tube").region("domain").fields({"RHO", "P"}).reductions({"integral", "max"})
                     .interval(1).reductions_file("tube.csv"))
        .set(config::WriteData(0).prefix("solut/tube").format("vtu").fields({"RHO", "U_X", "P"})
                 .time_interval(Quantity(0.2, "ms")));
}
```

`case.toml()` is the TOML this writes, which the run records: `mallard -i` on
it reruns the run.

### Checking it

`check()` sets the case up without running it ([Checking a case](#checking-a-case)):
its errors, the time step and the cost, without writing a file.

<!-- example: examples/api/tutorial.cpp#check -->
```cpp
mallard::CheckOptions options;
options.log = [](const mallard::LogMessage &) {};  // the report only, without the setup's console output
const mallard::CheckReport report = c.check(options);
for (const mallard::CheckDiagnostic & d : report.diagnostics) {
    if (root) std::cout << d.code << ": " << d.message << "\n";
}
if (!report.ok) return 1;
if (root) std::cout << "dt " << report.time_step->dt << " s, " << report.cost->cells << " cells\n";
```

### Running it with callbacks

`on_step` runs after every step, here to keep the largest pressure;
`on_output` after each file written. `step()` returns `false` at `t_stop`:

<!-- example: examples/api/tutorial.cpp#run -->
```cpp
mallard::Solver solver(c);
solver.setup();
const double mass0 = solver.monitor("tube_INTEGRAL_RHO")->value;
double peak = 0.0;
solver.on_step([&peak](mallard::Solver & s) { peak = std::max(peak, s.monitor("tube_MAX_P")->value); });
solver.on_output([](const mallard::Output & o) {  // on rank 0, which writes the files
    std::cout << "wrote " << o.path << " at t = " << o.time << " s\n";
});
while (solver.step()) {
}
```

### Reading fields

At the end of the run, `field()` gives each field on this rank's cells, in host
memory here; monitors hold the values over every rank:

<!-- example: examples/api/tutorial.cpp#fields -->
```cpp
const mallard::Field rho = solver.field("RHO", mallard::Memory::host);  // this rank's cells
const mallard::Field centroid = solver.field("CENTROID", mallard::Memory::host);
const mallard::Field volume = solver.field("VOLUME", mallard::Memory::host);  // cell areas in 2D, m^2
double x_min = at(centroid, 0, 0), x_max = x_min, local_mass = 0.0;
for (int64_t i = 0; i < rho.shape[0]; i++) {
    x_min = std::min(x_min, at(centroid, i, 0));
    x_max = std::max(x_max, at(centroid, i, 0));
    local_mass += at(rho, i) * at(volume, i);
}
const double mass = solver.monitor("tube_INTEGRAL_RHO")->value;  // a monitor: over every rank's cells
if (root) {
    std::cout << solver.step_count() << " steps to t = " << solver.time() << " s; largest pressure " << peak
              << " Pa\n"
              << "mass " << mass << " kg/m, changed by " << std::abs(mass - mass0) / mass0 << "\n"
              << "rank 0 of " << session.size() << " ranks holds " << rho.shape[0] << " cells, from x = "
              << x_min << " to " << x_max << " m, and " << 100.0 * local_mass / mass << "% of the mass\n";
}
```

`finish()` writes the final output and the summary, and returns the exit status
`mallard -i` would:

<!-- example: examples/api/tutorial.cpp#finish -->
```cpp
return solver.finish();
```

```sh
cd .. && mkdir run && cd run && ../build/tutorial --kokkos-num-threads=2
```

prints, between the solver's own output,

```text
dt 1.67038e-05 s, 256 cells
wrote solut/tube_000000.vtu at t = 0 s
35 steps to t = 0.0004 s; largest pressure 100319 Pa
mass 0.0351562 kg/m, changed by 0
rank 0 of 1 ranks holds 256 cells, from x = 0.0078125 to 0.992188 m, and 100% of the mass
wrote solut/tube_000001.vtu at t = 0.0002 s
wrote solut/tube_000002.vtu at t = 0.0004 s
```

and writes `solut/tube.pvd` for ParaView. The mass is conserved to round-off.

### On several processes

The same program runs under MPI, unchanged: every rank runs the same calls,
holds its share of the cells, and only rank 0 prints.

```sh
mpirun -n 2 ../build/tutorial --kokkos-num-threads=1
```

```text
35 steps to t = 0.0004 s; largest pressure 100319 Pa
mass 0.0351562 kg/m, changed by 0
rank 0 of 2 ranks holds 128 cells, from x = 0.0078125 to 0.492188 m, and 80.0944% of the mass
```

The steps and monitors are those of one process; rank 0 holds the dense left
half of the tube. [MPI](#mpi) has the rest: what runs on which rank, and a
program that runs Mallard on some of its processes only.

## Building against Mallard

`cmake --install` installs the library (`lib/libmallard2d`, or `libmallard3d`
from a 3D build), the header `include/mallard/mallard.h` and a CMake package.
Install both dimensions into one prefix if you need both. In your project:

```cmake
find_package(Mallard REQUIRED COMPONENTS 2d)
target_link_libraries(my_program PRIVATE Mallard::mallard2d)
```

and configure with `-DCMAKE_PREFIX_PATH=<Mallard's install prefix>`. The
library carries Kokkos, MPI and the rest inside it: your program needs only a
C++17 compiler, not Kokkos or MPI. The header is the same for both
dimensions; `mallard::dimension()` says which one a program linked. A build
with `-DMallard_ENABLE_LIBRARY=OFF` leaves the library out.

## Running a case

- **`mallard::Session`** initializes MPI and Kokkos, and finalizes them when it
  ends; create one at the start of `main` and keep it for the whole program.
  It takes the program's options (`--kokkos-num-threads=N`,
  `--kokkos-device-id=N`) as `mallard` does, and leaves the others in `argv`.
  If your program initializes Kokkos or MPI itself, the session uses them as
  they are. Kokkos initializes once per process: run a second set of cases in
  the same `Session`, not a new one.
- **`mallard::Case`** is the input: `Case::from_toml_file("input.toml")`, or
  `Case::from_toml(text)` for an input your program writes. The input is the
  run's record: the run log and every output file record its exact text, so
  `mallard -i` on it reruns the run. Paths inside it are relative to the
  working directory, as for `mallard -i`.
- **`mallard::Solver`** runs it:

| Call | What it does |
|---|---|
| `setup()` | The setup of `mallard -i`: mesh, physics, numerics, output, the initial state, then the start of the run (its first output and progress row). The other calls do it first if you do not |
| `step()` | One step. Returns `false` once the case's stop condition (`[run]` `n_steps` or `t_stop`, a [trigger](running.md#triggers), a [stop request](running.md)) is reached |
| `step(n)` | `n` steps, as `n` calls of `step()` take them but queued on the GPU ahead of the host; returns as `step()` does, stopping early at the stop condition |
| `advance_to(t)` | Steps until the time is `t`, the last step landing exactly on it as on `t_stop`; returns as `step()` does |
| `finish()` | Ends the run: the final output, the summary and the run log's end record; returns the exit status `mallard -i` would. Before the stop condition, the run ends as stopped by the program (`outcome = "stopped"`, `cause = "caller"`) |
| `run()` | The whole run of `mallard -i`: steps to the stop condition, then `finish()` |
| `time()`, `step_count()`, `finished()` | Where the run is |
| `monitors()`, `monitor(name)` | The latest value of every `[integrals]` column, `[[forces]]` component and `[[probes]]` value, by the name [triggers](running.md#triggers) give it (`integrals_KINETIC_ENERGY`, `forces_cylinder_F_X_PRESSURE`, `wake_MEAN_P`), with its unit and the step it was written at |

The case still needs a stop condition (`n_steps` or `t_stop`), which ends the
run whatever the program asks; set it to the longest run you want.
`advance_to` adds landing times, so a run stepped with it takes different steps
from one with only `t_stop`, as an output time does; `step()` alone takes
exactly the steps of `mallard -i`.

## Building a case in code

`case.set(key, value)` returns the case with one key set: its TOML text with
that key's line changed, or the key added after its table's last key (a new
table, with its keys, at the end). The rest of the text stays as it was, so
`toml()` is still the whole input, which the run records and `mallard -i`
reruns bit for bit. Keys are paths of bare keys, an element of an array of
tables by its index; values are booleans, integers, floats (written so they
read back exactly), strings and arrays of them (`{0.5, 0.5}`, a
`std::vector`), or `mallard::Value::toml("...")` for any other TOML value. Keys
are checked when the run is set up, as a file's are: a misspelled key is an
error. `case.save(path)` writes the text to a file and returns the case of that
file, for runs that should build from the input on disk.

<!-- example: examples/api/guide.cpp#sweep -->
```cpp
for (const std::string cfl : {"0.3", "0.5", "0.7"}) {
    const std::string dir = "cfl_" + cfl;
    std::filesystem::create_directories(dir);
    const mallard::Case c = base.set("run.cfl", std::stod(cfl))
                                .set("write_data[0].prefix", dir + "/flow")
                                .set("output.run_log", dir + "/mallard.jsonl");
    mallard::Solver solver(c.save(dir + "/input.toml"));
    solver.run();
}
```

A key the line cannot hold alone (a dotted key, a key of an inline table, a
value written over several lines) has the whole text reformatted, comments
kept. An index equal to its array's length appends an element: `probes[2]` of a
case with two probes adds a `[[probes]]` table at the end.

### Typed configs

`mallard/config.h` has a class per table of the input, generated from the key
catalog (the keys setup reads, `docs/input-keys/`), with a setter per key, typed
and documented as [the input reference](../input.md) documents the key.
`case.set(table)` sets every key the table holds, in order, through
`case.set(key, value)`: a typed config writes TOML, which setup then reads and
checks as a file's, so the run still builds from the TOML and records it.

<!-- example: examples/api/guide.cpp#typed -->
```cpp
const mallard::Case c = mallard::Case::from_toml(input)
    .set(config::Run().cfl(0.5).t_stop(mallard::Quantity(0.2, "ms")))
    .set(config::Numerics().face_reconstruction(config::NumericsFaceReconstruction().type("TENO").order(5)))
    .set(config::Probes(1).name("wall").fields({"P"}).point({0.95, 0.03}).file("wall.csv"));
```

- **Classes.** A table's class is its path in CamelCase: `[run]` is
  `config::Run`, `[numerics.face_reconstruction]` is
  `config::NumericsFaceReconstruction`. An element of an array of tables takes
  its index (`config::Probes(1)`, `config::WriteData(0)`; the array's length
  appends one). A table inside an array of tables is set through its
  parent's setter (`config::Probes(0).region(...)`), an array of tables
  inside one through a `std::vector` of its elements.
- **Regions.** Every [region](../input.md#regions) is a `config::Region`,
  wherever it is (a `region` key, the parts `a`, `b`, `of` and `regions` of a
  boolean, `[check] regions`), with a setter for every key any region type
  takes; setup checks that the keys fit the type. `config::Regions("jet")` is
  a Region in `[regions]`, and a region key also takes a region's name:
  `config::Probes(0).region(config::Region().type("difference").a("jet").b(config::Region().type("sphere").center({0.5, 0.5}).radius(0.1)))`.
- **Values.** Setters take `bool`, `std::int64_t`, `double` or
  `std::string_view` as the key's type is; a key with a physical dimension
  takes a `mallard::Quantity`: a plain number in SI units (or the unit the key
  documents), or `Quantity(5.0, "mm")`, written `"5 mm"` and converted by setup
  ([units](input_files.md#units)). Keys without one type (expressions,
  arrays, a region's name or inline table) take a `mallard::Value`; a species
  table (`X`, `Y`) takes each species and its value (`.X("O2", 0.21)`).
- **Expressions.** A key that takes an [expression](expressions.md) (the key
  catalog marks it) also takes a `config::Expression`, in SI units:
  `config::Initialize().p(config::Expression("x < 0.5 ? 1e5 : 1e4"))`, and an
  array of them, one per component. Its constructor is explicit, so a plain
  string is still no `Quantity`, and a key that takes no expression has no such
  setter: both are compile errors.
- **Coverage.** The catalog has the keys some input of the repository sets up
  (its examples, tutorials, and inputs written for the catalog), and so the
  setters: a key without one can still be set with `Value::toml("{...}")` on
  the parent's setter, or with `case.set(key, value)`.
  `tools/dev/input_config.py` regenerates the header from the catalog, and CI
  fails when it is out of date.

## Checking a case

`case.check()` is [`mallard check`](input_files.md#checking-an-input) on the
case, as a `mallard::CheckReport`: the setup without the run (no files are
written), then `status` (`"ok"`, `"warning"`, `"error"`), `ok`,
`diagnostics` (each with its `level`, `code`, `message` and `docs`),
`unused_keys` (each `key`, `line` and `suggestion`), `boundaries`,
`time_step`, `resolution` (the estimates of y+, cells per flame thickness,
...), `memory` and `cost`, the `resolved` input (every key explicit) and its
`keys`, and the whole report as `mallard check` prints it (`text`) and as
`mallard check --format json` writes it (`json`). An invalid input gives a
report of its errors, not an exception. `CheckOptions` takes `mallard check`'s
`ranks`, `throughput`, `steps` and `memory`, and a `log` sink for the setup's
console output. It needs a `Session`, and is collective under MPI.

`keys` is the resolved input as a `mallard::InputKey` per key setup read
(and per table), in order: its `path` (`boundaries[0].p`), `catalog_path`
(`boundaries.p`, as the key catalog and the typed configs name it), `value`
(TOML text, in the key's plain units, `1e5` for `"1 bar"`), whether the input
`set` it or `value` is its default, and its record in the key catalog: `type`,
`dimension`, `unit` (of a plain number), `required`, `default_value` and the
accepted `values`. This is what an editor of the input shows beside each key:
what setup read for this case, exactly.

<!-- example: examples/api/guide.cpp#check -->
```cpp
const mallard::CheckReport r = c.check();
for (const mallard::CheckUnusedKey & k : r.unused_keys) std::cerr << k.key << ": did you mean " << k.suggestion << "\n";
if (r.ok && root) std::cout << "dt " << r.time_step->dt << " s, " << r.cost->wall_per_time << " wall s per s\n";
for (const mallard::InputKey & k : r.keys) {
    if (root && !k.set && !k.type.empty()) std::cout << k.path << " = " << k.value << " " << k.unit << " (default)\n";
}
```

## Fields

Between steps, `field(name)` gives a view of a field on the rank's owned
cells, in the solver's memory: on a GPU it points to device memory, without a
copy, so a CUDA or HIP code reads it in place; `field(name, mallard::Memory::host)`
gives it in host memory (the solver's own on a CPU build, a copy on a GPU one).
A `mallard::Field` describes the array as DLPack and `__cuda_array_interface__`
do: `data`, `type` (`float64`, or `float32` in a single-precision build),
`device` (`host`, `cuda`, `hip`, `sycl`) and `device_id`, `shape` and
`strides` (in elements), and the field's `unit`.

| Name | Shape | What |
|---|---|---|
| `RHO`, `RHOU_X`, ..., `RHOE` | cells | Conservative variables: the state |
| `RHOY_<species>` | cells | Partial densities of a mixture's species: the state too |
| `U_X`, ..., `P`, `T`, `H` | cells | Primitive variables, computed from the state when asked for |
| `conservatives`, `species`, `primitives` | cells x variables | The blocks the variables above are columns of |
| `MEAN_<field>`, `COV_<a>_<b>` | cells | The [statistics](statistics.md) averages so far |
| `CENTROID`, `VOLUME`, `GLOBAL_ID` | cells (x dimensions) | Cell centroids, volumes (areas in 2D) and global ids (the order of the output files) |

`field_names()` lists those of the case. A view stays valid until the next
call that steps or ends the run. The state is that at the end of the last
step; in a reacting run, with the chemistry's pending half step applied, as in
the output files.

To set the state, take `writable_field(name)` of a conservative variable,
partial density or block, write it, and call `commit_state()` (the next step
commits it if you do not). The next step starts from that state as from a
restart: primitives, halo cells and the time step are computed from it, and the
run log records an event `state_set` naming the fields set, so the record of
the run says where it departed from its input. Time and step count are not
part of the state, and the output written at setup (the start's snapshot) holds
the initial state of the input.

<!-- example: examples/api/guide.cpp#state -->
```cpp
solver.setup();  // the initial state, set by the input
mallard::Field rho = solver.writable_field("RHO", mallard::Memory::host);
if (rho.type == mallard::ScalarType::float64) {  // a double-precision build
    auto * values = static_cast<double *>(rho.data);
    for (int64_t i = 0; i < rho.shape[0]; i++) values[i * rho.strides[0]] *= 1.01;
}
solver.commit_state();
```

## Callbacks

`on_step(f)` calls `f(solver)` after every step, `on_stage(f)` calls
`f(solver, stage)` at each stage of the time integrator, before the stage's
right-hand side is evaluated (`stage.step`, `stage.index` from 0, and
`stage.time`, `t_n + c_i dt`). Both return an id for `remove_callback(id)`.
A per-step callback may read fields and monitors and set the state; a per-stage
callback reads the stage's state through `field()` (conservative variables,
partial densities and the geometry). Neither may step or end the run.

Callbacks cost nothing while none is registered. With a per-step callback, the
GPU takes steps one at a time instead of queuing them ahead of the host (still
as captured CUDA graphs), as with a trigger the host evaluates; with a
per-stage callback, steps run kernel by kernel on the host side, so register
one only for the steps that need it. Neither changes the results: a run with
callbacks that only read takes the steps of `mallard -i` bit for bit.

<!-- example: examples/api/guide.cpp#callbacks -->
```cpp
solver.on_step([root](mallard::Solver & s) {
    if (auto p = s.monitor("tube_MAX_P"); p && p->value > 1.2e5 && root) std::cout << "high pressure at " << s.time() << "\n";
});
```

### Progress, output and the run log

`on_progress(f)` calls `f(progress)` with each row of the progress table: the
run log's progress record (`step`, `time`, `dt`, `cfl`, `fraction` of the run
done, `wall`, `wall_per_step`, `cells_per_second`, `eta`, the row's
`diagnostics` such as `min_rho` and `max_mach`, the files `written` since the
last row) and its `json`. `on_output(f)` calls `f(output)` with each file or
series completely written (`kind`, `path`, `reason`, `writer`, the `files` with
their sizes, `json`), and `on_record(f)` calls `f(record)` with every record of
the [run log](output.md#run-record-mallardjsonl) as it is written (`type`, `json`), whether or
not the case writes a run log file. These run where the host acts anyway, so
they keep the GPU's step queue and CUDA graphs; they get their record only and
may not call the solver. Progress rows come every `[output] check_interval`
steps and at the start and end of the run.

<!-- example: examples/api/guide.cpp#progress -->
```cpp
solver.on_progress([root](const mallard::Progress & p) {
    if (root) std::cout << p.step << " " << p.fraction << "\n";
});
solver.on_output([](const mallard::Output & o) { std::cout << "wrote " << o.path << "\n"; });
```

## Console output

`set_log(sink)` sends what the solver prints (the setup, the progress table,
the summary, warnings and errors) to `sink` instead of stdout and stderr: each
line, and each warning and error with its diagnostic code, as a
`mallard::LogMessage` (`level`, `code`, `text`), without color. A sink that
does nothing silences the solver; an empty one (the default) prints again. The
run log and output files are the same either way.

<!-- example: examples/api/guide.cpp#log -->
```cpp
std::ofstream log("solver.log");
solver.set_log([&](const mallard::LogMessage & m) { log << m.text << "\n"; });
```

## Statistics

`statistics()` gives the [statistics](statistics.md) means' averaging so far:
`samples`, the window from `start` to `end`, and the closed `batches` of their
confidence intervals; the averages themselves are the fields `MEAN_<field>`
and `COV_<a>_<b>`. The latest integrals and probe values are the
[monitors](#running-a-case).

## Errors

Every failure throws `mallard::Error`: `what()` is the message `mallard`
prints, with the fix, and `code()` its [diagnostic code](running.md#warnings-and-errors)
(`E-INPUT`, `E-KEY-UNUSED`, `E-DIVERGED`, ...). An input is checked as its file
would be, so a misspelled or unused key is an error, with suggestions.

<!-- example: examples/api/guide.cpp#errors -->
```cpp
try {
    mallard::Solver misspelled(c.set("run.cfll", 0.5));
    misspelled.setup();
} catch (const mallard::Error & e) {
    std::cerr << "error " << e.code() << ": " << e.what() << "\n";
}
```

## MPI

Build Mallard with `-DMallard_ENABLE_MPI=ON` and start the program with
`mpirun` as you would `mallard`. Every call of `Solver` is collective: make it on
every rank. `monitors()` gives the same values on every rank; fields hold each
rank's owned cells, which `GLOBAL_ID` places in the whole mesh. Callbacks run on
every rank, but `on_output` and `on_record` run on rank 0, which writes the run
log and knows every file. Rank 0 prints the console output, and every rank its
errors, to its sink. `session.rank()` and `session.size()` give the process's
rank among those the solvers run on and their number (0 and 1 without MPI), so
a program prints its own lines once, from rank 0, without calling MPI itself.

To run on some of the processes only, for instance beside another code, initialize
MPI in your program and give the session a communicator:
`mallard::Session session(argc, argv, &comm);` with `comm` an `MPI_Comm`. The
solvers then communicate on a copy of it, never on `MPI_COMM_WORLD`, and every
process of it creates the session and runs the same cases.

## Compatibility

Until Mallard 1.0, the API may change in any minor release, and the ABI is
guaranteed only within a patch release: rebuild your program for each release.

- **Versions.** `MALLARD_API_VERSION` in the header and `mallard::api_version()`
  give the version of the API; Python's `mallard.__version__` is Mallard's.
  `find_package(Mallard 0.12)` accepts only an install of that minor version.
  Build against the same C++ standard library as the library.
- **What may change.** Every class, function and member of `include/mallard/`
  and every public name of the Python package (the
  [C++](cpp_api_reference.md) and [Python](python_api.md) references list
  them). `src/` is internal. The typed configs follow the key catalog: a key
  renamed in the input is renamed in its setter.
- **What carries over.** The input is the record of a run, and inputs of earlier
  releases keep running: a renamed key is still read, with a warning, for at
  least one minor release, and `mallard input upgrade` rewrites it
  ([Inputs from older releases](input_files.md#inputs-from-older-releases)). A
  case built in code writes that same TOML.
- **How a change is announced.** The [changelog](../../CHANGELOG.md) lists every
  change of the API under `changed`, `deprecated` or `removed`, in bold, with
  what to write instead. Where practical, a renamed or removed name stays for
  one minor release, marked deprecated in the changelog and in its reference
  entry, before it goes.

From 1.0, the API is stable within a major version, with deprecations announced
one minor release ahead ([design](../design/cpp_api.md#abi-and-stability-policy)).
