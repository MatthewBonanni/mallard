# C++ API reference

Every public symbol of the C++ API, the headers of `include/mallard/`, with its
declaration and its comment from the header. How to build against the library
and what each part is for: [C++ API](cpp_api.md).

```cpp
#include <mallard/mallard.h>   // Session, Case, Solver and the structs they return
#include <mallard/config.h>    // typed configs: mallard::config::Run, ...
```

This page is generated from the headers by `tools/docs/cpp_api.py`, which
fails when a public symbol has no comment; `--check`, in
`tools/dev/precheck.sh` and the first job of CI, fails when the page is out of
date, so a symbol cannot be added, changed or removed without this page
following.

<!-- BEGIN GENERATED reference -->

## `mallard/mallard.h`

### `MALLARD_API_VERSION`

```cpp
#define MALLARD_API_VERSION 1
```

Version of this API: a program built against one version runs only with a library of the same.

### `MALLARD_VISIBLE`

```cpp
#define MALLARD_VISIBLE __attribute__((visibility("default")))
```

Types the library and a program both use across their boundary (exceptions) keep one identity.

### `mallard::api_version`

```cpp
int api_version();
```

MALLARD_API_VERSION of the library linked.

### `mallard::version`

```cpp
std::string version();
```

Mallard's version ("0.12.0").

### `mallard::dimension`

```cpp
int dimension();
```

Spatial dimension of the library linked: 2 (Mallard::mallard2d) or 3 (Mallard::mallard3d).

### `mallard::Error`

```cpp
class Error : public std::runtime_error;
```

What every function of the API throws on failure: an input error, a diverged run, a missing file. what() is the message the executable prints, which says how to fix it.

#### `mallard::Error::Error`

```cpp
Error(std::string code, const std::string & message);
```

An error with its diagnostic code and message.

#### `mallard::Error::code`

```cpp
const std::string & code() const;
```

The diagnostic code `mallard` reports with the message: "E-INPUT", "E-DIVERGED", ...

### `mallard::Session`

```cpp
class Session;
```

MPI and Kokkos for the process: initializes what is not yet initialized, and finalizes on destruction only what it initialized. Create one before any Solver and keep it until the last Solver is gone. Kokkos initializes once per process: a second Session after the first ended throws.

#### `mallard::Session::Session`

```cpp
Session();
Session(int & argc, char **& argv);
Session(int & argc, char **& argv, const void * mpi_comm);
```

- `Session()`: Without command-line options: Kokkos' defaults and its environment variables.

- `Session(int & argc, char **& argv)`: With the program's options, as `mallard` takes them (`--kokkos-num-threads=N`, `--kokkos-device-id=N`); MPI and Kokkos remove the ones they consume.

- `Session(int & argc, char **& argv, const void * mpi_comm)`: Solvers run on the processes of an MPI communicator instead of MPI_COMM_WORLD (on a copy of it, so their messages never match yours): `mpi_comm` points to an `MPI_Comm` (`&comm`) of an MPI the program initialized. Every process of the communicator creates the Session and runs the same cases. Throws Error if the library is built without MPI or MPI is not initialized.

#### `mallard::Session::rank`

```cpp
int rank() const;
```

This process's rank among the processes the solvers run on (MPI_COMM_WORLD, or the communicator given): from 0 to size() - 1, so that a program prints once, from rank 0. 0 without MPI.

#### `mallard::Session::size`

```cpp
int size() const;
```

The number of processes the solvers run on; 1 without MPI.

### `mallard::Quantity`

```cpp
class Quantity;
```

A dimensional value for a typed config's setter (config.h): a plain number is in SI units (or the unit the key documents, as for the input), or a value with its unit, as the input writes it: `Quantity(5.0, "mm")` is `"5 mm"`, converted by setup, which checks the unit's dimension.

#### `mallard::Quantity::Quantity`

```cpp
Quantity(double value);
Quantity(double value, std::string unit);
```

- `Quantity(double value)`: A plain number: SI units, or the unit the key documents.

- `Quantity(double value, std::string unit)`: A value with its unit, written "value unit" for setup to convert.

#### `mallard::Quantity::value`

```cpp
double value() const;
```

The number, in unit().

#### `mallard::Quantity::unit`

```cpp
const std::string & unit() const;
```

The unit ("mm", "atm", "m/s"), or empty for a plain number.

### `mallard::Value`

```cpp
class Value;
```

A TOML value for Case::set: a bool, an integer, a float, a string, or an array of values (`{1.0, 2.0}`, a `std::vector`). Value::toml takes any other TOML value as written (an inline table, a date).

#### `mallard::Value::Value`

```cpp
Value(bool b);
Value(int i);
Value(long i);
Value(long long i);
Value(unsigned i);
Value(unsigned long i);
Value(unsigned long long i);
Value(double x);
Value(const char * s);
Value(const std::string & s);
Value(std::string_view s);
Value(std::initializer_list<Value> items);
Value(const Quantity & q);
template <typename T> Value(const std::vector<T> & items);
```

- `Value(double x)`: As written, it reads back as exactly this double.

- `Value(const Quantity & q)`: A number, or a string of the number and its unit ("5 mm").

#### `mallard::Value::toml`

```cpp
static Value toml(std::string text);
```

A TOML value as written: `Value::toml("{type = \"box\", size = [1.0, 2.0]}")`, checked by set.

#### `mallard::Value::text`

```cpp
const std::string & text() const;
```

The value's TOML text.

### `mallard::config::Table`

```cpp
class Table;
```

The keys of one table of the input and their values, in the order set: the base of the typed configs (mallard/config.h, generated from the key catalog), which Case::set writes into the case's TOML.

#### `mallard::config::Table::path`

```cpp
const std::string & path() const;
```

The table's key path in the input ("run", "numerics.face_reconstruction", "probes[0]"); empty for a table that only its parent's setter takes (inside an array of tables or a named table).

#### `mallard::config::Table::entries`

```cpp
const std::vector<std::pair<std::string, Value>> & entries() const;
```

The keys set, relative to path(), with their values, in order.

### `mallard::config::Expression`

```cpp
class Expression;
```

An expression, for the typed setter of a key that takes one (the key catalog marks them): text in the variables the key documents (x, y, z; t, ... for some keys), in SI units, as the input writes it: `config::Initialize().p(config::Expression("x < 0.5 ? 1e5 : 1e4"))`. Explicit, so that a plain string is still no Quantity: a key that takes no expression has no setter that takes one.

#### `mallard::config::Expression::Expression`

```cpp
explicit Expression(std::string text);
```

The expression's text, checked by setup as the input's.

#### `mallard::config::Expression::text`

```cpp
const std::string & text() const;
```

The text.

### `mallard::Case`

```cpp
class Case;
```

A case: the TOML input of a run. The input is the run's record: Solver runs exactly this text, and the run's provenance (run log, output files) records it, so `mallard -i` on it reruns the run bit for bit. Paths in the input are relative to the working directory, as for `mallard -i`.

#### `mallard::Case::from_toml_file`

```cpp
static Case from_toml_file(const std::string & path);
```

The case of an input file, read now. Throws Error if it cannot be read or is not valid TOML.

#### `mallard::Case::from_toml`

```cpp
static Case from_toml(const std::string & text, const std::string & name = "input.toml");
```

The case of a TOML text. Throws Error if it is not valid TOML.

- `name`: What error messages call the input.

#### `mallard::Case::toml`

```cpp
const std::string & toml() const;
```

The TOML text, exactly as read: write it to a file to rerun the case with `mallard -i`.

#### `mallard::Case::set`

```cpp
Case set(std::string_view key, const Value & value) const;
Case set(const config::Table & table) const;
```

- `Case set(std::string_view key, const Value & value) const`: This case with one key set, a new case (cases are values): its TOML text with that key's line changed, or added after its table's last key (a new table at the end), so toml() stays the run's whole record. `key` is a path of bare keys, an element of an array of tables by its index: "run.n_steps", "numerics.face_reconstruction.type", "probes[0].interval"; an index equal to the array's length appends an element ("probes[2]" of two probes, "probes[0]" of none). The text is reformatted (comments kept) only where the key's line cannot change alone (a dotted key, a key of an inline table, a value over several lines). Keys are checked by setup, as a file's are. Throws Error for a malformed key or value, or one whose table is not a table of the case.

- `Case set(const config::Table & table) const`: This case with every key of a typed config set, in order, as set(key, value) sets each: `c.set(config::Run().dt(Quantity(1.0, "us")).n_steps(100))`. Throws Error for a table without a path (set it through its parent's setter).

#### `mallard::Case::save`

```cpp
Case save(const std::string & path) const;
```

Writes toml() to `path` and returns the case of that file, which a run then builds from (the file on disk is the run's input, as for `mallard -i path`).

#### `mallard::Case::check`

```cpp
CheckReport check() const;
CheckReport check(const CheckOptions & options) const;
```

- `CheckReport check() const`: `mallard check` on the case, as structs: its setup without the run (no files written), then the diagnostics, unused keys, time step, resolution, memory and cost estimates. An invalid input gives a report of its errors, not an exception. Needs a Session; collective under MPI.

#### `mallard::Case::path`

```cpp
const std::string & path() const;
```

The input file of from_toml_file, else empty.

#### `mallard::Case::dimension`

```cpp
int dimension() const;
```

The case's dimension, 2 or 3, as `mallard` tells which solver runs it: from its generated mesh or its mesh file's header. Throws Error if neither tells it (the mesh file is missing).

### `mallard::Monitor`

```cpp
struct Monitor;
```

The latest value of a monitored quantity: an [integrals] column, a [[forces]] component or a [[probes]] value, under the name triggers give it (docs/guide/running.md#triggers).

| Member | Declaration | Description |
|---|---|---|
| `name` | `std::string name` | "integrals_KINETIC_ENERGY", "forces_cylinder_F_X_PRESSURE", a probe's value name |
| `unit` | `std::string unit` | UDUNITS ("kg m-3", "1" if dimensionless or nondimensional) |
| `value` | `double value` | NaN before the first write |
| `step` | `std::optional<uint64_t> step` | step of the latest write, none before it |

### `mallard::ScalarType`

```cpp
enum class ScalarType : uint8_t;
```

The type of a Field's elements.

| Value | Description |
|---|---|
| `float32` | a single-precision build's state (Mallard_USE_DOUBLE=OFF) |
| `float64` | a double-precision build's state (the default) |
| `uint64` | GLOBAL_ID |

### `mallard::Device`

```cpp
enum class Device : uint8_t;
```

The memory a Field's data is in: the host's, or a device's (accessible only from its kernels).

| Value | Description |
|---|---|
| `host` | host memory |
| `cuda` | an NVIDIA GPU's memory (a CUDA build) |
| `hip` | an AMD GPU's memory (a HIP build) |
| `sycl` | a SYCL device's memory (a SYCL build) |

### `mallard::Memory`

```cpp
enum class Memory : uint8_t;
```

Which copy of a field Solver::field gives.

| Value | Description |
|---|---|
| `solver` | the solver's own memory, without a copy: on the device in GPU builds |
| `host` | host memory: the solver's own in CPU builds, else a copy (written back by commit_state) |

### `mallard::Field`

```cpp
struct Field;
```

A view of one rank's owned cells of a field, in the solver's memory or a host copy: DLPack's and `__cuda_array_interface__`'s description of an array. Element (i, j) is at `data + i * strides[0] + j * strides[1]` elements. A view is valid until the next call of the Solver that steps or ends the run (step, advance_to, finish, run).

| Member | Declaration | Description |
|---|---|---|
| `name` | `std::string name` | "RHO", "conservatives", "MEAN_P", ... |
| `unit` | `std::string unit` | UDUNITS ("kg m-3"); "1" if dimensionless or nondimensional; empty for a block |
| `data` | `void * data = nullptr` | first element |
| `type` | `ScalarType type = ScalarType::float64` | the elements' type |
| `device` | `Device device = Device::host` | the memory data is in |
| `device_id` | `int device_id = 0` | the device's ordinal (CUDA, HIP), 0 on the host |
| `shape` | `std::vector<int64_t> shape` | {cells} for a variable, {cells, components} for a block or a vector |
| `strides` | `std::vector<int64_t> strides` | in elements, per dimension |
| `writable` | `bool writable = false` | writes reach the state at the next commit_state |

#### `mallard::Field::size`

```cpp
int64_t size() const;
```

The number of elements.

### `mallard::Stage`

```cpp
struct Stage;
```

The stage of a step a per-stage callback runs at: the solver evaluates dU/dt of the stage's state next.

| Member | Declaration | Description |
|---|---|---|
| `step` | `uint64_t step` | the step being taken, from step_count() to step_count() + 1 |
| `index` | `int index` | 0 for the first stage of the time integrator; the stages of a rejected step count again |
| `time` | `double time` | the stage's time t_n + c_i dt (s) |

### `mallard::Statistics`

```cpp
struct Statistics;
```

The [statistics] means' averaging, as the output files' attributes give it.

| Member | Declaration | Description |
|---|---|---|
| `samples` | `uint64_t samples = 0` | samples averaged so far |
| `start` | `double start` | start of the averaging window (s); NaN before the first sample |
| `end` | `double end` | the last sample's time (s); NaN before it |
| `batches` | `uint64_t batches = 0` | closed batches of the confidence intervals ([statistics] batch) |

### `mallard::Progress`

```cpp
struct Progress;
```

A progress row: the run log's progress record (docs/guide/output.md#run-record-mallardjsonl), as the progress table prints it every [output] check_interval steps and at the start and end of the run.

| Member | Declaration | Description |
|---|---|---|
| `step` | `uint64_t step = 0` | steps taken |
| `time` | `double time = 0.0` | s |
| `dt` | `double dt = 0.0` | s |
| `cfl` | `double cfl = 0.0` | dt over the stable time step at CFL 1 |
| `fraction` | `double fraction = 0.0` | of the run done, by the first stop condition to be reached |
| `wall` | `double wall = 0.0` | s since the solver started |
| `wall_per_step` | `std::optional<double> wall_per_step` | s of time stepping per step since the last row |
| `cells_per_second` | `std::optional<double> cells_per_second` | likewise |
| `eta` | `std::optional<double> eta` | s to the stop condition |
| `cells` | `uint64_t cells = 0` | of the whole mesh |
| `ranks` | `int ranks = 1` | MPI ranks of the run |
| `diagnostics` | `std::vector<std::pair<std::string, double>> diagnostics` | the row's columns: min_rho, min_p, max_mach, ... |
| `written` | `std::string written` | the files written since the last row: "16 vtu, 1 restart" |
| `json` | `std::string json` | the run log's progress record, one line of JSON |

### `mallard::OutputFile`

```cpp
struct OutputFile;
```

One file of an Output, with its size.

| Member | Declaration | Description |
|---|---|---|
| `path` | `std::string path` | the file |
| `bytes` | `uint64_t bytes = 0` | its size |

### `mallard::Output`

```cpp
struct Output;
```

Output completely written: the run log's output record (a snapshot, a restart file, a probe's snapshot).

| Member | Declaration | Description |
|---|---|---|
| `step` | `uint64_t step = 0` | the step it holds |
| `time` | `double time = 0.0` | s |
| `kind` | `std::string kind` | "vtu", "vtkhdf", "restart", "spectra", ... |
| `path` | `std::string path` | the file, or the series' index |
| `reason` | `std::string reason` | "interval", "start", "end", "trigger", ... |
| `writer` | `std::string writer` | the [[write_data]] prefix or the probe's file that wrote it |
| `files` | `std::vector<OutputFile> files` | every file written |
| `json` | `std::string json` | the run log's output record, one line of JSON |

### `mallard::Record`

```cpp
struct Record;
```

A record of the run log as written: start, progress, output, event, ... (docs/guide/output.md).

| Member | Declaration | Description |
|---|---|---|
| `type` | `std::string type` | the record's "type" |
| `json` | `std::string json` | the record, one line of JSON |

### `mallard::LogLevel`

```cpp
enum class LogLevel : uint8_t;
```

What a message of the solver's console output is.

| Value | Description |
|---|---|
| `info` | a line of what `mallard -i` prints on stdout (setup, the progress table, the summary) |
| `warning` | a warning, which `mallard -i` prints on stderr |
| `error` | an error, likewise |

### `mallard::LogMessage`

```cpp
struct LogMessage;
```

A message of the solver's console output, without color.

| Member | Declaration | Description |
|---|---|---|
| `level` | `LogLevel level = LogLevel::info` | a line, a warning or an error |
| `code` | `std::string code` | a warning's or error's diagnostic code ("W-...", "E-..."), else empty |
| `text` | `std::string text` | the line, or the warning's or error's message |

### `mallard::LogSink`

```cpp
using LogSink = std::function<void(const LogMessage &)>
```

Where Solver::set_log sends the solver's console output.

### `mallard::CheckOptions`

```cpp
struct CheckOptions;
```

What Case::check estimates for, as `mallard check`'s options give it.

| Member | Declaration | Description |
|---|---|---|
| `ranks` | `int ranks = 0` | ranks to estimate memory and cost for (--ranks); 0: the session's |
| `throughput` | `double throughput = 0.0` | cells/s per rank to estimate the cost with (--throughput); 0: measured or none |
| `steps` | `uint64_t steps = 0` | steps to time for a measured throughput (--steps) |
| `memory` | `std::string memory` | memory per rank to size the run for (--memory): "40GB", "a100-80"; empty: the device's |
| `log` | `LogSink log` | where the setup's console output goes, as Solver::set_log; empty: the console |

### `mallard::CheckDiagnostic`

```cpp
struct CheckDiagnostic;
```

An error or warning of a check, with its diagnostic code.

| Member | Declaration | Description |
|---|---|---|
| `level` | `LogLevel level = LogLevel::error` | error or warning |
| `code` | `std::string code` | "E-INPUT", "W-CFL", ... |
| `message` | `std::string message` | what is wrong and how to fix it, as `mallard check` prints it |
| `docs` | `std::string docs` | the page and anchor of the docs that explain it |

### `mallard::CheckUnusedKey`

```cpp
struct CheckUnusedKey;
```

A key the input sets that setup does not read (each also an E-KEY-UNUSED diagnostic).

| Member | Declaration | Description |
|---|---|---|
| `key` | `std::string key` | "mesh.Nxx", "boundaries[2].tpye" |
| `line` | `uint64_t line = 0` | of the input, 0 if unknown |
| `suggestion` | `std::string suggestion` | the likely intended key, or empty |

### `mallard::CheckBoundary`

```cpp
struct CheckBoundary;
```

A boundary zone and its condition.

| Member | Declaration | Description |
|---|---|---|
| `zone` | `std::string zone` | the mesh's name of the zone |
| `condition` | `std::string condition` | its [[boundaries]] type |
| `faces` | `uint64_t faces = 0` | faces of the zone, over every rank |
| `details` | `std::string details` | how the condition varies or what models it, or empty |
| `turbulence` | `std::string turbulence` | its synthetic inflow turbulence, or empty |

### `mallard::CheckEstimate`

```cpp
struct CheckEstimate;
```

An estimate of the resolution against the physical scales (y+, cells per flame thickness, ...).

| Member | Declaration | Description |
|---|---|---|
| `id` | `std::string id` | stable: "y_plus_max" |
| `quantity` | `std::string quantity` | as the report names it |
| `value` | `double value = 0.0` | NaN if not estimated (basis says why) |
| `unit` | `std::string unit` | SI ("m"), "wall units" or "dimensionless" |
| `target` | `std::string target` | what the regime needs ("<= 1 (DNS)"), or empty |
| `status` | `std::string status` | "ok", "warning", "error", or "none" without a target |
| `basis` | `std::string basis` | what it is estimated from |
| `region` | `std::string region` | the region it is of; empty: the domain |

### `mallard::CheckTimeStep`

```cpp
struct CheckTimeStep;
```

The initial time step.

| Member | Declaration | Description |
|---|---|---|
| `t` | `double t = 0.0` | s |
| `dt` | `double dt = 0.0` | s |
| `dt_cfl1` | `double dt_cfl1 = 0.0` | the time step at CFL 1 (s) |
| `cfl` | `double cfl = 0.0` | dt's CFL number |
| `cfl_limit` | `double cfl_limit = 0.0` | the time integrator's for smooth flow |
| `integrator` | `std::string integrator` | the [numerics] time_integrator |
| `set_by` | `std::string set_by` | "CFL", "sponge" or "fixed" |

### `mallard::CheckMemory`

```cpp
struct CheckMemory;
```

Memory after setup and at its peak, on the largest rank, and predicted for CheckOptions::ranks.

| Member | Declaration | Description |
|---|---|---|
| `device_memory` | `bool device_memory = false` | a device with its own memory, else host memory |
| `ranks` | `int ranks = 1` | the check's ranks |
| `bytes` | `uint64_t bytes = 0` | after setup |
| `bytes_peak` | `uint64_t bytes_peak = 0` | during setup |
| `target_ranks` | `int target_ranks = 1` | CheckOptions::ranks, or the check's ranks |
| `target_bytes_peak` | `uint64_t target_bytes_peak = 0` | predicted peak on the largest rank at target_ranks |
| `device_capacity` | `uint64_t device_capacity = 0` | 0 if unknown |

### `mallard::CheckCost`

```cpp
struct CheckCost;
```

The cost of the run to its stop condition.

| Member | Declaration | Description |
|---|---|---|
| `cells` | `uint64_t cells = 0` | of the whole mesh |
| `ranks` | `int ranks = 1` | the ranks the cost is for |
| `throughput` | `double throughput = 0.0` | cells/s per rank |
| `throughput_measured` | `bool throughput_measured = false` | timed by the check's steps (CheckOptions::steps) |
| `wall_per_time` | `double wall_per_time = 0.0` | wall seconds per simulated second |
| `flow_through_time` | `double flow_through_time = 0.0` | s, 0 if none |
| `t_stop` | `double t_stop = 0.0` | s |
| `n_steps` | `uint64_t n_steps = 0` | [run] n_steps, 0 if none |

### `mallard::InputKey`

```cpp
struct InputKey;
```

A key of the resolved input, with its record in the key catalog: what setup read for it (its type, physical dimension, default, accepted values) and the value the run uses. Each key setup looked up has one, the keys the input leaves out at their defaults; so do tables, without a type or value.

| Member | Declaration | Description |
|---|---|---|
| `path` | `std::string path` | "boundaries[0].p" |
| `catalog_path` | `std::string catalog_path` | as the key catalog and the typed configs list it: "boundaries.p" |
| `value` | `std::string value` | as TOML, in the key's plain units ("1e5"): the input's, or the default |
| `set` | `bool set = false` | the input sets it, else value is its default |
| `type` | `std::string type` | "bool", "integer", "number", "string", "array"; empty for a table, or a key read without a type |
| `dimension` | `std::string dimension` | "pressure (kg m^-1 s^-2)"; empty if it has none |
| `unit` | `std::string unit` | the unit of a plain number of it ("Pa", "deg"); empty if dimensionless |
| `required` | `bool required = false` | the input must set it |
| `default_value` | `std::string default_value` | as TOML; empty if required or set by the run (from the mesh, ...) |
| `values` | `std::vector<std::string> values` | the accepted values of a closed set, else empty |

### `mallard::CheckReport`

```cpp
struct CheckReport;
```

`mallard check`'s report as structs (docs/guide/input_files.md#checking-an-input), with the whole report as its text and as JSON (`mallard check --format json`), environment section aside.

| Member | Declaration | Description |
|---|---|---|
| `status` | `std::string status` | "ok", "warning" or "error" |
| `ok` | `bool ok = false` | no error: the case runs |
| `setup_done` | `bool setup_done = false` | setup ran to its end (time_step, memory, cost and resolved are set) |
| `diagnostics` | `std::vector<CheckDiagnostic> diagnostics` | every error and warning |
| `unused_keys` | `std::vector<CheckUnusedKey> unused_keys` | keys the input sets that setup does not read |
| `boundaries` | `std::vector<CheckBoundary> boundaries` | every boundary zone of the mesh |
| `time_step` | `std::optional<CheckTimeStep> time_step` | after a setup |
| `resolution` | `std::vector<CheckEstimate> resolution` | the resolution against the physical scales |
| `memory` | `std::optional<CheckMemory> memory` | after a setup |
| `cost` | `std::optional<CheckCost> cost` | after a setup |
| `resolved` | `std::string resolved` | the input with every key explicit (`mallard input resolve`), after a setup |
| `keys` | `std::vector<InputKey> keys` | every key of resolved, and every table, with its record, in its order |
| `text` | `std::string text` | the report as `mallard check` prints it, without color |
| `json` | `std::string json` | the report as `mallard check --format json` writes it |

### `mallard::CallbackId`

```cpp
using CallbackId = uint64_t
```

Identifies a registered callback, for Solver::remove_callback.

### `mallard::Solver`

```cpp
class Solver;
```

Runs a case: setup(), then step() or advance_to(t) as often as wanted, then finish(). The run writes its output, run log and restart files exactly as `mallard -i` does; run() is that whole run, and gives the same results bit for bit. Under MPI every call is collective: call it on every rank.

#### `mallard::Solver::Solver`

```cpp
explicit Solver(Case c);
```

Throws Error if the case is not of this library's dimension().

#### `mallard::Solver::setup`

```cpp
void setup();
```

The setup of `mallard -i`: mesh, physics, numerics, output and the initial state, then the start of the run (its first output and progress row). Throws Error for an invalid input, including keys that are unknown or unused with its settings.

#### `mallard::Solver::step`

```cpp
bool step();
bool step(uint64_t n);
```

- `bool step()`: Takes one step (setup() first if not done).

    - Returns: false once the case's stop condition ([run] n_steps, t_stop, a trigger) is reached, then without taking a step.

- `bool step(uint64_t n)`: Takes n steps, as many calls of step() would, but queued on the device ahead of the host: the same steps and results bit for bit.

    - Returns: false once the case's stop condition is reached, which ends the steps early.

#### `mallard::Solver::advance_to`

```cpp
bool advance_to(double t);
```

Takes steps until the time is t, the last step landing on it, as on t_stop (setup() first if not done). Stops earlier at the case's stop condition.

- Returns: false once the case's stop condition is reached.

#### `mallard::Solver::finish`

```cpp
int finish();
```

Ends the run: the final output and restart files the stop condition calls for, the summary and the run log's end record. Before the stop condition, the run ends as stopped by the caller.

- Returns: The exit status `mallard -i` would give.

#### `mallard::Solver::run`

```cpp
int run();
```

setup(), steps to the case's stop condition, then finish(): the run of `mallard -i`.

#### `mallard::Solver::finished`

```cpp
bool finished() const;
```

Whether the case's stop condition is reached.

#### `mallard::Solver::time`

```cpp
double time() const;
```

The solution time (s).

#### `mallard::Solver::step_count`

```cpp
uint64_t step_count() const;
```

Steps taken since the initial state (a restart continues its count).

#### `mallard::Solver::monitors`

```cpp
std::vector<Monitor> monitors() const;
```

Every monitored quantity, in the order of the input; the same on every rank. Collective.

#### `mallard::Solver::monitor`

```cpp
std::optional<Monitor> monitor(std::string_view name) const;
```

The monitored quantity of this name, or none. Collective.

#### `mallard::Solver::field_names`

```cpp
std::vector<std::string> field_names() const;
```

The names field() takes for this case (after setup): the conservative variables (RHO, RHOU_X, ..., RHOE) and partial densities (RHOY_<species>), the primitive ones (U_X, ..., P, T, H), the blocks (conservatives, species, primitives), the [statistics] averages (MEAN_<field>, COV_<a>_<b>) and the geometry (CENTROID, VOLUME, GLOBAL_ID).

#### `mallard::Solver::field`

```cpp
Field field(std::string_view name, Memory memory = Memory::solver);
```

A read-only view of a field on this rank's owned cells (setup() first if not done). The state is that at the last step, with a reacting run's pending chemistry half step applied; the primitives are computed from it now. Inside a per-stage callback, the conservative variables, partial densities and their blocks are those of the stage's state. Throws Error for an unknown name.

#### `mallard::Solver::writable_field`

```cpp
Field writable_field(std::string_view name, Memory memory = Memory::solver);
```

A writable view of a conservative variable, partial density or block (conservatives, species), to set the state between steps: write it, then commit_state(), or let the next step commit it. Not inside a per-stage callback.

#### `mallard::Solver::commit_state`

```cpp
void commit_state();
```

Takes what was written through writable fields as the state: host copies are copied to the solver's memory, the next step starts from the state as from a restart (the primitives, halo cells and time step computed from it), and the run log records that the state was set. Does nothing if no writable field was taken. Collective.

#### `mallard::Solver::statistics`

```cpp
Statistics statistics() const;
```

The [statistics] means' averaging so far.

#### `mallard::Solver::on_step`

```cpp
CallbackId on_step(std::function<void(Solver &)> f);
```

Calls f after every step the run takes (and after a rejected step's retry is accepted), in the order registered. f may read fields and monitors and set the state, but not step or end the run. A run with a per-step callback takes steps one at a time on the device (captured CUDA graphs are kept), as one with host triggers does; a run without one has no per-step host work.

#### `mallard::Solver::on_stage`

```cpp
CallbackId on_stage(std::function<void(Solver &, const Stage &)> f);
```

Calls f at each stage of every step, before dU/dt of the stage's state is evaluated; field() views the stage's state there. A run with a per-stage callback takes its steps kernel by kernel on the host, without the device queue or CUDA graphs: register one only while needed.

#### `mallard::Solver::on_progress`

```cpp
CallbackId on_progress(std::function<void(const Progress &)> f);
```

Calls f with each progress row, on every rank, at the steps the host acts on anyway, so the device queue and CUDA graphs are kept. Values are the same on every rank but the wall-clock times. f gets the record only: it may not call the Solver (the device may already be steps ahead).

#### `mallard::Solver::on_output`

```cpp
CallbackId on_output(std::function<void(const Output &)> f);
```

Calls f with each output completely written, on rank 0 (which writes the run log and knows every file), when its record is written. f may not call the Solver.

#### `mallard::Solver::on_record`

```cpp
CallbackId on_record(std::function<void(const Record &)> f);
```

Calls f with every record of the run log as rank 0 writes it, on rank 0, whether or not the case writes a run log file ([output] run_log). f may not call the Solver.

#### `mallard::Solver::remove_callback`

```cpp
void remove_callback(CallbackId id);
```

Removes a callback; unknown ids are ignored.

#### `mallard::Solver::set_log`

```cpp
void set_log(LogSink sink);
```

Where the solver's console output goes: by default (an empty sink) stdout and stderr, as `mallard -i` prints it; else every line and every warning and error to `sink`, without color, and nothing to the console (a sink that does nothing silences the solver). Rank 0 prints the lines and warnings, every rank its errors. The run log and output files are unchanged.

## `mallard/config.h`

Typed configs (`mallard::config`): a class per table of the input, generated from the key catalog by
`tools/dev/input_config.py`, with a setter per key that returns the table, so setters chain. Each
setter's comment in the header is the key's row of [the input reference](../input.md). Every class
derives from `mallard::config::Table`; `mallard::Case::set(table)` writes its keys.

| Class | Table | Setters |
|---|---|---|
| `config::RegionRepeatRotate()` | its parent's setter | `angle`, `axes`, `axis` |
| `config::RegionRepeat()` | its parent's setter | `count`, `pivot`, `rotate`, `translate` |
| `config::RegionRotate()` | its parent's setter | `angle`, `axes`, `axis` |
| `config::Region()` | its parent's setter | `a`, `axis`, `b`, `base`, `base_radius`, `bounds`, `center`, `condition`, `edge`, `f`, `field`, `file`, `filled`, `flip`, `inner_radius`, `length`, `major_radius`, `minor_radius`, `normal`, `of`, `pivot`, `point`, `radius`, `reference`, `regions`, `repeat`, `resolution`, `rotate`, `scale`, `semi_axes`, `size`, `top_radius`, `translate`, `type`, `units`, `value`, `vertices` |
| `config::Regions(NAME)` | `[regions.NAME]` | those of `Region` |
| `config::BoundariesDataScale()` | its parent's setter | `density`, `length`, `temperature`, `velocity` |
| `config::BoundariesDataUnits()` | its parent's setter | `n_m` |
| `config::InitializeDataReference()` | its parent's setter | `length` |
| `config::InitializeDataScale()` | its parent's setter | `density`, `length`, `temperature`, `velocity` |
| `config::InitializeRegionsTurbulence()` | its parent's setter | `intensity`, `k_max`, `kolmogorov_scale`, `length_scale`, `modes_per_shell`, `period`, `seed`, `spectrum` |
| `config::LesCombustionFuel()` | `[les.combustion.fuel]` | `X`, `Y`, `balance` |
| `config::LesCombustionOxidizer()` | `[les.combustion.oxidizer]` | `X`, `Y`, `balance` |
| `config::MeshTransformRotate()` | `[mesh.transform.rotate]` | `angle`, `axis` |
| `config::OutputMixtureFuel()` | `[output.mixture.fuel]` | `X`, `Y`, `balance` |
| `config::OutputMixtureOxidizer()` | `[output.mixture.oxidizer]` | `X`, `Y`, `balance` |
| `config::OutputMixtureProgress()` | `[output.mixture.progress]` | `T_burnt`, `T_unburnt`, `species` |
| `config::ParticlesInjectorsDiameter()` | its parent's setter | `basis`, `diameters`, `distribution`, `exponent`, `max`, `median`, `min`, `pdf`, `sigma`, `size`, `spread` |
| `config::ParticlesQuantitiesWinding()` | its parent's setter | `point` |
| `config::BoundariesData()` | its parent's setter | `at`, `columns`, `coordinates`, `file`, `interpolation`, `name`, `neighbors`, `outside`, `reference`, `rotate`, `scale`, `type`, `units` |
| `config::BoundariesNscbc()` | its parent's setter | `L`, `beta`, `sigma`, `sigma_T`, `sigma_t` |
| `config::BoundariesPrecursor()` | its parent's setter | `blend_time`, `fields`, `fluctuation_scale`, `mean_scale`, `pivot`, `planes`, `resident_planes`, `rotate`, `start_time`, `translate` |
| `config::BoundariesTurbulence()` | its parent's setter | `convection_velocity`, `length_scale`, `points_per_length`, `profile`, `reynolds_stress`, `seed`, `solenoidal`, `zero_net_flux` |
| `config::BoundariesWallModel()` | its parent's setter | `A_plus`, `Pr_t`, `edge_distance`, `exchange_cells`, `exchange_distance`, `kappa`, `model`, `s` |
| `config::InitializeData()` | its parent's setter | `at`, `columns`, `coordinates`, `file`, `interpolation`, `name`, `neighbors`, `outside`, `reference`, `region`, `rotate`, `scale`, `type`, `units` |
| `config::InitializeMesh()` | `[initialize.mesh]` | `Lx`, `Ly`, `Lz`, `Nx`, `Ny`, `Nz`, `stretching`, `transform`, `type` |
| `config::InitializeRegions()` | its parent's setter | `C`, `T`, `X`, `Y`, `Z`, `balance`, `cells`, `name`, `p`, `priority`, `region`, `rho`, `turbulence`, `u` |
| `config::InitializeTurbulence()` | `[initialize.turbulence]` | `file`, `intensity`, `k_max`, `kolmogorov_scale`, `length_scale`, `modes_per_shell`, `period`, `seed`, `spectrum` |
| `config::LesCombustion()` | `[les.combustion]` | `C_u`, `T_burnt`, `T_unburnt`, `beta`, `delta_L`, `efficiency`, `efficiency_max`, `flame_table`, `fuel`, `model`, `n_res`, `oxidizer`, `s_L`, `sensor`, `sensor_species`, `subgrid_velocity` |
| `config::MeshCurved()` | its parent's setter | `center`, `edge`, `filled`, `flip`, `inner_radius`, `length`, `pivot`, `radius`, `repeat`, `resolution`, `rotate`, `scale`, `translate`, `type`, `zone` |
| `config::MeshTransform()` | `[mesh.transform]` | `rotate`, `scale`, `translate` |
| `config::NumericsErrorControl()` | `[numerics.error_control]` | `abs_tolerance`, `beta`, `rel_tolerance`, `tolerance` |
| `config::NumericsFaceReconstruction()` | `[numerics.face_reconstruction]` | `C_T`, `bound_preserving`, `cache_file`, `cache_single_precision`, `characteristic`, `curved_mirrors`, `curved_wall_constraints`, `curved_wall_degree`, `limiter`, `max_condition`, `order`, `single_precision_tables`, `small_stencil_size`, `stencil_factor`, `troubled_capacity`, `troubled_threshold`, `troubled_upper`, `type`, `venkatakrishnan_K` |
| `config::NumericsHybrid()` | `[numerics.hybrid]` | `central`, `dilatation_scale`, `dissipation`, `sensor_threshold`, `two_point`, `upwind_floor` |
| `config::OutputMixture()` | `[output.mixture]` | `fuel`, `fuel_species`, `oxidizer`, `oxidizer_species`, `progress` |
| `config::ParticlesBreakup()` | `[particles.breakup]` | `B0`, `B1`, `C_RT`, `C_tau`, `flash`, `model`, `seed`, `shed_fraction`, `void_fraction` |
| `config::ParticlesCrossings()` | its parent's setter | `fields`, `file`, `name`, `region` |
| `config::ParticlesFluxes()` | its parent's setter | `file`, `interval`, `name`, `region` |
| `config::ParticlesInjectors()` | its parent's setter | `cone_angle`, `count`, `diameter`, `direction`, `end`, `mass`, `mass_flow`, `name`, `point`, `rate`, `region`, `speed`, `start`, `subgrid_dispersion`, `temperature`, `velocity`, `weight`, `weighting` |
| `config::ParticlesLattice()` | `[particles.lattice]` | `hi`, `lo`, `n` |
| `config::ParticlesLiquid()` | `[particles.liquid]` | `antoine`, `boiling_pressure`, `boiling_temperature`, `conductivity`, `critical_pressure`, `critical_temperature`, `density`, `fluid`, `latent_heat`, `species`, `specific_heat`, `surface_tension`, `tolerance`, `viscosity` |
| `config::ParticlesProbes()` | its parent's setter | `fields`, `file`, `interval`, `name`, `region` |
| `config::ParticlesQuantities()` | its parent's setter | `first_time`, `integral`, `max`, `min`, `name`, `while_`, `winding` |
| `config::ParticlesTrajectories()` | its parent's setter | `fields`, `file`, `fraction`, `interval`, `name`, `region`, `time_interval` |
| `config::ParticlesWalls()` | its parent's setter | `interaction`, `restitution`, `tangential_restitution`, `zones` |
| `config::StatisticsConditional()` | its parent's setter | `bins`, `fields`, `file`, `interval`, `on`, `particles`, `range`, `region`, `t_start`, `weight` |
| `config::StatisticsConvergence()` | `[statistics.convergence]` | `batches`, `confidence`, `file`, `min_samples`, `signals`, `tolerance`, `variance_tolerance` |
| `config::StatisticsPhase()` | `[statistics.phase]` | `bins`, `fields`, `interval`, `level`, `period`, `probe`, `t_reference`, `t_start`, `variable` |
| `config::StatisticsSpectra()` | `[statistics.spectra]` | `average`, `directions`, `fields`, `file`, `interval`, `products`, `t_start` |
| `config::Boundaries(i)` | `[[boundaries]]`, element `i` | `C`, `T`, `T0`, `X`, `Y`, `Z`, `average`, `balance`, `corners`, `data`, `direction`, `frame`, `mass_flux`, `mdot`, `name`, `nscbc`, `origin`, `p`, `p0`, `precursor`, `profile`, `q`, `rho`, `toward`, `turbulence`, `type`, `u`, `wall_model`, `walls`, `where` |
| `config::Check()` | `[check]` | `regions`, `statistics` |
| `config::Chemistry()` | `[chemistry]` | `C_reg`, `T_frozen`, `atol`, `coupling`, `enabled`, `explicit_step`, `fuse_half_steps`, `integrator`, `lanes`, `load_balance`, `max_steps`, `rtol`, `sparse` |
| `config::Forces(i)` | `[[forces]]`, element `i` | `file`, `interval`, `zone` |
| `config::Frame()` | `[frame]` | `angular_velocity`, `origin` |
| `config::Initialize()` | `[initialize]` | `C`, `T`, `X`, `Y`, `Z`, `balance`, `data`, `degree`, `file`, `limiter`, `mesh`, `n_subdivisions`, `p`, `periodic`, `regions`, `rho`, `time`, `turbulence`, `type`, `u` |
| `config::Integrals()` | `[integrals]` | `budget`, `entropy`, `file`, `interval` |
| `config::Les()` | `[les]` | `C`, `Pr_t`, `Sc_t`, `combustion`, `dynamic`, `filter_width`, `gradients`, `model` |
| `config::Mesh()` | `[mesh]` | `Lx`, `Ly`, `Lz`, `Nr`, `Ntheta`, `Nx`, `Ny`, `Nz`, `angle`, `cell_order`, `curved`, `curved_geometry`, `filename`, `r_inner`, `r_outer`, `stretching`, `transform`, `type` |
| `config::Numerics()` | `[numerics]` | `check_nan`, `convective_flux`, `double_flux`, `error_control`, `face_reconstruction`, `hybrid`, `low_mach_cutoff`, `positivity_limiter`, `preset`, `riemann_solver`, `time_integrator`, `viscous_gradients` |
| `config::Output()` | `[output]` | `async`, `check_interval`, `divergence_report`, `hash_mesh`, `health`, `heartbeat_interval`, `io_threads`, `mixture`, `reference`, `report`, `run_log`, `stall_steps`, `steady_residual`, `write_stencils` |
| `config::Parallel()` | `[parallel]` | `halo_exchange`, `particle_weight`, `partitioner` |
| `config::Particles()` | `[particles]` | `breakup`, `capacity`, `conductivity`, `coupling`, `crossings`, `density`, `deposition_width`, `diameter`, `drag`, `evaporation`, `flash_boiling`, `fluxes`, `forces`, `gravity`, `injectors`, `lattice`, `liquid`, `minimum_diameter`, `points`, `probes`, `quantities`, `seed`, `sort_interval`, `specific_heat`, `subgrid_dispersion`, `temperature`, `trajectories`, `type`, `velocity`, `walls`, `weight` |
| `config::Periodic(i)` | `[[periodic]]`, element `i` | `angle`, `axis`, `center`, `translation`, `zones` |
| `config::Physics()` | `[physics]` | `C_Z`, `C_chi`, `Pr`, `T_mu_ref`, `T_ref`, `axisymmetric`, `gamma`, `gas`, `lewis`, `mechanism`, `mu`, `p_ref`, `phase`, `rho_ref`, `soret`, `sutherland_S`, `table`, `transport`, `type`, `units`, `variance`, `viscosity_exponent`, `viscosity_model` |
| `config::Probes(i)` | `[[probes]]`, element `i` | `average`, `boundary`, `boundary_type`, `continuity`, `copies`, `end`, `fields`, `file`, `format`, `interval`, `moment_center`, `n_points`, `name`, `pivot`, `point`, `reductions`, `reductions_file`, `reference`, `region`, `rotate`, `samples`, `sampling`, `scale`, `spectra`, `start`, `time_interval`, `translate`, `type` |
| `config::Radiation()` | `[radiation]` | `T_ambient`, `model`, `species` |
| `config::Run()` | `[run]` | `cfl`, `control_file_interval`, `control_socket`, `cuda_graphs`, `dt`, `keep_last_good`, `n_steps`, `step_queue`, `t_stop`, `t_wall_stop` |
| `config::Source()` | `[source]` | `gravity`, `mass_flow`, `rho`, `rhoE`, `rhoY`, `rhou`, `time_dependent` |
| `config::Sources(i)` | `[[sources]]`, element `i` | `name`, `region`, `rho`, `rhoE`, `rhoY`, `rhou`, `total` |
| `config::Sponges(i)` | `[[sponges]]`, element `i` | `T`, `X`, `Y`, `balance`, `p`, `region`, `strength`, `u` |
| `config::Statistics()` | `[statistics]` | `batch`, `conditional`, `confidence`, `convergence`, `fields`, `interval`, `phase`, `products`, `reset`, `spectra`, `t_start` |
| `config::Triggers(i)` | `[[triggers]]`, element `i` | `do_`, `for_`, `name`, `repeat`, `when` |
| `config::WriteData(i)` | `[[write_data]]`, element `i` | `chunk_cells`, `compression`, `continuity`, `fields`, `format`, `high_order`, `interval`, `particle_fields`, `particles`, `prefix`, `region`, `regions`, `relative_error`, `series`, `time_interval` |

<!-- END GENERATED reference -->
