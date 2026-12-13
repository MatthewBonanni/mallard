# Plugins

A plugin adds source terms, boundary conditions, SGS models and outputs to
Mallard without changing it. A plugin is a
small C++ shared library that you build against an installed Mallard. The
input names it, and its types work like the built-in ones: a `[[sources]]`
`[[boundaries]]` or `[[plugin_outputs]]` entry with its `type`, or
`[les] model`. The plugin's per-cell and
per-face code runs in a kernel on the device, so plugin types are as fast as
built-in ones on CPUs and GPUs, and they keep steps in CUDA graphs.

Use a plugin for what an [expression](expressions.md) cannot express: data
tables, models with internal iterations, code shared by a group as a
library. For a closed-form source, an expression in `[[sources]]` is simpler
and needs no build.

## A source plugin

The [example](../../examples/plugin) is a Gaussian heat release:

```cpp
#include <mallard/plugin.h>

using namespace mallard::plugin;

struct HeatBlob {
    double rate, radius, center[dim];

    // Once, at setup: the entry's keys, in SI units
    explicit HeatBlob(Keys & keys) : rate(keys.real("rate", "W/m^3")), radius(keys.real_or("radius", "m", 0.1)) {
        const std::vector<double> c = keys.reals("center", "m");
        if (c.size() != dim) keys.fail("center", "has the wrong number of components", "Write center = [x, y]");
        for (int d = 0; d < dim; d++) center[d] = c[d];
    }

    // In a kernel over the cells, at every Runge-Kutta stage: rates per unit volume
    KOKKOS_FUNCTION void operator()(const Cell & cell, Rates & rates) const {
        double r2 = 0.0;
        for (int d = 0; d < dim; d++) r2 += (cell.x(d) - center[d]) * (cell.x(d) - center[d]);
        rates.rhoE = rate * Kokkos::exp(-r2 / (radius * radius));
    }
};

MALLARD_PLUGIN("heat_blob", "1.0.0", registry) {
    registry.source<HeatBlob>("heat_blob", "Gaussian heat release");
}
```

The input loads the library and uses the type:

```toml
plugins = ["build/libheat_blob.so"]

[[sources]]
type = "heat_blob"
rate = "2 MW/m^3"
center = [0.5, 0.5]
```

- **The functor** is copied to the device: it holds its parameters as plain
  values (trivially copyable, no pointers to host memory, no `std::`
  containers), and `operator()` is `KOKKOS_FUNCTION` and `const`.
- **`Cell`** gives the cell's centroid `x(d)`, the stage time `t()`, the
  state `rho()`, `u(d)`, `p()`, `T()`, the conservative variables `U(k)`
  and, for gas mixtures, `n_species()` and the mass fractions `Y(k)`.
- **`Rates`** takes the sources per unit volume: `rho` (kg/(m^3 s)), `rhou[d]`
  (N/m^3), `rhoE` (W/m^3), and `rhoY(k, value)` for species, which also adds to
  the mass. Mallard multiplies them by the cell's volume and adds them to the
  right-hand side, writes them in the output fields `SOURCE_RHO`, ...,
  `SOURCE_RHOE`, and counts them in the [conservation ledger](running.md).
- **Keys** are read through Mallard's input: `real(key, unit)` (required),
  `real_or(key, unit, default)`, `reals`, `integer`, `integer_or`, `string`,
  `string_or`, `boolean_or`, `has`, and `species()`. `unit` is the SI unit
  of the value you get ("W/m^3", "m", "" if dimensionless). The input may give
  a plain number in it or a quantity with any unit of the same dimension
  (`"2 MW/m^3"`). A key that the plugin does not read is an error, as for
  Mallard's own keys, and `mallard check` lists the keys it read.
  `keys.fail(key, message, fix)` reports an invalid value at its line.
- `type` and `name` belong to Mallard. A plugin source has no `region` or
  `total`: multiply by your own shape inside the functor.

## Boundary conditions

A boundary type sets the exterior state of each face of its zone, as
[`dirichlet`](boundary_conditions.md#dirichlet) does with expressions: the
convective flux, the gradients and the viscous flux take it. The example's
`ramped_inflow` enters normal to the boundary at a speed that grows in time:

```cpp
struct RampedInflow {
    double rho, p, speed, ramp;

    explicit RampedInflow(Keys & keys)
        : rho(keys.real("rho", "kg/m^3")), p(keys.real("p", "Pa")), speed(keys.real("speed", "m/s")),
          ramp(keys.real_or("ramp", "1/s", 0.0)) {}

    // In a kernel over the entry's faces, at every Runge-Kutta stage
    KOKKOS_FUNCTION void operator()(const Face & face, Exterior & exterior) const {
        const double s = speed * (1.0 + ramp * face.t());
        exterior.rho = rho;
        for (int d = 0; d < dim; d++) exterior.u[d] = s * -face.normal(d);
        exterior.p = p;
    }
};

MALLARD_PLUGIN("heat_blob", "1.0.0", registry) {
    registry.boundary<RampedInflow>("ramped_inflow", "inflow normal to the boundary at speed (1 + ramp t)");
}
```

```toml
[[boundaries]]
name = "left"
type = "ramped_inflow"
rho = 1.2
p = "1 atm"
speed = 10.0
ramp = 0.5
```

- **`Face`** gives the face center `x(d)`, the unit normal `normal(d)` (out
  of the domain), the stage time `t()`, the state of the face's cell at the
  stage, `interior()` (`rho`, `u[d]`, `p`), and for a single gas its `R()`
  and `gamma()`.
- **`Exterior`** takes the state outside the face: `rho` (kg/m^3), `u[d]`
  (m/s), `p` (Pa). Set all of them.
- **Reading the interior:** the example's `zero_gradient` copies the cell's
  state, at a back pressure `p` if one is given, an outlet in a few lines:

  ```cpp
  KOKKOS_FUNCTION void operator()(const Face & face, Exterior & exterior) const {
      const mallard::plugin::Interior w = face.interior();
      exterior.rho = w.rho;
      for (int d = 0; d < dim; d++) exterior.u[d] = w.u[d];
      exterior.p = w.p;
  }
  ```

  The interior is the cell's average, the state its gradients and
  reconstruction see beyond the face too; at first order `zero_gradient` steps
  bit for bit like `outlet_extrapolation`.
- **Gas mixtures** (`gas = "mixture"`): `Exterior::Y(k)` sets the mass
  fraction of species `k` (in the order of `keys.species()`) outside the
  face; it starts as the cell's, `face.Y(k)`, so a condition that sets none
  lets the interior's composition through. Where flow enters, the flux
  carries the exterior's; Mallard computes its thermodynamics (and, viscous,
  its transport) at the temperature of `rho` and `p`. `ramped_inflow` takes
  `Y = [...]`, one per species. Flamelet gases are an input error.
- The state is prescribed whole: what to impose and what to take from the
  interior is the condition's choice, as in characteristic analysis.
- `name`, `type` and `where` belong to Mallard; every other key of the entry
  is the plugin's.

## SGS models

An SGS model gives the operator `D` of the eddy viscosity
`nu_t = C^2 Delta^2 D` from a cell's resolved velocity gradient, as
Mallard's own models do ([LES](les.md)). Mallard turns it into the SGS
viscosity, conductivity and diffusivities, for single gases and mixtures
alike. The example's `strain` is Smagorinsky's operator, the start of a model
of your own:

```cpp
struct Strain {
    explicit Strain(Keys &) {}

    // In a kernel over the cells, wherever Mallard updates the eddy viscosity
    KOKKOS_FUNCTION double operator()(const SubgridCell & cell) const {
        double g[3][3];
        cell.gradient(g);  // g[i][j] = d u_i / d x_j; 2D: u_z = d/dz = 0
        double s = 0.0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) s += 0.25 * (g[i][j] + g[j][i]) * (g[i][j] + g[j][i]);
        }
        return Kokkos::sqrt(2.0 * s);
    }
};

MALLARD_PLUGIN("heat_blob", "1.0.0", registry) {
    registry.subgrid_model<Strain>("strain", "Smagorinsky's operator sqrt(2 S:S)");
}
```

```toml
[les]
model = "strain"
C = 0.17
```

- **`SubgridCell`** gives `gradient(g)`, the filter width `delta()` (the
  `filter_width` of `[les]`), `rho()`, `u(d)` and the centroid `x(d)`. The
  gradient is the one Mallard's models take, so `gradients =
  "reconstruction"` applies too.
- `C` defaults to 1. `Pr_t`, `Sc_t` and `filter_width` work as for the
  built-in models, and the plugin reads its own keys from `[les]`.
- `dynamic = true` is an input error: the dynamic procedure test-filters the
  operator inside Mallard's kernels, which a plugin's model cannot join.

## Outputs

An output is host code that Mallard calls on every rank at the start, every
`interval` steps (or `time_interval` of simulated time), and at the run's end:
for in-situ analysis, custom files, or coupling to another program. Unlike the
other types it may keep state, allocate, write files and call MPI. The
example's `energy_log` writes the kinetic and total energy in the domain:

```cpp
struct EnergyLog {
    std::string file;
    std::ofstream out;

    explicit EnergyLog(Keys & keys) : file(keys.string("file")) {}

    void operator()(const OutputContext & context) {
        if (!out.is_open()) out.open(file);
        const auto U = context.U;
        const Real * volume = context.volume;
        double total = 0.0;
        Kokkos::parallel_reduce("energy_log", Kokkos::RangePolicy<ExecutionSpace>(0, context.n_cells),
            KOKKOS_LAMBDA(const int c, double & e) { e += U(c, dim + 1) * volume[c]; }, total);
        out << context.step << ',' << context.t << ',' << total << '\n';
    }
};

MALLARD_PLUGIN("heat_blob", "1.0.0", registry) {
    registry.output<EnergyLog>("energy_log", "total energy in the domain, a CSV row per call");
}
```

```toml
[[plugin_outputs]]
type = "energy_log"
interval = 10
file = "energy.csv"
```

- **`OutputContext`** gives the step and time, `last` (the call at the run's
  end, which may follow a due call at the same step), and this rank's owned
  cells: the conservative state `U`, the partial densities `rhoY` of
  mixtures, the centroids `x` and the `volume`s, in the device's memory. Read
  them with your own kernels, as above, or copy them to the host. For a single
  gas it also gives `R` and `gamma`.
- **MPI:** `rank`, `n_ranks`, and `comm`, the run's communicator as a Fortran
  handle (`MPI_Comm_f2c(context.comm)`), so the plugin's MPI headers need not
  be Mallard's. Every rank is called at the same steps; make the same
  collective calls on each.
- Mallard fences the device before the call, and the call is outside step
  graphs: the steps around it stay captured.

## Building a plugin

Build Mallard and install it (`cmake --install build --prefix <prefix>`).
The install includes Kokkos's headers and the CMake package. Then:

```cmake
cmake_minimum_required(VERSION 3.27)
project(heat_blob LANGUAGES CXX)
find_package(Mallard REQUIRED COMPONENTS plugin2d)   # plugin3d for mallard3d
add_library(heat_blob MODULE heat_blob.cpp)
target_link_libraries(heat_blob PRIVATE Mallard::plugin2d)
```

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<prefix> -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

- Use the C++ compiler that built Mallard: for a CUDA build, Kokkos's
  `nvcc_wrapper` (`CMAKE_CXX_COMPILER=<prefix>/bin/nvcc_wrapper`). For HIP and
  SYCL, use the same compiler and flags as the Mallard build.
- `Mallard::plugin2d` takes Kokkos's compile options and links no library.
  The plugin's kernels run on the Kokkos inside `mallard2d`, so do not link
  Kokkos yourself.
- A plugin is built for one dimension, one precision, one Kokkos and one
  backend. Mallard checks each at load and refuses a plugin built for
  another, with a message that says what differs. Before Mallard 1.0,
  rebuild your plugins for each minor release: `find_package(Mallard)` accepts
  only installs of the same minor version.

## Loading

`plugins` holds paths to the libraries, relative to the working directory, as
for every path in an input. Mallard loads each library once per process, on
every rank, and checks it before calling into it. A source `type` must come
or boundary `type` must come from a plugin that this input loads. Two plugins
that register the same type are an error.

The run records each plugin's path, name, version and SHA-256 with the files
it read (the run log's start record and the run block of every output), so
the outputs show which build of the plugin made them. A restart loads the
plugins again from its input. Plugin sources and boundary conditions hold no
state of their own; an output that keeps state keeps its own files.

Sources and SGS models act on each rank's own cells, boundary conditions on its
own faces. A
plugin whose `operator()` depends only on its arguments gives the same
results on any number of ranks and threads, bit for bit, as Mallard's own
types do.

## Pitfalls

- **Host work in a kernel.** `operator()` runs on the device: no I/O,
  allocation, exceptions, virtual calls or `std::` containers.
- **A missing symbol at load** (`could not be loaded: ... symbol not found`)
  means that the plugin was built against another Mallard or Kokkos. Rebuild
  it against the install that runs it.
- **Stiff sources** are explicit, like every source: see
  [`[[sources]]`](../input.md#sources).

The design is in [Plugins](../design/plugins.md); the keys in
[`plugins`](../input.md#top-level-keys), [`[[sources]]`](../input.md#sources) and
[`[[boundaries]]`](../input.md#boundaries), [`[les]`](../input.md#les) and
[`[[plugin_outputs]]`](../input.md#plugin_outputs).
