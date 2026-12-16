# Plugins

How users add boundary conditions, source terms, SGS models and outputs to
Mallard without changing it
([#336](https://github.com/MatthewBonanni/mallard/issues/336)): C++ shared
libraries built against an installed Mallard, named in the input and loaded at
setup. The user-facing page is [Plugins](../guide/plugins.md); the library API
they share a package with is [The C++ library API](cpp_api.md).

- [Requirements](#requirements)
- [Device code: why plugins compile their own kernels](#device-code-why-plugins-compile-their-own-kernels)
- [Loading and registration](#loading-and-registration)
- [ABI and versioning](#abi-and-versioning)
- [One Kokkos in the process](#one-kokkos-in-the-process)
- [Keys](#keys)
- [The extension points](#the-extension-points)
- [Step graphs, MPI and restarts](#step-graphs-mpi-and-restarts)
- [Cost](#cost)
- [Alternatives rejected](#alternatives-rejected)
- [Slices](#slices)

## Requirements

- A plugin is compiled once against an installed Mallard
  (`find_package(Mallard)`) and runs with that install's `mallard`, and with
  programs of the C++ API, on any backend Mallard runs on: CUDA, HIP, SYCL,
  OpenMP, Threads, Serial.
- The input names it (`plugins = ["build/libheat.so"]`), so the TOML stays the
  run's record ([invariant](cpp_api.md#invariant-the-toml-input-is-the-runs-record)),
  and its extensions are used by `type` (or `model`) as built-in ones are.
- Its keys are read through `Input`: unknown and unused keys are errors, and
  `mallard check` and the key catalog record them like any other.
- Its per-cell and per-face work runs inside a kernel with no indirect call per
  cell, and runs without plugins are unchanged: same kernels, same results bit
  for bit, no measurable cost.
- An incompatible plugin (another API version, dimension, precision, Kokkos or
  backend) is refused at load with a message that says how to fix it, never
  run.

## Device code: why plugins compile their own kernels

The kernels of the solver are compiled into `mallard2d`/`3d`; a plugin is
compiled later, separately, and loaded with `dlopen`. Getting the plugin's
device function into the solver's kernels at run time needs one of:

| Mechanism | CUDA | HIP | SYCL | Host backends |
|---|---|---|---|---|
| Device function pointer read from another module | No: a pointer is valid only in the module (`cubin`) that defines it; relocatable device code (`-rdc`) links device code statically, never across `dlopen` | No (same model, and `-fgpu-rdc` likewise static) | No: SYCL 2020 forbids function pointers in kernels | Yes |
| Virtual call on a device object | Only for objects constructed in device code of the same module | Same | Forbidden | Yes |
| JIT of the plugin's source into the solver's kernels (NVRTC, hipRTC) | Possible, but the solver's kernels are templates compiled ahead of time, and a JIT path would need its own compiler, cache and error handling per backend | Same | No equivalent | No |
| The plugin compiles whole kernels, from templates Mallard ships in `plugin.h` | Yes | Yes | Yes | Yes |

Only the last works everywhere, so it is the design: `include/mallard/plugin.h`
holds the kernel templates of each extension point (the loop over cells or
faces, the gathering of the state, the scatter into the right-hand side), and
the plugin instantiates them with its functor. Its per-cell code is then inlined
into a kernel compiled into the plugin, by the plugin's compiler with Kokkos's
flags, and the solver calls the plugin once per launch on the host, through
one virtual function, never per cell.

Fusion into the solver's *own* kernels (the plugin's source inside the flux
kernel, say) would need the plugin compiled into Mallard: possible later as
static plugins (`-DMallard_PLUGINS=<dir>`, the same functors as template
arguments of the built-in kernels), but it is not a plugin in this sense and is
not needed: the extension points below already run as separate kernels for the
built-in models (each built-in source, the Dirichlet face states, the SGS
coefficients), so a plugin's kernel replaces or joins one of those and adds no
branch to any other.

## Loading and registration

`plugins = ["path", ...]` (top level; paths relative to the working directory,
as every path of an input) is read first in setup, before the physics. For each
path, on every rank:

1. `dlopen(path, RTLD_NOW | RTLD_LOCAL)`: every symbol resolved now, so a
   missing one is an error at load, not a crash mid-run. `RTLD_LOCAL` keeps
   plugins from each other's symbols.
2. `dlsym("mallard_plugin_abi")`: a C function returning a plain struct (no C++
   types), read before any C++ call crosses the boundary (below).
3. `dlsym("mallard_plugin_register")`, called with a `mallard::plugin::Registry &`:
   the plugin adds its extensions by type name (`registry.source<HeatBlob>("heat_blob", "...")`).
   A name already taken (built in or by another plugin) is an error naming both.

The two symbols come from one macro, so a plugin is:

```cpp
#include <mallard/plugin.h>

struct HeatBlob { /* parameters, and the per-cell operator() */ };

MALLARD_PLUGIN("heat", "1.0.0", registry) {
    registry.source<HeatBlob>("heat_blob", "A Gaussian heat release");
}
```

`Registry` and `Keys` are abstract classes whose virtual functions Mallard
implements: the plugin calls into Mallard only through their vtables, so it
links nothing of Mallard and its only undefined symbols are Kokkos's (below).
Libraries stay loaded until the process ends: a kernel's code must outlive
every launch, and unloading a CUDA module under a captured graph would leave
the graph pointing at freed code.

## ABI and versioning

`mallard_plugin_abi()` returns:

| Field | Checked against | Why |
|---|---|---|
| `struct_size` | at least the loader's | fields are only appended |
| `plugin_api` | `MALLARD_PLUGIN_API_VERSION` of the loader, equal | the `Registry`, `Keys` and the kernel argument structs change only with it |
| `dim` | `N_DIM` | the state and geometry have `N_DIM` components |
| `real_bytes` | `sizeof(rtype)` | `Mallard_USE_DOUBLE` |
| `kokkos_version` | `KOKKOS_VERSION` | the kernel templates are Kokkos's, and their runtime is the process's |
| `execution_space`, `host_space` | `Kokkos::DefaultExecutionSpace::name()`, the host's | the plugin's kernels must run where the solver's data is |
| `stdlib` | the C++ standard library and its ABI (`_LIBCPP_VERSION` / `_GLIBCXX_USE_CXX11_ABI`) | `std::string` crosses the boundary in `Keys` |
| `name`, `version` | nothing | the run log and provenance record them |

A mismatch is an input error at `plugins[i]`: "built for 3D, but this is
mallard2d: build it against the 2D install". `MALLARD_PLUGIN_API_VERSION` is
separate from the library API's `MALLARD_API_VERSION`, since the two change at
different times, and follows the same policy: before 1.0 it may change with a
minor release (the changelog says so, and the CMake package's
`SameMinorVersion` makes `find_package` refuse an install of another minor
release), and from 1.0 it is stable within a major version. A plugin is rebuilt
for each Mallard release before 1.0, as programs of the C++ API are.

## One Kokkos in the process

A plugin's kernels call Kokkos's runtime (the instance of the execution space,
profiling hooks, allocation tracking). There must be one runtime, the solver's:
a second copy linked into the plugin would be uninitialized, and on macOS
(two-level namespace) the plugin would use it silently. So:

- the bundled Kokkos (static, inside `mallard<dim>d` and `libmallard<dim>d`) is
  installed with Mallard as it already is (headers, `KokkosConfig.cmake`), and
  `Mallard::plugin<dim>d` takes from it **compile options only**
  (`$<COMPILE_ONLY:Kokkos::kokkos>`: include directories, the backend's and
  architecture's flags, `nvcc_wrapper` or the HIP and SYCL flags) and links no
  Kokkos library;
- the executables export their symbols (`ENABLE_EXPORTS`: `-rdynamic` on Linux;
  on macOS the plugin links with `-undefined dynamic_lookup`), so the plugin's
  Kokkos symbols resolve to the executable's at `dlopen`, or to
  `libmallard<dim>d`'s in a program of the C++ API, which exports them already;
- an external Kokkos (`FETCHCONTENT_TRY_FIND_PACKAGE_MODE=ALWAYS`, Spack) is
  usually shared; the plugin target takes its compile options the same way and
  the shared library is already in the process.

The tests prove the single runtime: a plugin kernel runs only if
`Kokkos::is_initialized()` in the plugin's view, and the step-graph guard
(`StepGraphGuard`, Kokkos Tools callbacks registered in the solver's Kokkos)
sees the plugin's kernels.

## Keys

A plugin's extension reads its table through `mallard::plugin::Keys`, a view of
the entry's `Input` table:

```cpp
explicit HeatBlob(mallard::plugin::Keys & keys)
    : power(keys.real("power", "W")),               // required, a number in W or "5 kW"
      radius(keys.real("radius", "m", 0.1)),        // default 0.1 m
      center(keys.reals("center", "m")) {}
```

Each call is the matching `find_*` of `input.h` with the unit parsed into a
`Dimension` (`units::parse_quantity`), so a lookup records the key's type,
dimension and default exactly as built-in reads do: unused and misspelled keys
are errors with suggestions, `mallard check` lists them, and
`mallard check --catalog` writes the plugin's keys into the same catalog format
as Mallard's (`docs/input-keys`), which is how a plugin documents its keys. An
invalid value throws through `keys.fail(key, message, fix)`, which becomes an
`InputError` at the key's line. The keys `type` and `name` belong to Mallard
and are read by it.

## The extension points

| Extension | Input | The plugin's functor | Mallard's kernel (`plugin.h`) | Where it runs |
|---|---|---|---|---|
| Source term | `[[sources]] type = "..."` | `operator()(const Cell &, Real * s)`: sources per unit volume of `rho`, `rho u`, `rho E` (and `rho Y_k`) | over the owned cells; adds `s` times the cell's measure to the right-hand side | every Runge-Kutta stage, after the built-in sources, and in the conservation ledger |
| Boundary condition | `[[boundaries]] type = "..."` | `operator()(const Face &, Exterior &)`: the exterior state `rho`, `u`, `p` of a face, from its time, place and cell's state, and for mixtures its mass fractions | over the condition's faces; writes the face states `dirichlet` uses (`BoundaryData::face_state`) and, for mixtures, a condition row per face (`bc_Y`, then `bc_thermo` and transport values on the device, as time-varying inlet compositions) | every stage, once the stage's cell states and halo are current: single gases after the halo exchange in `calc_rhs` (and in `update_boundary_states` for the time step, gradients and outputs), mixtures in `update_cell_states`; the flux kernels read them as `dirichlet` and `inlet_state` faces |
| SGS model | `[les] model = "..."` | `operator()(const SubgridCell &) -> double`: the operator `D(g)` of `mu_t = rho (C Delta)^2 D(g)`, from the cell's velocity gradient, filter width and state | over the cells; writes the operator per cell, which the built-in SGS coefficients kernels read in place of their own (single gases and mixtures alike) | wherever the eddy viscosity is updated; no dynamic procedure, which test-filters the operator inside Mallard's kernels |
| Output | `[[plugin_outputs]] type = "..."` | `operator()(const OutputContext &)` on the host, with the step, time, the owned cells' state and geometry (device pointers) and the communicator | none: host code that may launch its own kernels | at the start, every `interval` or `time_interval` (in the step horizon and the time-step landing, as `[[write_data]]`), and at the end |

`Cell` and `Face` are small structs of the cell's (face's) position, measure,
normal, the stage time and accessors of the state; their fields are read from
plain pointers and strides in the launch's argument struct, so no Kokkos View
of the solver's type crosses the boundary.

## Step graphs, MPI and restarts

- **Step graphs.** A plugin's kernel is enqueued on the default execution space
  instance, so a CUDA step graph captures it like the solver's kernels, and it
  receives the device gate of `gated::Scope` (kernels under a stopped gate
  return at once) and the stage time as a device pointer. Plugin code on the
  step path must only enqueue: no fence, no copy to the host, no allocation.
  `StepGraphGuard` fails the tests of a plugin that does.
- **MPI.** Every rank loads the plugins; a failure on any rank fails every rank
  (one collective flag), so no rank waits in a collective for a rank that
  stopped. Sources, boundaries and SGS models act on a rank's own cells and
  faces, so a plugin whose functor is a pure function of its arguments gives
  the same results on any number of ranks, bit for bit, like the built-in ones.
  Outputs get the solver's communicator (`MPI_Comm_c2f`, so the plugin's
  MPI headers need not be the solver's) for their own reductions.
- **Restarts.** Plugins hold no solver state: their functors are constant after
  setup, and a restart loads them again from the input it records. Provenance
  (the run log's start record and every output's run block) records each
  plugin's path, name, version and SHA-256 as a file read, so a run states
  which plugin build made it. A stateful plugin (an output hook that
  accumulates) keeps its own files.

## Cost

Without plugins: one empty check per stage on the host per extension point,
nothing on the device; the solver's kernels are the same code, so the results
are bitwise those of a build without this feature.

With plugins: one host virtual call and one kernel launch per plugin extension
per stage (a few microseconds on a GPU, captured into the step graph like the
built-in sources), and the kernel's memory traffic: a source reads the state
and writes the right-hand side of each cell once, as each built-in source
kernel does. The functor itself is inlined, so it costs what the same code
built into Mallard would.

The executables export their symbols for the plugins: a larger dynamic symbol
table (load time only), no change to code generation.

## Alternatives rejected

- **Function pointers or virtual functions on the device**: not possible across
  libraries on CUDA and HIP, and forbidden by SYCL (table above).
- **Expressions instead of plugins** ([[sources]] already compiles them for the
  device): plugins are for what expressions cannot say (loops over data
  tables, models with internal iterations, external libraries) and for code
  shared between groups as a library.
- **Plugins linking their own Kokkos**: two runtimes, the plugin's uninitialized.
- **A C ABI for the registry** (function tables of C types): every extension
  point needs typed C++ functors for its kernels anyway, so the plugin is C++
  built with Kokkos's flags; a C registry would add a translation of every type
  and no compatibility, since the standard library and Kokkos are pinned
  already.
- **A plugin search path** (`MALLARD_PLUGIN_PATH`): an environment variable
  would make the input's meaning depend on the environment; a path in the input
  is the record.

## Slices

1. Infrastructure: `include/mallard/plugin.h`, loading and the ABI check,
   `Registry`, `Keys`, provenance, `Mallard::plugin<dim>d` in the CMake package,
   and source terms; an example plugin built against an install in CI.
2. Boundary conditions.
3. SGS models.
4. Outputs (`[[plugin_outputs]]`).
5. Boundary conditions that read the interior, and gas mixtures' boundary
   conditions with their composition.

Each slice builds and passes on its own; GPU CI covers each, since every one
adds device code.
