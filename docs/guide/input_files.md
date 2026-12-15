# Input files

Everything about a run is in one [TOML](https://toml.io) file, read by

```sh
mallard -i input.toml [Kokkos options]
```

Kokkos options such as `--kokkos-num-threads=8` (CPU threads) or
`--kokkos-device-id=1` (which GPU) follow the input file. `mallard --version`
prints the version and `mallard --help` the usage. Errors in the input stop
the run before it starts, with the file name, the key and, for options, the
accepted values.

The quickest way to a working input is a template: `mallard list templates`
shows them, and `mallard new cylinder` creates a directory with the input,
the scripts that generate its mesh, run it and plot the results, and a README
([First simulation](../tutorials/first_simulation.md#7-templates)). The input is the
example's, with a comment above each table that links to its keys.

## Anatomy of an input

Each table configures one part of the problem. This is the complete input of
the Sod shock tube (`examples/sod/input.toml`), slightly shortened:

```toml
[run]                           # when to stop, how large the steps are
t_stop = 0.2
cfl = 1.0

[mesh]                          # a generated 200 x 4 strip
type = "cartesian"
Nx = 200
Ny = 4
Lx = 1.0
Ly = 0.02

[physics]                       # Euler equations, calorically perfect gas
type = "euler"
gamma = 1.4
p_ref = 1.0
T_ref = 1.0
rho_ref = 1.0

[initialize]                    # the state at t = 0, as expressions in x, y, z
type = "analytical"
rho = "x < 0.5 ? 1.0 : 0.125"
u = ["0.0", "0.0"]
p = "x < 0.5 ? 1.0 : 0.1"

[[boundaries]]                  # one entry per boundary zone (here all four sides)
name = "left"
type = "symmetry"
# ... right, top, bottom alike

[numerics]
riemann_solver = "HLLC"

[numerics.face_reconstruction]  # fifth-order TENO-E
type = "TENO"
order = 5

[[write_data]]                  # snapshots for ParaView (VTKHDF)
prefix = "solut/sod"
time_interval = 0.02
fields = ["RHO", "U_X", "P", "T"]
```

| Table | Required | Topic |
|---|---|---|
| `[run]` | yes | [Time step](numerics.md#time-step): `cfl` or `dt`, and a [stop condition](running.md#stop-conditions) |
| `[mesh]`, `[[mesh.curved]]`, `[[periodic]]` | yes | [Meshes](meshes.md) |
| `[physics]` | yes | [Physics](physics.md); gas mixtures: [Thermochemistry](thermochemistry.md) |
| `[initialize]` | yes | [Initialization and restarts](initialization.md) |
| `[[boundaries]]` | unless the mesh is fully periodic | [Boundary conditions](boundary_conditions.md) |
| `[numerics]` and its subtables | no | [Numerics](numerics.md) |
| `[chemistry]`, `[radiation]` | no | [Thermochemistry](thermochemistry.md) |
| `[les]`, `[les.combustion]` | no | [Large-eddy simulation](les.md) |
| `[source]`, `[[sponges]]` | no | [Sources and sponges](sources.md) |
| `[regions]` | no | [Named regions](geometry.md#named-regions), used by `[[sources]]`, `[[sponges]]` and `[[probes]]` |
| `[[write_data]]`, `[output]` | no | [Output](output.md) |
| `[[probes]]`, `[[forces]]`, `[integrals]` | no | [Probes and monitors](probes.md) |
| `[particles]` | no | [Particles](particles.md) |
| `[statistics]` and its subtables | no | [Statistics](statistics.md) |
| `[parallel]` | no | [Running in parallel](parallel.md) |

Regions that several tables use (inline, or named once in `[regions]`), and
probe points and curves, are on [Geometry](geometry.md).

Double brackets (`[[boundaries]]`) are TOML arrays of tables: repeat them, one
entry each. Every key, with its default, is in the
[input reference](../input.md).
Tables, arrays and inline tables nest at most 64 levels deep (a key of a
top-level table is at level 2); deeper input is an error, not a crash.

## Numbers, vectors and expressions

- **Numbers.** Integers are accepted wherever a real number is expected
  (`cfl = 1` works).
- **Vectors** have one component per spatial dimension: `u = [1.0, 0.0]` in
  the 2D solver, `u = [1.0, 0.0, 0.0]` in the 3D one (the dimension is fixed
  when Mallard is built, see [Installation](https://matthewbonanni.github.io/mallard/docs/installation/)).
- **Expressions.** Initial states, boundary states, sources, sponges, regions
  and probe curves can be strings of `x`, `y`, `z` (0 in 2D) and, where noted,
  the time `t`: `"x < 0.5 ? 1.0 : 0.125"`, `"exp(-((x - 1)^2 + y^2) / 0.01)"`.
  One language, with local variables, conditionals and loops, serves every
  section: see [Expressions](expressions.md).
- **Units.** Plain numbers are in SI units (Pa, K, m, s, kg), and any
  dimensional number can instead be written with its unit, as a string:
  `p = "1 atm"`. See [Units](units.md).

## Units

Units of input values and how to write them: [Units](units.md).

## Expressions

One language, kexpr, serves every key that takes an expression: its
variables, operators, functions, statements and loops are on the
[Expressions](expressions.md) page.

## Inputs from older releases

Inputs keep working across releases. When a key is renamed, moved or
removed, the change goes through two steps:

1. **Deprecated** (at least one minor release): the old key is still read,
   and the run prints a warning that names the line, the new key and the
   release that will remove the old one.
2. **Removed**: the run stops with the same message.

`mallard check` lists both kinds, deprecated keys as warnings and removed
ones as errors.

In both steps, one command brings a file up to date:

```sh
mallard input upgrade old.toml > new.toml     # changes listed on stderr
mallard input upgrade --check old.toml        # exit status 1 if anything is out of date
```

It changes only the lines of those keys. A renamed key keeps its value and its
comment, a moved key goes to the end of its new table, a removed key is
commented out with a note, and a renamed option changes in place, also inside
inline tables. A file with nothing to change comes back unchanged, byte for
byte. When a renamed, moved or removed key is written as a dotted key
(`run.cfl = 1`) or in an inline table, the file is reformatted instead: its
comments are kept, its layout is not. Some renames depend on the case's
dimension, which the command reads from the mesh as a run does (a relative
mesh path starts from the working directory, so run it where you run the
case); when the mesh is not at hand, state it: `mallard input upgrade --dim 3 old.toml`. The command is tested on the input
files of every release (`tools/dev/check_upgrade_input.py`).

Keys and options changed so far:

| Old | New | Deprecated | Removed |
|---|---|---|---|
| `[numerics.face_reconstruction]` `basis_order = p` | `order = p + 1` (order of accuracy) | 0.2.0 | 0.2.0 |
| `basis_type`, `max_stencil_size_factor`, `quadrature_type`, `quadrature_order`, `quadrature_type_cell`, `quadrature_order_cell`, `quadrature_type_face`, `quadrature_order_face` (same table) | none: TENO-E sets them | 0.2.0 | 0.2.0 |
| `[physics]` `p_min`, `p_max` | none: pressures are not clipped | 0.2.0 | 0.2.0 |
| `[[write_data]]` `format = "tecplot"` | `"vtu"` | 0.2.0 | 0.2.0 |
| `[[write_data]]` `format = "hdf5"` (XDMF) | `"vtkhdf"` (the default), or `"xdmf"` for the same XDMF and HDF5 files ([which format](output.md#which-format)) | 0.9.0 | 0.10.0 |
| `[[boundaries]]` `type = "upt"`, `"p_out"`, `"extrapolation"` | `"inlet_state"`, `"outlet_pressure"`, `"outlet_extrapolation"` ([boundary conditions](boundary_conditions.md#inputs-from-older-releases)) | 0.9.0 | 0.10.0 |
| `[[boundaries]]` `type = "p_out_average"` | `"outlet_pressure"` with `average = true` | 0.9.0 | 0.10.0 |
| `[[boundaries]]` `type = "nscbc_inlet"`, `"nscbc_outlet"` with `L`, `sigma`, `beta`, `sigma_T`, `sigma_t` | `"inlet_state"`, `"outlet_pressure"` with `nscbc = { L, sigma, ... }` | 0.9.0 | 0.10.0 |
| `[[mesh.curved]]` `shape` | `type`: the zone lies on a [surface region](geometry.md#regions); `"sphere"` and `"cylinder"` (3D) get `filled = false`, their surface | 0.9.0 | 0.10.0 |
| `[[write_data]]` `geometry = "<zone>"` | `region = "<zone>"`, and `geometry = "all"` becomes `region = "domain"` ([any region](output.md#snapshots-of-regions)) | 0.9.0 | 0.10.0 |
| `[mesh]` `periodic = ["x", "z"]` | `[[periodic]]` `zones = ["left", "right"]` and `zones = ["back", "front"]` (`y`: `bottom`/`top`, `theta`: `start`/`end`); `[initialize.mesh]` `periodic` likewise becomes `[[initialize.periodic]]` | 0.9.0 | 0.10.0 |
| `[[write_data]]` `variables`, `[[probes]]` `variables` | `fields`, as `[statistics]` names them ([`mallard list fields`](cli.md#mallard-list-fields)) | 0.10.0 | 0.11.0 |
| `[numerics]` `preset = "robust"`, `"accurate"` | `"second_order"`, `"high_order"`: presets are named by their order ([presets](numerics.md#presets)) | 0.10.0 | 0.11.0 |

Before 1.0, names an input gives that a release makes stricter are not
deprecated first: the run stops with an error naming the line and the new
form, and `mallard input upgrade` rewrites them with their references. In
0.11.0, `[[particles.quantities]]` names became uppercase field names, like
`RHO` and `U_X`: `name = "turns"` becomes `"TURNS"`, and so do the
expressions of quantities and of `[[particles.probes]]` `fields` that read it.
A name whose uppercase form is a particle variable (`"t"`, `"x"`) is listed
for renaming by hand. The names of monitored values and output columns
became uppercase too: `integrals_kinetic_energy` is `integrals_KINETIC_ENERGY`,
`forces_cylinder_Fx_pressure` is `forces_cylinder_F_X_PRESSURE`, a probe's
`outlet_mean_T` is `outlet_MEAN_T` (the probe's name stays as written) and
`convergence_converged` is `convergence_CONVERGED`. `mallard input upgrade`
rewrites them in `[[triggers]]` `when` and `do`, `[statistics.convergence]`
`signals` and `[[probes]]` `spectra.fields` (`mean_P` becomes `MEAN_P`);
the lowercase names are input errors that name the uppercase ones.

A changed default is not a deprecated key, and `mallard input upgrade`
leaves the file as it is: it only prints a note, which does not change the
exit status of `--check`. In 0.10.0 the default without a `[numerics] preset`
or `[numerics.face_reconstruction]` became the `high_order` preset, not first
order; add `[numerics.face_reconstruction]` `type = "FO"` to reproduce older
first-order results. Before 1.0, these rules keep old inputs running, not
their results identical.

Changes before 0.9.0 were not deprecated first. Since 0.9.0, every rename
of a key or option that a release shipped appears in this table and in `src/common/input_upgrade.cpp`, which is the
source of truth. A test fails if a key is removed without a deprecation
period.

## Unknown and unused keys

Every key in the file must be one the run reads. A misspelled key, a key in
the wrong table, or one the chosen settings do not use (for example
`[numerics.face_reconstruction] order` with `type = "MUSCL"`) stops the run,
listed with its line and the closest key Mallard looked for:

```text
error E-KEY-UNUSED: input.toml: keys that are unknown or unused with these settings (mallard check lists them all):
  line 8: mesh.Nyy (did you mean mesh.Ny?)
  line 11: mesh.t_stop (did you mean run.t_stop?)
  docs/guide/check.md#e-key-unused
```

When another error stops the setup first, a run lists the keys with a
suggestion under it as possible misspellings (`mallard reactor` checks its
input the same way). `mallard check`, `mallard list keys` and `mallard input
resolve` then report only the keys Mallard does not know: not in the key catalog
(`docs/input-keys/`, which `mallard list keys` lists), named like none of its
keys, and not a species or data column of a table such as `Y` or `units`, so
that the valid keys of the sections the setup did not reach are not reported.

When the errors that stop the setup are all of independent entries (a
`[[boundaries]]` or `[[write_data]]` entry, or zones no entry covers),
`mallard check` sets up again without them (a failed boundary entry, or an
uncovered zone, as a symmetry plane), until the setup ends or stops on another
error, and reports the errors of the sections after them too. If it ends, the
keys it did not read are reported as after a complete setup.

## Error messages

An error in the input names the file, the line and the key, says what is
wrong, lists the accepted values or the closest one, says what to do, and
links the docs that explain the key; `mallard check` reports it the same way:

```text
error E-INPUT: input.toml: line 6: mesh.Nx: is 16 (a float), but must be a non-negative integer. Write it without a decimal point: 16. See docs/input.md#mesh.
  docs/guide/check.md#e-input
error E-INPUT: input.toml: line 20: boundaries[name = "inlet"].type: "wall" is not accepted (did you mean "wall_adiabatic", "wall_heat_flux" or "wall_isothermal"?). Accepted values: ... See docs/input.md#boundaries.
  docs/guide/check.md#e-input
```

A value of the wrong type is always an error, never replaced by the default.
Errors during the run name the step, the time and the cells or faces involved
(see [Divergence](running.md#divergence)).

## Checking an input

`mallard check` and its report (diagnostics, JSON, resolution, the case view): [Checking an input](check.md).

## The resolved input

An input sets the keys that matter for its case; the run uses many more, at
their defaults or as a [numerics preset](numerics.md#presets) fills them.
`mallard input resolve` writes the input as the run uses it:

```sh
mallard input resolve input.toml > full.toml
```

`full.toml` has every key the setup reads, each with the value the run takes:

- defaults and the keys of a preset written out, renamed keys under their new
  names ([inputs from older releases](#inputs-from-older-releases));
- quantities with a unit as plain numbers in the key's units (`t_stop = "1 min"`
  becomes `t_stop = 60.0`), and numbers written so they read back exactly;
- keys sorted, comments dropped.

Keys the setup does not read are left out, and so are tables the input leaves
out, since a table's presence can turn a feature on (`[integrals]`,
`[statistics]`). A key whose
absence is a choice of its own (one of alternative keys such as `X` and `Y`, a
`[[write_data]]` `format` the build picks) stays absent too. `mallard -i
full.toml` runs bitwise the same as `input.toml`, and resolves to `full.toml`
again, so comparing two resolved inputs (`diff`) shows every setting in which
two runs differ.

The setup reads every key in its input phase, before the mesh, so `mallard
input resolve` runs that phase alone: it takes a fraction of a second on any
mesh and needs no mesh file (without one, `--dim 2` or `--dim 3` says which
solver reads the input). What only the mesh can show, such as a boundary zone
the mesh lacks or a probe outside the domain, is for `mallard check`. With
`--format json` it writes the resolved input as a string with the numerics
preset as the run block records it (`preset`) and the Preset row of `mallard
check` (`preset_summary`), both `null` without a preset:

```sh
mallard input resolve input.toml --format json
```

Every output file's [run block](output.md#run-block) holds the same text,
`input.resolved`, next to the input file's own text: the results of a run carry
the input that reproduces them. The resolved input, the [key catalog](../design/documentation.md#the-key-catalog) and
the preset's keys in the run block are all made from the same record, the
setup's accessors, so they cannot disagree.

## The other commands

Every command's options, examples and exit status: [Command line](cli.md).

| Command | Purpose | Guide |
|---|---|---|
| `mallard input upgrade old.toml` | Rewrites renamed, moved and removed keys of an input from an older release | [Inputs from older releases](#inputs-from-older-releases) |
| `mallard input resolve input.toml` | The input as the run uses it, every key explicit | [The resolved input](#the-resolved-input) |
| `mallard files input.toml` | The input and every file its setup reads (mesh, mechanisms, tables, probe points, restart), with sizes and, with `--sha256`, hashes: what to copy to run the case elsewhere | [Command line](cli.md#mallard-files) |
| `mallard reactor -i input.toml` | 0D constant-volume reactor with the solver's chemistry; chemistry benchmarks | [Thermochemistry](thermochemistry.md#0d-reactors-mallard-reactor) |
| `mallard mesh convert IN OUT.h5` | Gmsh file, or the mesh of an input file, to Mallard's HDF5 mesh format (builds with HDF5) | [Meshes](meshes.md#hdf5-meshes-for-large-runs) |
| `mallard table check FILE` | Checks a flamelet table as a run reads it and summarizes it, as text or JSON (builds with HDF5) | [Tabulated chemistry](flamelet.md#checking-a-table-mallard-table-check) |
| `mallard test` | The unit and regression tests: `mallard-test2d` and `mallard-test3d` (`build/test/mallard-test2d`), from a build or an install tree; `--dim 2\|3` runs one | [Installation](https://matthewbonanni.github.io/mallard/docs/installation/) |

The Python scripts in `tools/` prepare meshes and restart files and post-process
output; [Tools](https://matthewbonanni.github.io/mallard/docs/tools/) lists them.
