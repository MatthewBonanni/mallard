# Python

The Python package `mallard` reads every file Mallard writes or reads into numpy
arrays, and runs Mallard's commands as functions. Use it for your own analysis
in scripts and notebooks: plots, time histories, comparisons with references,
anything ParaView is not the right tool for. It does not reimplement the
formats: `mallard.open` goes through the solver's own reader, compiled into a
library, `libmallard2d` or `libmallard3d`, so the package reads a file exactly
as `mallard info` does, and `mallard.post.extract` runs `mallard post extract`
itself. Its only dependency is numpy; xarray is optional, for
[`File.to_xarray()`](#xarray).

```python
import mallard

f = mallard.open("solut/sod.vtkhdf")
rho = f.read_all("RHO")                       # (11, 800): every snapshot
x = f.geometry().vertex_averages()[:, 0]      # where each cell is
```

Every function and class: [Python API](python_api.md). With the solver
bindings, the package also runs cases in the Python process, step by step
([Running cases](#running-cases)); the [C++ API](cpp_api.md) is the same from C++.

## Installing

From PyPI, in Python 3.10 or newer, either of two distributions installs the
package:

```bash
uv pip install mallard-solver    # Mallard: the solvers, mallard, and this package
uv pip install mallard-python    # this package alone, to read output
uv pip install "mallard-python[xarray]"   # with xarray, for File.to_xarray()
```

(`uv pip install mallard-solver` works as well, in a uv environment; `uv tool install mallard-solver`
installs only the commands, in an environment of their own, as the
[installation guide](../installation.md) does.) Both are wheels for Linux (x86-64 and arm64,
glibc 2.28 and newer) and macOS 14 and newer (Apple silicon), and need no
compiler. `mallard-python` carries `libmallard2d` and `libmallard3d` (HDF5
and zlib included), so it reads every file Mallard writes with nothing else
installed. `mallard-solver` adds the solvers and the commands `mallard`,
`mallard2d` and `mallard3d`, so the quickest way to run a case is

```bash
uv pip install mallard-solver
mallard new sod && cd sod && mallard -i input.toml
```

Its solvers run on one node: CPU only (OpenMP on Linux, Kokkos' Threads on
macOS), without MPI, with HDF5, CGNS and zlib. On x86-64 they are built twice,
and the commands run the x86-64-v3 build (AVX2 and FMA, most x86-64 CPUs since
2015) where the CPU has it; `MALLARD_CPU=baseline` runs the generic one. For
several nodes or GPUs, use the [container, the portable binaries or
Spack](../installation.md). `mallard-solver` also carries Mallard's examples,
mechanisms and templates, the directory the other installs call
`MALLARD_SHARE`; [`mallard.share()`](python_api.md) gives it:

```bash
export MALLARD_SHARE=$(python -c 'import mallard; print(mallard.share())')
cp -r $MALLARD_SHARE/examples $MALLARD_SHARE/mechanisms .
```

The [commands](#running-commands) run the `mallard` first on `PATH`, and read
with the library next to it, of the same release, before the wheel's.

### NVIDIA GPUs

On Linux (x86-64 or arm64, glibc 2.28 and newer) with an NVIDIA GPU, the
`cuda` extra of `mallard-solver` adds the solvers built for it:

```bash
uv tool install "mallard-solver[cuda]"    # or, in a uv environment: uv pip install "mallard-solver[cuda]"
mallard new sod && cd sod && mallard -i input.toml    # runs on the GPU
```

It installs the wheel `mallard-solver-cuda13` (the package `mallard_cuda`),
and the commands `mallard`, `mallard2d` and `mallard3d` then run its solvers
in place of the CPU ones wherever the NVIDIA driver finds a GPU; where it
does not (a login node, `CUDA_VISIBLE_DEVICES=`), they say why and run the
CPU solvers. The GPU solvers are CUDA 13 builds that carry PTX alone (for
compute_80), not machine code, to keep the wheel under PyPI's size limit: they
run on every NVIDIA GPU from the A100 on (A40 and RTX 30xx, L40S and RTX 40xx,
H100 and GH200, and newer), and the driver compiles them for the GPU at the
first run and caches the result in `~/.nv/ComputeCache`, so later runs start
at once (raise `CUDA_CACHE_MAXSIZE` if the cache is too small to keep it). The
[`:cuda` container](../installation.md#container) carries machine code for
sm_80, 86, 89 and 90 instead. The CUDA runtime is linked in, so the wheel
needs nothing from NVIDIA but the driver: **R580 or newer** (`nvidia-smi`
prints its version).

The GPU solvers carry MPICH's library, so they run on one node as they are:
one process on one GPU. Across GPUs and nodes, load an MPI of the MPICH family
(MPICH, Cray MPICH, Intel MPI, MVAPICH) with `module load` and start `mallard`
with its launcher (`srun`, `mpiexec`), as with the
[portable binaries](../installation.md#portable-binaries). Ranks exchange
halos through host memory: for GPU-aware MPI or NCCL, use the container,
[Spack](../installation.md#spack) (`+cuda +nccl`) or a source build.

Every installer but the [portable binaries](../installation.md#portable-binaries)
also installs the package with Mallard, so `import mallard` works after its usual
command:

| Installer | Command | Opt out |
|---|---|---|
| [Container](../installation.md#container) | `docker run --rm -v "$PWD:/work" ghcr.io/matthewbonanni/mallard python3 script.py` | |
| [Spack](../installation.md#spack) | `spack install mallard && spack load mallard` | `~python` |
| [From source](../installation.md#from-source) | `cmake --install build`, then `uv pip install PREFIX/share/mallard/tools` | `-DMallard_ENABLE_PYTHON=OFF -DMallard_ENABLE_LIBRARY=OFF` |

The package is `tools/mallard` of the Mallard repository
(`share/mallard/tools/mallard` of an install; its distribution name, for uv,
is `mallard-python`). A build writes its library,
`build/src/libmallard2d.so` (`.dylib` on macOS), next to `build/src/mallard`,
and `cmake --install` installs it in `PREFIX/lib`; a build with
`-DMallard_DIM=3` gives `libmallard3d`, and either reads the output of both
dimensions. From a build or an install, add the package to a Python
environment with [uv](https://docs.astral.sh/uv/):

```bash
uv venv && uv pip install -e tools        # in the repository
uv pip install PREFIX/share/mallard/tools  # from an install
```

`-e` (editable) keeps the package in the repository, so it follows `git pull`.
`-DMallard_PYTHON_INSTALL_DIR=DIR` makes `cmake --install` also copy the
package into `DIR`, a `site-packages` directory of your Python (the containers
and Spack install it this way). The package looks for the `mallard` executable
on `PATH` and for its library next to it (or in `../lib`); two environment
variables say where they are otherwise:

| Variable | Default | What |
|---|---|---|
| `MALLARD_EXECUTABLE` | `mallard` on `PATH` | The executable the commands run, and next to which the library is looked for |
| `MALLARD_LIBRARY` | next to the executable, then in `../lib`, then the wheel's | The library, or both libraries separated by `:` |

The package is versioned with Mallard (`mallard.__version__`), and a build
checks that they match. Use the package of the same checkout or install as the
library.

## Quick start

The [Sod shock tube](https://matthewbonanni.github.io/mallard/docs/examples/#sod)
runs in about a second and writes a VTKHDF series:

```bash
mallard new sod sod && cd sod && mallard -i input.toml
```

```python
import mallard

f = mallard.open("solut/sod.vtkhdf")
f                  # <mallard.File solut/sod.vtkhdf: snapshot, VTKHDF, 11 snapshots>
list(f.fields)     # ['P', 'RHO', 'T', 'U_X']
f.fields["RHO"]    # Field(name='RHO', components=1, units='kg m-3', long_name='density', location='cell')
f.times            # array([0.  , 0.02, 0.04, ..., 0.2 ])
f.read("RHO")      # the last snapshot: (800,)
f.read("RHO", 0)   # the first
f.read_all("RHO")  # (11, 800)

g = f.geometry()
g.points.shape, g.n_cells    # ((1005, 3), 800)
centers = g.vertex_averages()
```

![Density of each snapshot of the Sod shock tube along the tube, and its history at x = 0.8, read with the Python package](../images/guide/python-sod-light.svg#gh-light-mode-only)
![Density of each snapshot of the Sod shock tube along the tube, and its history at x = 0.8, read with the Python package](../images/guide/python-sod-dark.svg#gh-dark-mode-only)

The figure is [`tools/docs/python.py`](../../tools/docs/python.py): the rows of
cells along the tube from `vertex_averages()`, every snapshot from one
`read_all`.

## Reading files

`mallard.open(path)` takes any file Mallard writes or reads and returns a
`File`. Its attributes are what `mallard info FILE --format json` prints:

| Attribute | What |
|---|---|
| `kind` | `"snapshot"`, `"probe"`, `"table"`, `"restart"` or `"mesh"` |
| `format`, `version`, `precision`, `compressed` | The format (`"VTKHDF"`, `"VTU"`, `"PVD series index (VTU snapshots)"`, ...), its [format version](output.md#formats-and-compatibility), `"double"` or `"single"`, and compression |
| `fields` | `{name: Field}`: each field's `components`, `units`, `long_name` and `location` (`cell`, `point`, `column`) |
| `snapshots`, `times` | Each snapshot's `t`, `step`, `file`, `run_id` and [snapshot block](output.md#snapshot-metadata) (`block`); their times |
| `mesh` | Cell and point counts, cell types, bounds, boundary and cell zones |
| `global_order` | Whether cell values are in the global cell order of the run's mesh |
| `run` | The [run block](output.md#run-block) of the run that wrote the file: code, build, resolved input, mesh, `run_id` |
| `notes` | What a reader should know about the file: no units, written before a format change, ... |

### Values

`f.read(field, snapshot=-1)` gives a field at one snapshot, `f.read_all(field)`
at every one; `snapshot` counts from 0 in time order, and from the end when
negative. Scalars come as `(n,)`, vectors (`U`, `VORTICITY` in 3D,
`TRACTION_PRESSURE`) as `(n, 3)`, with z zero in 2D; `read_all` adds a first
axis of snapshots. Values are float64 whatever precision wrote them. `f["P"]`
is `f.read("P")`.

```python
u = f.read_all("U_X")            # (11, 800)
mean_u = u.mean(axis=0)          # the mean over the snapshots, cell by cell
```

The order is the file's: the order of `f.geometry()`, so values and cells line
up. Files with `global_order` (restart files, VTKHDF and XDMF snapshots of the
whole mesh) are in the global cell order of the run's mesh, the same on any
number of ranks, and two such files of a run compare cell by cell. VTU pieces
and [region snapshots](output.md#snapshots-of-regions) are in their own order.

### Geometry

`f.geometry(snapshot=-1)` gives the cells the values are on: `points` `(n, 3)`,
and each cell's points `connectivity[offsets[i]:offsets[i + 1]]` with its
[VTK cell type](https://vtk.org/doc/nightly/html/vtkCellType_8h.html) in
`types`. `vertex_averages()` places each cell for a plot. To draw the cells,
for instance with matplotlib:

```python
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

g = f.geometry()
cells = [g.points[g.connectivity[a:b], :2] for a, b in zip(g.offsets[:-1], g.offsets[1:])]
fig, ax = plt.subplots()
ax.add_collection(PolyCollection(cells, array=f.read("P"), cmap="viridis"))
ax.autoscale()
ax.set_aspect("equal")
```

Probe files give their points (and their cells: a curve's lines, a surface's
polygons). Restart files and tables hold no geometry, and say so: open the
run's mesh file for a restart file's cells, and read a table's `x`, `y`, `z`
columns.

### Every format

| Files | `kind` | What `read` gives |
|---|---|---|
| `PREFIX.vtkhdf`, `PREFIX.vtkhdf.series` and `PREFIX_<step>.vtkhdf` (`series = false`) | `snapshot` | Cell values of each snapshot |
| `PREFIX.pvd` and `.pvtu`, `.vtu` | `snapshot` | Cell values; a `.pvtu`'s pieces one after the other |
| `PREFIX.xmf` (XDMF output), `PREFIX_<step>.h5` | `snapshot` | Cell values; the geometry from `PREFIX_mesh.h5` |
| Region and boundary snapshots (`region =` in `[[write_data]]`) | `snapshot` | The region's cells, in their own order |
| `<prefix>_<step>.restart`, compressed too | `restart` | The conservative variables: `RHO`, `RHOU_X`, ..., `RHOE`, `RHOY_<species>`, and `[statistics]` sums |
| Probe `.h5`, `.vtkhdf`, `.pvd` of `.vtp` | `probe` | The samples at each time: `(n_points,)` per snapshot |
| `.csv`: probes, reductions, forces, integrals, spectra | `table` | A column's rows of one time (`read`) or all of them (`read_all`) |
| Mesh files: `.msh`, `.cas`, `.cgns`, Mallard HDF5 meshes, OpenFOAM cases | `mesh` | No values; the geometry |

Files whose write did not finish (`NAME.partial`) are refused, as by every
reader. Files of earlier releases open as
[Formats and compatibility](output.md#formats-and-compatibility) says, and
`notes` tells how their steps and runs were found.

### Restart files and meshes

```python
r = mallard.open("solut/restart_000400.restart")
r.fields.keys()                    # dict_keys(['RHO', 'RHOU_X', 'RHOU_Y', 'RHOE'])
u = r.read("RHOU_X") / r.read("RHO")
m = mallard.open("cylinder.msh")   # a mesh file: m.geometry(), m.mesh["boundary_zones"]
```

A mesh file is read by the library of its dimension: `mallard.open(path, dim=3)`,
or each library found in turn. Output files are read by either.

### xarray

`f.to_xarray()` gives the file as an [xarray](https://docs.xarray.dev)
`Dataset` (with `uv pip install "mallard-python[xarray]"`): one variable per
field, over the dimensions `time` and `cell` (`point` for probe files), plus
`component` (`x`, `y`, `z`) for vectors, with the `units` and `long_name` the
file records as CF attributes. The coordinate `time` holds the snapshots'
times and `step` their steps; a table's columns are variables over `row`.
`fields=["RHO", "U"]` keeps some fields.

```python
ds = mallard.open("solut/sod.vtkhdf").to_xarray()
ds["RHO"]                          # (time: 11, cell: 800), units 'kg m-3', long_name 'density'
ds["RHO"].sel(time=0.1, method="nearest")
ds["RHO"].mean("time")             # the mean over the snapshots, cell by cell
```

The values are those of `read_all`, without a copy, so the memory pitfall
below applies. The cells carry no coordinates: place them with
`f.geometry().vertex_averages()`. Mesh files hold no values, and raise
`ValueError`.

## Probes, monitors and statistics

Probes, forces, integrals and spectra write CSV tables or probe files
([Probes and monitors](probes.md)); statistics are fields of snapshots and
restart files ([Statistics](statistics.md)). The
[measuring tutorial](../tutorials/measuring.md) writes all of them; in its run
directory:

```python
import mallard

forces = mallard.open("forces_cylinder.csv")
t = forces.read_all("t")                                # every row
lift = forces.read_all("F_Y_PRESSURE") + forces.read_all("F_Y_VISCOUS")
forces.fields["F_Y_PRESSURE"].units                      # 'kg s-2': per unit depth, in 2D

wake = mallard.open("probe_wake.csv")                   # one row per time of the point probe
v = wake.read_all("U_Y")                                # (n_times,)

box = mallard.open("probe_box_reductions.csv")
mass = box.read_all("INTEGRAL_RHO")                     # the mass in the control volume

stats = mallard.open("solut/box.vtkhdf")                # the box's cells at the end
mean_u = stats.read("MEAN_U_X")
uu = stats.read("COV_U_X_U_X")
stats.snapshots[-1].block["statistics"]                 # {'average_start': 60.0, 'average_end': 200.0, 'samples': ...}
phases = [stats.read(f"PHASE_{k}_U_Y") for k in range(8)]
```

A table's `read_all(column)` is the whole column; `read(column, k)` the rows of
its `k`-th time (a curve probe writes one row per point and time). Probe HDF5
and VTKHDF files hold the samples of each time as a snapshot:
`read_all("P")` is `(n_times, n_points)`, and `geometry().points` where they
are. A table continued by several runs (restarts) holds the rows of each, and
each snapshot's `run_id` says which run wrote it.

## Run records and run directories

```python
records = mallard.run_record(".")      # mallard.jsonl, or the file [output] run_log names
start = records[0]                     # the run block, placement, setup times
progress = [r for r in records if r["type"] == "progress"]
cfl = [r["cfl"] for r in progress]
end = records[-1]                      # end["outcome"]: 'finished', 'stopped', 'diverged', ...
written = [r["path"] for r in records if r["type"] == "output"]

mallard.run_files(".")                 # the run's output files: series indexes, restart, probe and CSV files
```

Each record is a dict, as the [run record](output.md#run-record-mallardjsonl)
describes it. A run that restarted appends to the record, so `start` records
divide it into the runs that wrote it.

## Running commands

Mallard's commands are functions that run the `mallard` executable and return
its JSON report as a dict. Their keyword arguments are the command's options,
as `mallard COMMAND --help` lists them: `fields=["RHO", "P"]` is
`--fields RHO,P`, `latest=True` is `--latest`, `input="case.toml"` is `-i case.toml`.

```python
report = mallard.info("solut/sod.vtkhdf")                 # as mallard.open(...).contents, with min and max

d = mallard.diff("a/solut/flow.vtkhdf", "b/solut/flow.vtkhdf")
d["result"], [(f["name"], f["relative"]["linf"]) for f in d["fields"]]

out = mallard.post.extract("solut/flow.vtkhdf", region="domain", fields=["RHO"],
                           reductions=["integral"], latest=True, output="extract")
mallard.open(out["written"][0]["path"])                  # the file it wrote

derived = mallard.post.derive("solut/flow.vtkhdf", ["MACH", "Q_CRITERION"], latest=True)
mallard.open(derived["written"][0]["path"]).read("MACH")

avg = mallard.post.average("solut/flow.vtkhdf", times="40:80", fields=["U_X", "U_Y", "P"], favre=True)
mallard.open(avg["written"][0]).read("RMS_U_X")         # avg["window"], each snapshot's weight

conv = mallard.post.convergence(["coarse", "medium", "fine"], quantity="forces_cylinder:F_X_PRESSURE")

sig = mallard.post.signal("solut/probe_wake_point.csv", "U_Y", times="60:", strouhal="1,0.2")
sig["spectrum"]["peak"]["St"], sig["statistics"]["mean"], sig["statistics"]["mean_ci"]

mallard.report("runs/cylinder")["report"]                # rebuilds runs/cylinder/report.html
archive = mallard.pack("runs/cylinder", output="cylinder.tar.gz", with_outputs="all")
archive["rerun"]["command"], [f["path"] for f in archive["files"] if f["role"] == "output"]
check = mallard.pack("cylinder.tar.gz", verify=True)     # check["result"]: 'ok' or 'differs'
```

`nprocs=4` runs a command on four MPI ranks (`mpirun -n 4`, or the launcher
`mpirun=` names), `threads=8` sets `--kokkos-num-threads`, and `cwd=` the
directory it runs in. A command that fails raises `mallard.CommandError`, with
its exit status, output and error message; `mallard.diff` and
`mallard.post.convergence` return differences beyond tolerance and diverging
quantities as results (`d["exit_status"]` is 1), since those are their
verdicts, and so does `mallard.pack(archive, verify=True)` with the files that
differ from the archive's manifest. `mallard.command` runs any other command that has `--format json`:
`mallard.command("check", "input.toml")`, `mallard.command("list", "fields", "input.toml")`.

## Tutorial: a case from Python

One script, [`examples/api/tutorial.py`](../../examples/api/tutorial.py),
builds the [Sod shock tube](https://matthewbonanni.github.io/mallard/docs/examples/#sod)
in code, checks it, runs it with callbacks and reads its fields as NumPy
arrays, then runs again on two processes. It takes about a second, and is the
[C++ tutorial](cpp_api.md#tutorial) in Python, with the same results.

### Installing

Running cases needs the solver bindings: build Mallard
[from source](../installation.md#from-source) with them (and MPI, for the last
step), then add the package to a Python environment with uv:

```sh
git clone https://github.com/MatthewBonanni/mallard.git && cd mallard
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKokkos_ENABLE_THREADS=ON \
      -DMallard_ENABLE_MPI=ON -DMallard_ENABLE_PYTHON_BINDINGS=ON
cmake --build build -j
uv venv && source .venv/bin/activate && uv pip install -e tools
export PATH=$PWD/build/src:$PATH        # mallard, and the library next to it
```

The containers and Spack install the bindings already
([Installing](#installing)).

### A first run

[`examples/api/first_run.py`](../../examples/api/first_run.py) runs an input
file as `mallard -i` does:

<!-- example: examples/api/first_run.py#all -->
```python
import sys

import mallard

case = mallard.Case.from_toml_file(sys.argv[1] if len(sys.argv) > 1 else "input.toml")
solver = mallard.Solver(case)
status = solver.run()  # setup, every step to the case's stop condition, the final output
print(f"{solver.step_count()} steps to t = {solver.time()} s")
sys.exit(status)
```

```sh
mallard new sod sod && cd sod
python3 ../examples/api/first_run.py input.toml
```

It prints the setup, the progress table and the summary of `mallard -i`, then
`... steps to t = 0.2 s`, and writes the same files bit for bit as
`mallard -i input.toml`.

### A case in code

`tutorial.py` writes the case itself. The session starts MPI and Kokkos for the
process; `session.rank()` lets the script print once, from rank 0:

<!-- example: examples/api/tutorial.py#imports -->
```python
import sys

import mallard
from mallard import config
```

<!-- example: examples/api/tutorial.py#session -->
```python
session = mallard.Session(sys.argv[1:])  # MPI and Kokkos; takes --kokkos-num-threads=N
root = session.rank() == 0               # print once, from rank 0
```

The case starts empty and gets each table from a typed config of
`mallard.config`: a keyword per key, a key with a unit taking a number in SI
units or `(value, unit)`, a key that takes an [expression](expressions.md) of
`x`, `y`, `t` a `config.Expression`. The probe `tube` integrates the density
and takes the largest pressure over the domain at every step, as the monitors
`tube_INTEGRAL_RHO` and `tube_MAX_P`:

<!-- example: examples/api/tutorial.py#case -->
```python
case = (mallard.Case.from_toml("")
        .set(config.Run(t_stop=(0.4, "ms"), cfl=0.8))
        .set(config.Mesh(type="cartesian", Nx=64, Ny=4, Lx=(1.0, "m"), Ly=(62.5, "mm")))
        .set(config.Physics(type="euler", gamma=1.4, p_ref=(1, "atm"), T_ref=(288.15, "K"), rho_ref=1.225))
        .set(config.Initialize(type="analytical", u=[0.0, 0.0],
                               rho=config.Expression("x < 0.5 ? 1.0 : 0.125"),
                               p=config.Expression("x < 0.5 ? 1e5 : 1e4"))))
for i, zone in enumerate(["left", "right", "bottom", "top"]):
    case = case.set(config.Boundaries(i, name=zone, type="symmetry"))
case = (case
        .set(config.Probes(0, name="tube", region="domain", fields=["RHO", "P"], reductions=["integral", "max"],
                           interval=1, reductions_file="tube.csv"))
        .set(config.WriteData(0, prefix="solut/tube", format="vtu", fields=["RHO", "U_X", "P"],
                              time_interval=(0.2, "ms"))))
```

`case.toml()` is the TOML this writes, which the run records: `mallard -i` on
it reruns the run.

### Checking it

`check()` sets the case up without running it, without writing a file: its
errors, the time step and the cost.

<!-- example: examples/api/tutorial.py#check -->
```python
report = case.check(log=lambda message: None)  # the report only, without the setup's console output
for d in report.diagnostics:
    if root:
        print(f"{d.level} {d.code}: {d.message}")
if not report.ok:
    sys.exit(1)
if root:
    print(f"dt {report.time_step.dt:.3g} s, {report.cost.cells} cells")
```

### Running it with callbacks

`on_step` runs after every step, here to keep the largest pressure;
`on_output` after each file written. `step()` returns `False` at `t_stop`:

<!-- example: examples/api/tutorial.py#run -->
```python
solver = mallard.Solver(case)
solver.setup()
mass0 = solver.monitor("tube_INTEGRAL_RHO").value
peak = []
solver.on_step(lambda s: peak.append(s.monitor("tube_MAX_P").value))
solver.on_output(lambda o: print(f"wrote {o.path} at t = {o.time:.3g} s"))  # on rank 0, which writes the files
while solver.step():
    pass
```

### Reading fields

`field()` gives each field on this rank's cells as a NumPy array of the
solver's own memory, without a copy (on a CPU build); monitors hold the values
over every rank:

<!-- example: examples/api/tutorial.py#fields -->
```python
rho = solver.field("RHO")                   # this rank's cells, in the solver's memory
x = solver.field("CENTROID")[:, 0]
volume = solver.field("VOLUME")             # cell areas in 2D, m^2
mass = solver.monitor("tube_INTEGRAL_RHO").value  # a monitor: over every rank's cells
share = (rho * volume).sum() / mass
if root:
    print(f"{solver.step_count()} steps to t = {solver.time():.3g} s; largest pressure {max(peak):.4g} Pa")
    print(f"mass {mass:.12g} kg/m, changed by {abs(mass - mass0) / mass0:.1e}")
    print(f"rank 0 of {session.size()} ranks holds {rho.size} cells, from x = {x.min():.3f} to {x.max():.3f} m, "
          f"and {100 * share:.1f}% of the mass")
```

`finish()` writes the final output and the summary, and returns the exit status
`mallard -i` would:

<!-- example: examples/api/tutorial.py#finish -->
```python
sys.exit(solver.finish())
```

```sh
cd .. && mkdir run && cd run && python3 ../examples/api/tutorial.py --kokkos-num-threads=2
```

prints, between the solver's own output,

```text
dt 1.67e-05 s, 256 cells
wrote solut/tube_000000.vtu at t = 0 s
35 steps to t = 0.0004 s; largest pressure 1.003e+05 Pa
mass 0.03515625 kg/m, changed by 0.0e+00
rank 0 of 1 ranks holds 256 cells, from x = 0.008 to 0.992 m, and 100.0% of the mass
wrote solut/tube_000001.vtu at t = 0.0002 s
wrote solut/tube_000002.vtu at t = 0.0004 s
```

and writes `solut/tube.pvd` for ParaView, which `mallard.open` also reads.

### On several processes

The same script runs under MPI, unchanged: every rank makes the same calls,
holds its share of the cells, and only rank 0 prints. It needs no mpi4py.

```sh
mpirun -n 2 python3 ../examples/api/tutorial.py --kokkos-num-threads=1
```

```text
35 steps to t = 0.0004 s; largest pressure 1.003e+05 Pa
mass 0.03515625 kg/m, changed by 0.0e+00
rank 0 of 2 ranks holds 128 cells, from x = 0.008 to 0.492 m, and 80.1% of the mass
```

The steps and monitors are those of one process; rank 0 holds the dense left
half of the tube. [Running cases](#running-cases) has the rest.

## Running cases

`mallard.Case`, `mallard.Session` and `mallard.Solver` run a case in the
Python process, as the [C++ API](cpp_api.md) does in a program: the same run as
`mallard -i input.toml`, with the same output, run log and results bit for bit,
stepped from Python, with its fields as arrays. They need the solver bindings,
an extension module of the package (`mallard._core2d`, `mallard._core3d`) that
the containers and Spack install; from source, configure with
`-DMallard_ENABLE_PYTHON_BINDINGS=ON`. The rest of the package works without
them, and loads them only when a case is built.

<!-- example: examples/api/guide.py#loop -->
```python
import mallard

mallard.Session(["--kokkos-num-threads=2"])           # optional: Kokkos' defaults otherwise
solver = mallard.Solver(mallard.Case.from_toml_file("input.toml"))
solver.setup()
while solver.advance_to(solver.time() + 5e-5):
    p = solver.field("P")                              # numpy, the solver's own memory
    print(solver.time(), p.max(), solver.monitor("integrals_KINETIC_ENERGY").value)
solver.finish()
```

- **The input is the record.** A case is TOML: `Case.from_toml_file(path)` or
  `Case.from_toml(text)` for one a script writes; the run log and every output
  file record its exact text, so `mallard -i` on it reruns the run. There is
  no other way to configure a run from Python but writing that text:
  `case.set(key, value)` returns the case with one key set (`"run.cfl"`,
  `"probes[0].interval"`, the array's length appending an element; a bool,
  int, float, str, or a list or dict of them),
  changing only that key's line, so `toml()` stays the whole input, and
  `case.save(path)` writes it to a file and returns the case of that file
  ([C++](cpp_api.md#building-a-case-in-code)).

    <!-- example: examples/api/guide.py#sweep -->
    ```python
    import os
    base = mallard.Case.from_toml_file("input.toml")
    for cfl in (0.3, 0.5, 0.7):
        os.makedirs(f"cfl_{cfl}", exist_ok=True)
        case = base.set("run.cfl", cfl).set("write_data[0].prefix", f"cfl_{cfl}/flow")
        mallard.Solver(case.set("output.run_log", f"cfl_{cfl}/mallard.jsonl").save(f"cfl_{cfl}/input.toml")).run()
    ```

- **Typed configs.** `mallard.config` has a class per table of the input,
  generated from the key catalog, with a keyword per key, typed and documented
  as [the input reference](../input.md) documents it; `case.set(table)` sets
  every key it holds through `case.set(key, value)`, so the TOML stays the
  record. Classes, element indices and nesting are those of
  [C++](cpp_api.md#typed-configs); a table keyword also takes a dict of its
  keys, a key with a physical dimension a number in SI units, a string with its
  unit or `(value, unit)`, a key that takes an [expression](expressions.md) a
  `config.Expression("x < 0.5 ? 1e5 : 1e4")` (or the string itself), and
  `config.Inline({...})` writes an inline table as given. Every region is a `config.Region` (`config.Regions("jet", ...)`
  in `[regions]`); a list of regions mixes them with names:
  `region=config.Region(type="union", regions=["jet", config.Region(type="sphere", center=[0.5, 0.5], radius=0.1)])`.

    <!-- example: examples/api/guide.py#typed -->
    ```python
    from mallard import config
    case = (mallard.Case.from_toml_file("input.toml")
            .set(config.Run(cfl=0.5, t_stop=(0.2, "ms")))
            .set(config.Numerics(face_reconstruction={"type": "TENO", "order": 5}))
            .set(config.Probes(1, name="wall", fields=["P"], point=[0.95, 0.03], file="wall.csv")))
    ```

- **Checking.** `case.check()` is `mallard check` on the case, as a report:
  `status`, `ok`, `diagnostics`, `unused_keys` (`key`, `line`,
  `suggestion`), `boundaries`, `time_step`, `resolution`, `memory`, `cost`,
  `resolved`, `keys`, and the whole report as `text` and `json`
  ([C++](cpp_api.md#checking-a-case)); `check(ranks=8, memory="a100-80")`
  takes `mallard check`'s options, `log=` a sink for the setup's output.
  `keys` is the resolved input key by key: each [`InputKey`](python_api.md#inputkey) has its
  `path`, `catalog_path`, `value` (TOML text, in plain units), `set`, and its
  record in the key catalog, `type`, `dimension`, `unit`, `required`,
  `default` and `values`: `{k.path: k for k in case.check().keys}`.
- **Calls.** `setup()`, `step()`, `step(n)`, `advance_to(t)`, `finish()`, `run()`,
  `time()`, `step_count()`, `finished()`, `monitors()`, `monitor(name)`,
  `statistics()`, as in [C++](cpp_api.md#running-a-case); failures raise
  `mallard.Error`, with the message `mallard` prints and its `code`.
- **Fields without copies.** `field(name)` is a read-only NumPy array of the
  solver's memory on a CPU build; on a GPU it is a `mallard.DeviceArray` of
  device memory, which `cupy.asarray`, `torch.from_dlpack` and Numba take
  without a copy (`__cuda_array_interface__`, DLPack); `field(name, memory="host")`
  copies it to NumPy. The names are those of the
  [C++ API](cpp_api.md#fields): `RHO`, `P`, `conservatives`, `MEAN_U_X`,
  `CENTROID`, ... (`field_names()`).
- **Setting the state.** `writable_field(name)` is a writable view of the
  state: change it in place (`rho = solver.writable_field("RHO"); rho *= 1.01`),
  then `commit_state()` or step; the run log records a `state_set` event.
- **Callbacks.** `on_step(f)` calls `f(solver)` after every step and
  `on_stage(f)` calls `f(solver, stage)` at each stage of the time integrator
  (`stage.step`, `stage.index`, `stage.time`); `remove_callback(id)`. An
  exception in a callback ends the run as an error and is raised from the call
  that stepped. `on_progress(f)` calls `f(progress)` with each progress row
  (`step`, `time`, `dt`, `fraction`, `eta`, `diagnostics`, `written`, `json`),
  `on_output(f)` calls `f(output)` with each file written (`kind`, `path`,
  `reason`, `files`, `json`) and `on_record(f)` calls `f(record)` with every
  record of the run log (`type`, `json`); they keep the GPU's step queue, and
  get their record only ([C++](cpp_api.md#progress-output-and-the-run-log)).
- **Console output.** `set_log(sink)` sends what the solver prints to
  `sink(message)` (`message.level`: `"info"`, `"warning"` or `"error"`;
  `message.code`, `message.text`) instead of the terminal;
  `set_log(lambda message: None)` silences it, `set_log(None)` prints again.
- **Compatibility.** The package follows the C++ API's policy: until 1.0 a
  minor release may change it, and the changelog says how
  ([Compatibility](cpp_api.md#compatibility)).
- **One session per process.** Kokkos starts once per process, and a process
  runs cases of one dimension: run others in another process
  (`multiprocessing`, a job array). The session ends when Python exits.
- **MPI.** Start the script with `mpirun -n 4 python3 script.py` on a build
  with MPI: every call is collective, fields hold each rank's owned cells
  (`GLOBAL_ID` places them), and `monitors()` are the same on every rank.
  Callbacks run on every rank, but `on_output` and `on_record` on rank 0, which
  writes the run log. `session.rank()` and `session.size()` give the rank among
  the processes the solvers run on and their number (0 and 1 without MPI), so a
  script prints once, from rank 0, without mpi4py.
  To run on some of the ranks only, for instance beside another code, give the
  session an [mpi4py](https://mpi4py.readthedocs.io) communicator
  (`uv pip install "mallard-python[mpi]"`): every rank of it starts the session
  and runs the same cases, and the other ranks are free.

    <!-- example: examples/api/communicator.py#communicator -->
    ```python
    from mpi4py import MPI
    world = MPI.COMM_WORLD
    comm = world.Split(color=int(world.Get_rank() < n))   # the first n ranks run Mallard
    ```

## Pitfalls

- **A file of the run still being written.** Snapshots and probe files are
  complete once their name appears; a CSV table grows as the run appends to it,
  so `read_all` reads the rows written so far.
- **Mesh files of the other dimension.** A 2D mesh needs `libmallard2d` and a 3D
  mesh `libmallard3d`: build both, or pass the right `dim`. Output files are
  read by either.
- **Cell order.** Values of a region snapshot or a VTU piece are not in the
  mesh's global order; line them up with their own `geometry()`, not with the
  whole mesh's.
- **Memory.** A field is read whole, into the array returned without a copy:
  `read_all` of a large series holds every snapshot at once. Loop over
  `read(field, k)` to hold one.
- **Old builds.** The library reads the format versions of its own Mallard and
  earlier, and refuses newer files with a message saying so: use the package and
  library of the newer Mallard.

## See also

- [Python API](python_api.md): every function and class
- [API cookbook](api_cookbook.md): parameter sweeps, coupling through callbacks, setting the state from external
  data, notebooks and batch runs, from Python and C++
- [From run to figure](../tutorials/post_processing.md): a tutorial that takes three runs from
  `mallard info` through `mallard post extract`, `post derive`, `post average` and `post convergence` to figures
  drawn with the package
- [Campaigns](campaigns.md): `mallard.campaign`, which runs a case at many points (sweeps, sampled
  designs, refinement studies) and reduces the runs to one table
- [Output](output.md): what a run writes, units, run block and snapshot metadata
- [Command line](cli.md): `mallard info`, `mallard diff`, `mallard post extract`, `post derive`, `post average`,
  `post convergence`, `mallard pack`
- [Tools](../../tools/README.md): the plotting and animation scripts in `tools/`
- Design notes: [Reading output](../design/output_reader.md), [The Python package](../design/python_package.md)
