# Running in parallel

Mallard has two levels of parallelism: Kokkos inside each process (CPU threads or one GPU), and MPI between processes, which split the mesh between them. Job scripts for clusters and Kubernetes are in [Running and controlling jobs](running.md#job-scripts).

## Threads and GPUs

The Kokkos backend is chosen when Mallard is built (see [Getting started](https://matthewbonanni.github.io/mallard/docs/installation/)). With `Threads` or `OpenMP`, set the number of threads on the command line:

```bash
mallard -i input.toml --kokkos-num-threads=8
```

With CUDA or HIP, each process runs on one GPU; `--kokkos-device-id=N` picks which (see [GPUs and cores](#gpus-and-cores) for how MPI ranks get theirs).

## MPI

Build with MPI enabled; this needs an MPI implementation such as Open MPI or MPICH:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DKokkos_ENABLE_THREADS=ON -DMallard_ENABLE_MPI=ON
cmake --build build -j
```

and launch with `mpirun`; the input file is unchanged:

```bash
mpirun -n 4 build/src/mallard -i input.toml --kokkos-num-threads=2
```

Each rank owns a piece of the mesh, plus as many layers of halo cells as its reconstruction needs (one for first order, two for MUSCL and viscous terms, more for TENO, which Mallard determines from the stencils themselves). The terminal output reports the split:

```text
> Distributed over 3 ranks: 160000 cells, at most 53334 per rank, 2 halo layers
> TENO stencils need 8 halo layers; rebuilding the local meshes
> Distributed over 3 ranks: 160000 cells, at most 53334 per rank, 8 halo layers
```

![The owned cells of the middle one of three ranks on a box of triangles and its halo layers, for MUSCL and for fifth-order TENO](../images/guide/halo-light.svg#gh-light-mode-only)
![The owned cells of the middle one of three ranks on a box of triangles and its halo layers, for MUSCL and for fifth-order TENO](../images/guide/halo-dark.svg#gh-dark-mode-only)

*The cells of rank 1 of 3 and its halo, from Mallard runs (`tools/docs/runs.py`):
MUSCL needs two layers, fifth-order TENO eight on these triangles, about
four times as many halo cells. The halo cells' state is exchanged at every
stage.*

TENO builds as many layers as its stencil searches visit, so that its stencils are those of a serial run, but its stencils read only some of the cells in the outer layers. Once its tables are set up, each rank rebuilds its mesh with the halo cells it receives at every stage and carries the tables over, so the halo cells that no stencil reads take no memory during the run; the run report's "cells received per exchange" counts those kept.

The layers beyond the first hold only what the stencils read: the cells' state and geometry. Face states, face quadrature points and the weights of the viscous gradients are stored for the owned cells and halo layer 1 alone, so a halo cell takes about half the memory of an owned one.

The pieces come from one of three partitioners, chosen with `partitioner` in a `[parallel]` table of the input. All three give the same results bit for bit:

```toml
[parallel]
partitioner = "multijagged"   # default; or "hilbert", "graph"
halo_exchange = "nccl"        # default in NCCL builds; else "mpi"
```

![Six-rank partitions of a box of triangles and of an O-grid by the Hilbert and multi-jagged partitioners](../images/guide/partitions-light.svg#gh-light-mode-only)
![Six-rank partitions of a box of triangles and of an O-grid by the Hilbert and multi-jagged partitioners](../images/guide/partitions-dark.svg#gh-dark-mode-only)

*Six ranks' pieces of a box of triangles and of an O-grid around a cylinder,
from Mallard runs with each partitioner: Hilbert pieces follow a space-filling
curve, multi-jagged ones are slabs cut along each axis in turn.*


- `multijagged` (the default since 0.8.0): equal slabs along x, each slab cut along y and, in 3D, along z, with the number of pieces per axis that leaves the least area between the blocks. A box of cuboid cells gets cuboid parts; the blocks are numbered along a Hilbert curve, so the ranks of a node hold a compact group.
- `hilbert` (the default before 0.8.0): cells split along a Hilbert curve through their centroids.
- `graph`: [dKaMinPar](https://github.com/KaHIP/KaMinPar) on the cell connectivity, which minimizes the number of faces between ranks; needs a build with `-DMallard_ENABLE_KAMINPAR=ON` (and oneTBB), or `spack install mallard +kaminpar`.

On GPUs, build with `-DMallard_GPU_AWARE_MPI=ON` if your MPI is CUDA-aware: halo data then goes between GPUs directly instead of through host memory. On NVIDIA GPUs, `-DMallard_ENABLE_NCCL=ON` exchanges halos with NCCL on the GPU's stream, with no host synchronization per exchange (`[parallel] halo_exchange = "nccl"`, the default in such builds). CUDA builds also run each step as one CUDA graph (`[run] cuda_graphs`, on by default), every feature included, as long as halos go through NCCL: with MPI's exchanges (`halo_exchange = "mpi"`, or a build without NCCL) the steps run kernel by kernel, with the host synchronizing at every exchange.

The device decides each step's end itself: it computes dt, advances t and the step, retries a step the error controller rejects, notices a divergence or a failed chemistry integration and writes each progress row's values (with the run health, and the check of boundary conditions of `t`) each force and integral monitor's row (with the kinetic-energy budget) and the values of probes (written by step or by time, over fixed or moving regions, `where` regions and isosurfaces of the solution (also when they read normals or point values, then those cut from one condition alone, clipped by shapes without implicit ones, conditions or whole cells, on a mesh without curved cells), with the `[statistics]` means, covariances, confidence intervals and phase averages they read, and the samples of time-averaged probes) for the host to report and write later; it also samples the statistics means, spectra (staging those written at each sample, `average = false`, for the host to write), phase averages and conditional statistics (with the derived fields and chemistry rates they read), and evaluates the triggers. At a snapshot or restart step it computes the fields the files hold and copies them, with the clocks and states restart files carry, into the host's pinned memory, which the host writes from as it reads the step's record; the device stops for an output only while the previous one is still being written on some rank. The host therefore keeps a few steps enqueued ahead of the GPU (`[run] step_queue`, 3 by default) and the GPU goes from one step to the next without waiting for the host. At a step the host must act on (an output it writes itself, a probe of a moving region, a `where` region or an isosurface covering more cells than its staging holds (which the host then enlarges), a trigger that fires, a `[statistics.convergence]` history that fills its device memory, a checkpoint, a request from a signal, `mallard ctl`, a control file or the wall time, the end of the run, a divergence), the device stops: the steps enqueued after it do nothing, the host acts on that step's state exactly as if it had waited for every step, and the queue starts again. Requests reach the device within the queue's depth in steps; results and files are the same bit for bit with any depth. Steps ahead of the host need conditional nodes of CUDA graphs (CUDA 12.4 or later): in CUDA runs without graphs, and in HIP and SYCL builds, the device still decides each step but the host waits for each one (the table below). The device reduces the probes whose values a trigger reads at their writes (time-averaged probes from its own copy of their means, probes of `[statistics]` outputs after the step's statistics samples), with every sum exact in fixed point and NCCL across the ranks; probes of moving and `where` regions are reduced over the cells covered at each write (time-averaged ones over the cells their averages hold, from the device's own means per cell); probes reading cell data, and isosurfaces, stop the queue at their writes instead, where the host reduces them. It also updates the `[statistics.convergence]` values a trigger reads at their signals' rows, as the host does, from a copy of the whole histories in device memory (32 bytes per sample and signal, room for at least 4096 samples, doubled when a history fills it: about 1 GiB per signal at 10^7 samples). With fused chemistry (`[chemistry] fuse_half_steps`), what reads the state at a step's end on the device reads it with the pending half step applied, on a copy, as the host's output does. Exchanges carry only the halo cells the stencils read.

![Timelines of the host and the GPU over eight steps with a checkpoint at step 5: with steps enqueued ahead and one step at a time](../images/guide/step_queue-light.svg#gh-light-mode-only)
![Timelines of the host and the GPU over eight steps with a checkpoint at step 5: with steps enqueued ahead and one step at a time](../images/guide/step_queue-dark.svg#gh-dark-mode-only)

*Schematic, not to scale. Top: the host reads each step's record (gray) while
the GPU runs the next steps; at the step of a checkpoint request the device
stops, the launches already enqueued (6 and 7) do nothing, and the queue starts
again after the checkpoint. Bottom: the GPU waits for the host's decision after
every step.*

What each GPU backend does with the steps (the run log's `CUDA graphs` and `Steps` rows say which applies):

| Build | Each step | Steps enqueued ahead of the host | Sort of the chemistry queue by cost |
|---|---|---|---|
| CUDA 12.4 or later, one rank or NCCL's halo exchange | One CUDA graph, its device decisions in conditional nodes (where NCCL communicates over a network, in bodies every launch runs, each gated by its decision) | Up to `step_queue` | CUB's stable radix sort, into scratch sized beforehand, in the graph |
| CUDA before 12.4, `cuda_graphs = false`, or MPI's halo exchange | Kernel by kernel; the host reads each decision of the device | One | The same sort, kernel by kernel |
| HIP | Kernel by kernel; the host reads each decision of the device. HIP's graphs (ROCm 10.1) capture streams but have no conditional nodes | One | hipCUB's stable radix sort, into scratch sized beforehand, as in CUDA |
| SYCL | Kernel by kernel; the host reads each decision of the device. SYCL's graphs (`sycl_ext_oneapi_graph`, oneAPI 2026.2) record queues but have no conditional nodes | One | Kokkos' `sort_by_key` |

A step graph without conditional nodes would run every body the device decides on at every step (the statistics' samples, the fused chemistry's flushes, the staged probes), and the launches ahead of the host could not stop at a step the host must act on, so HIP and SYCL builds take their steps as CUDA runs without graphs do; HIP and SYCL step graphs need conditional nodes in those APIs ([#767](https://github.com/MatthewBonanni/mallard/issues/767)). Results are the same bit for bit on every path.

In NCCL builds every communication between ranks during the steps goes through NCCL on the GPU's stream, with or without the CUDA graph; with `halo_exchange = "mpi"`, and in builds without NCCL, the same operations go through MPI:

- halo exchanges, including those of LES and thickened-flame fields;
- the time step with the run-control requests (stop, checkpoint, commands), and the step error of `[numerics.error_control]`;
- the sums of average-pressure outlets, sources of domain averages, held mass flow, the dynamic LES constant and the dynamic thickened-flame efficiency;
- chemistry load balancing (`[chemistry] load_balance`): the gathered loads and the cells sent to other ranks and back; and the chemistry failure count;
- the count of `check_nan`, the signal of triggered phase averages (`[statistics.phase]`), and the transposes and plane sums of spectra statistics (`[statistics.spectra]`).

Sums that feed the solution are exact in fixed point, so NCCL, MPI and serial runs agree bit for bit. Setup, partitioning, output (probes, monitors, snapshots, restarts, progress and health reports) and run control between steps (triggers, control files) communicate with MPI.

Every rank builds the same stencils as a serial run and sums each cell's face fluxes in a fixed order, so the solution is bitwise identical on any number of ranks: after 100 steps of the 2D Riemann problem on 400 × 400 quadrilaterals with fifth-order TENO-E, the restart files of runs on 1 and 3 ranks are byte for byte the same. Sums over the whole domain that are written to output files, such as wall forces, are reduced across ranks and can differ in the last digits.

Each rank numbers its cells along a Hilbert curve when that reads fewer cache lines in the reconstruction ([cell numbering](performance.md#cell-numbering)); restart, HDF5 and VTU files list cells in global order whatever the rank count.

With threads and ranks together, keep ranks × threads at or below the number of cores. On GPUs, use one rank per GPU; each rank picks its own (see [GPUs and cores](#gpus-and-cores)).

With generated meshes, and with meshes converted to Mallard's HDF5 format (`mallard mesh convert`, in builds with `-DMallard_ENABLE_HDF5=ON`; see the [input reference](../input.md)), each rank reads or generates only its share, and no rank ever holds the whole mesh. The ranks also read Gmsh, CGNS, Fluent and OpenFOAM files together, each parsing its share, so no rank holds the whole mesh either; HDF5 meshes need no parsing, so convert a large mesh used for many runs once.

### Output

With the default VTKHDF output every rank writes the cells it owns into one shared file of every snapshot, at their global places (parallel HDF5), so the files of a run are the same on any number of ranks:

```text
solut/r.vtkhdf
```

With `format = "vtu"` (and in builds without parallel HDF5) each rank writes the cells it owns as a piece, `<prefix>_<step>_p<rank>.vtu`, and rank 0 writes a `<prefix>_<step>.pvtu` that assembles them; the `.pvd` series points at the `.pvtu` files, so ParaView opens a parallel run exactly like a serial one:

```text
solut/r.pvd
solut/r_000100.pvtu
solut/r_000100_p0000.vtu
solut/r_000100_p0001.vtu
solut/r_000100_p0002.vtu
```

A volume region's VTU (`region = ...`) likewise holds each rank's own cells of it; boundary zones, cut planes and other regions of lower dimension are gathered and written by rank 0, as probes are. Wall forces are summed over the ranks and written by rank 0.

### Restarts

Restart files have the same layout whatever the number of ranks, cells in global order, and each rank reads only its cells by global id. A run can therefore restart on a different number of ranks, or serially from a parallel run and vice versa: a run written at step 50 on 3 ranks and continued to step 100 on 2 ranks ends with a restart file identical to that of an uninterrupted serial run.

### Errors

An error on every rank, such as a mistake in the input, is printed once, by rank 0, and the ranks end normally with exit status 1. An error on some ranks only, such as a piece of a snapshot one rank cannot write, would leave the others waiting in a collective that rank never reaches: it prints its error, prefixed with its rank, gives the others 3 seconds to reach an error of their own, and then ends the whole job with `MPI_Abort` (exit status 1; the launcher adds a note of its own). Snapshots and restart files are written under a `.partial` name and renamed once complete, so a job ended this way leaves no incomplete file under a final name.

### Particles

The particles a run starts with weigh the partition: those of a restart file, of a remap's file, or else the seeds (`points` and `[particles.lattice]`). Each counts as `particle_weight` cells (default 0.1, the cost measured on CPUs) in the cell that holds it (for seeds and a remap's particles, the cell whose vertex average is nearest, found before the mesh is distributed), so a dense spray is spread over several ranks instead of crowding the rank whose piece holds the nozzle. Every partitioner takes the weights (`graph` as dKaMinPar's node weights). A cell weighs at most 1/32 of the average rank's weight, which keeps every piece nonempty. Results are bitwise those of an unweighted or serial run, so a restart is a rebalance that changes no bit: checkpoint a spray once it has developed and restart it ([Restarts](#restarts)).

```toml
[parallel]
particle_weight = 0.1   # cells' worth of work per particle; 0 weighs cells alone
```

Runs without particles, and runs whose particles all come from injectors, are partitioned by cells alone: an injector's particles, even those released at once at the start (`count`, `mass`), are placed after the partition. When a run starts with particles, the run report's Mesh section gives the fewest and most on a rank and the work imbalance: the largest over the mean of the ranks' cells plus `particle_weight` per particle (0.1 when it is 0).

## GPUs and cores

Before Kokkos starts, the ranks of each node find out which of them share a node (`MPI_COMM_TYPE_SHARED`) and give each rank its own GPU among those it can see:

- Ranks bound to cores (as in the scripts) get a GPU on the same NUMA node as their cores, so data between host and device do not cross between sockets; ranks that may run anywhere get GPUs in turn, rank 0 the first.
- Where the launcher gives ranks different devices (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `ZE_AFFINITY_MASK`, `KOKKOS_VISIBLE_DEVICES`), the GPUs are shared out among the ranks that see the same ones; a rank that sees a single GPU uses it.
- `--kokkos-device-id`, `--kokkos-map-device-id-by`, `KOKKOS_DEVICE_ID` or `KOKKOS_MAP_DEVICE_ID_BY` turn this off.

Single-process runs are unchanged. With Slurm, let every rank see every GPU of its node (`--gpus-per-node`, not `--gpus-per-task`): Slurm otherwise confines each task to its own GPU, which keeps a GPU-aware MPI from copying between GPUs directly.

For OpenMP threads, set `OMP_PROC_BIND=spread` and `OMP_PLACES=threads` (the scripts and the containers do), and bind each rank to cores of its own: `srun --cpu-bind=cores`, Open MPI's `mpirun --map-by slot:PE=<threads> --bind-to core`, or MPICH's `mpiexec -bind-to core:<threads>`. Mallard leaves these settings to you.

## The rank report

Parallel runs list where each rank runs after the header:

```text
== Ranks ==================================================================================
  rank  host    GPU  PCI bus       UUID          GPU NUMA  CPUs   CPU NUMA  threads
  0     node01  2    0000:c1:00.0  GPU-c03e7a55  0         0-15   0         16
  1     node01  3    0000:c4:00.0  GPU-71b2d9e8  0         16-31  0         16
  2     node01  0    0000:41:00.0  GPU-8a1c3f0e  1         32-47  1         16
  3     node01  1    0000:44:00.0  GPU-2f9d6b41  1         48-63  1         16
```

Here GPUs 2 and 3 hang off the first socket, so ranks 0 and 1, bound to its cores, got them. `GPU` is the device's index among those the rank sees, `PCI bus` and `UUID` (its first 8 hex digits, as in `nvidia-smi -L`) identify it on the node, and `GPU NUMA` is the NUMA node it is attached to. `CPUs` are the cores the rank may run on, `CPU NUMA` their NUMA nodes, and `threads` the threads of its host backend. CPU runs show only the CPU columns; without Linux's affinity and NUMA information (macOS) these read `-`. Runs on more than 64 ranks list the first 32.

Warnings follow the table when the placement wastes hardware:

| Warning | Usual cause and fix |
|---|---|
| `N ranks on <host> share its M GPUs` | More ranks than GPUs on a node: run one rank per GPU (`--ntasks-per-node` = GPUs per node) |
| `ranks ... share GPU ... while GPU ... is idle` | Every rank was given the same device, e.g. `KOKKOS_DEVICE_ID` exported for all: remove it |
| `ranks ... run on CPUs of NUMA node ... but their GPUs are on node ...` | Ranks bound to cores away from their GPU, e.g. by a launcher that also chose the GPU: bind ranks to cores and leave the GPU to Mallard, or use `srun --gpu-bind=closest`. On nodes whose GPUs all hang off one socket, bind the ranks to that socket's cores (e.g. `srun --cpu-bind=map_ldom:1`, or `numactl --cpunodebind=1` in front of `mallard`) |
| `ranks on <host> run T threads on C CPUs` | (CPU runs) Ranks × threads exceed the cores: lower `OMP_NUM_THREADS` or the ranks per node |
| `OMP_PROC_BIND/OMP_PLACES pin the threads of ranks ... to CPUs other ranks also use` | (CPU runs) Ranks share cores and OpenMP pins every rank's threads to the same ones: bind each rank to its own cores |

A warning that holds on several nodes is printed once, with the number of other nodes.

`mallard check` without an input makes the same checks before a run, under
the job's launcher (`srun mallard check`, `mpirun -n 8 mallard check`), as
`W-ENV-PLACEMENT` warnings, and adds what the build and the MPI library give
the run: GPU-aware MPI, NCCL, unbound OpenMP threads
([Checking an input](input_files.md#checking-an-input)).

## The cost estimate

`mallard check`'s cost section ([Checking an input](input_files.md#checking-an-input)) gives the wall time,
the compute hours and the parallel efficiency of a run on `--ranks N`, and, from a serial check, on every power
of two up to four times that (at least 8, parts of at least 1,000 cells). Two models make it, both fitted only to
measured runs; `tools/perf/cost_model.py` regenerates their coefficients (`src/solver/cost_model_data.h`) from the
measurements in `benchmarks/cost_model/`.

**The throughput of one rank alone**, in cells per second, comes in this order from:

1. `--throughput R`, the cells per second of a single-rank run, for example an earlier run's `Throughput`.
2. `--steps N`: the check times N steps after an untimed one on its own ranks and device, and the step-time
   model below turns that step back into the throughput of one rank alone.
3. The measurements for the device class (`--memory`'s GPU when nothing is timed, else the check's device),
   dimension, reconstruction and physics (the geometric mean of a key's measurements; on CPUs per thread, times
   the threads). Keys without a measurement take a log-linear fit over every measurement: a base per device class
   and dimension, a factor per reconstruction and per physics (separately for CPUs and GPUs) and, for reacting
   cases, a power of the species count. Fourth-order TENO-E sits halfway between third and fifth order, and first
   order takes MUSCL's figure. Devices without measurements (GPUs other than the A100) give no estimate: time a few
   steps or give `--throughput`.

**The step time on N ranks** is that of the largest part the run's partitioner makes (the rank with the most
cells, from the same partition the run uses):

t = s (o + β h) + t<sub>0</sub> + γ k + δ h<sub>remote</sub> + c<sub>p</sub> P

where s is the seconds per cell of one rank alone (1/throughput), o and h the part's owned and halo cells, k its
neighbor parts, h<sub>remote</sub> its halo cells owned by ranks on other nodes, and P its particle slots.
t<sub>0</sub> is the time per step independent of the cells (kernel launches, reductions, synchronization), β the
cost of a halo cell relative to an owned one, γ the cost per neighbor and δ that per halo cell exchanged between
nodes. Ranks per node come from `--ranks-per-node`, else the placement of a parallel check, else 8 for GPUs, else
one node for CPUs. The efficiency on N ranks is t(1) / (N t(N)).

The fitted coefficients (Mallard 0.12.0):

| device class | runs (cases) | t<sub>0</sub> | β | γ | δ | particles | fit error | held-out error |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| A100 (other GPUs: none) | 22 (5) | 1.14 ms | 0 | 0 | 38 ns per cell | not measured | 1.9% | 20% |
| Apple M CPU, one thread per rank (other CPUs take it) | 15 (4) | 23.6 ms | 1.52 | 0 | 0 (one node) | 11.7 ns per slot, +7.9 ms on several ranks | 9.2% | 33% |

- **A100:** the 3D Taylor–Green vortex with TENO-E 5 (64³ cells per GPU on 1 to 14 GPUs over 1 and 2 nodes, 128³
  on 1 to 8 GPUs and per GPU on 4) and a 221,000-cell MUSCL LES on 1 to 14 GPUs. Halo cells cost nothing
  measurable within a node (owner-computes partition faces overlap their exchange with the interior; 128³ on 2
  GPUs is faster than half of one); what is left is about 1.1 ms per step that does not shrink with the cells, and
  the exchange between nodes. The held-out error is mostly the small LES case predicted from the large boxes alone,
  which cannot show the fixed cost: 41% for it, 1 to 6% for the others.
- **CPUs:** the Taylor–Green vortex with MUSCL and TENO-E 5 in 2D and 3D on 1 to 3 ranks of one thread on a shared
  Apple M4 Pro (the fastest of 3 runs each), and tracer particles on 1 and 2 ranks. A halo cell costs about 1.5
  owned cells, and the fixed cost per step is the ranks' synchronization through MPI.
- **Throughput:** 40 measurements (A100 and Apple M4 Pro, 2D and 3D, MUSCL and TENO-E 3, 5 and 6, Euler, NS, LES
  and reacting with 6 to 53 species); measurements of one key spread by 20%, and the fit predicts left-out
  measurements to 44%. The fit is a rough guide outside the measured keys: time a few steps (`--steps`) for a
  number of the case itself.

**Uncertainty:** the report's one standard deviation combines the throughput's (the spread between cases of one
key for a measured key, the leave-one-out error for a fitted one) with the step-time model's held-out error. The
held-out error leaves out every case in turn, refits the rest and predicts each of its runs from its own
single-rank step. Reacting runs are left out of the step-time fit: a flame's chemistry concentrates on the ranks
it crosses, so their parts are not equally loaded and the largest part does not set the step.
The estimate for a reacting case therefore assumes balanced ranks and is optimistic on many ranks (an A100
flame on 8 GPUs measured 3.5 times the balanced prediction): time a few steps on the ranks you intend to use.

Measured scaling on GPUs: [Multi-GPU scaling](performance.md#multi-gpu-scaling). Design notes: [distributed memory (MPI)](../design/mpi.md), on how the partitioning, halos and exchanges work.
