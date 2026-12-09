# Running in parallel

Mallard has two levels of parallelism: Kokkos inside each process (CPU threads or one GPU), and MPI between processes, which split the mesh between them.

## Threads and GPUs

The Kokkos backend is chosen when Mallard is built (see [Getting started](https://matthewbonanni.github.io/mallard/docs/installation/)). With `Threads` or `OpenMP`, set the number of threads on the command line:

```bash
mallard -i input.toml --kokkos-num-threads=8
```

With CUDA or HIP, each process runs on one GPU; `--kokkos-device-id=N` picks which (see [Running on clusters](#running-on-clusters) for how MPI ranks get theirs).

## MPI

Build with MPI enabled; this needs an MPI implementation such as Open MPI or MPICH:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_KOKKOS=OFF \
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

The device decides each step's end itself: it computes dt, advances t and the step, retries a step the error controller rejects, notices a divergence or a failed chemistry integration and writes each progress row's values (with the run health, and the check of boundary conditions of `t`) each force and integral monitor's row (with the kinetic-energy budget) and the values of probes (written by step or by time, over fixed or moving regions, `where` regions and isosurfaces of the solution (those cut from one condition alone, unclipped, on a mesh without curved cells, also when they read normals or point values), with the `[statistics]` means, covariances, confidence intervals and phase averages they read, and the samples of time-averaged probes) for the host to report and write later; it also samples the statistics means, spectra (staging those written at each sample, `average = false`, for the host to write), phase averages and conditional statistics (with the derived fields and chemistry rates they read), and evaluates the triggers. At a snapshot or restart step it computes the fields the files hold and copies them, with the clocks and states restart files carry, into the host's pinned memory, which the host writes from as it reads the step's record; the device stops for an output only while the previous one is still being written on some rank. The host therefore keeps a few steps enqueued ahead of the GPU (`[run] step_queue`, 3 by default) and the GPU goes from one step to the next without waiting for the host. At a step the host must act on (an output it writes itself, a probe of a moving region, a `where` region or an isosurface covering more cells than its staging holds (which the host then enlarges), a trigger that fires, a `[statistics.convergence]` history that fills its device memory, a checkpoint, a request from a signal, `mallard ctl`, a control file or the wall time, the end of the run, a divergence), the device stops: the steps enqueued after it do nothing, the host acts on that step's state exactly as if it had waited for every step, and the queue starts again. Requests reach the device within the queue's depth in steps; results and files are the same bit for bit with any depth. Steps ahead of the host need conditional nodes of CUDA graphs (CUDA 12.4 or later): in CUDA runs without graphs, and in HIP and SYCL builds, the device still decides each step but the host waits for each one (the table below). The device reduces the probes whose values a trigger reads at their writes (time-averaged probes from its own copy of their means, probes of `[statistics]` outputs after the step's statistics samples), with every sum exact in fixed point and NCCL across the ranks; probes of moving and `where` regions are reduced over the cells covered at each write (time-averaged ones over the cells their averages hold, from the device's own means per cell); probes reading cell data, and isosurfaces, stop the queue at their writes instead, where the host reduces them. It also updates the `[statistics.convergence]` values a trigger reads at their signals' rows, as the host does, from a copy of the whole histories in device memory (32 bytes per sample and signal, room for at least 4096 samples, doubled when a history fills it: about 1 GiB per signal at 10^7 samples). With fused chemistry (`[chemistry] fuse_half_steps`), what reads the state at a step's end on the device reads it with the pending half step applied, on a copy, as the host's output does. Exchanges carry only the halo cells the stencils read.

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

With threads and ranks together, keep ranks × threads at or below the number of cores. On GPUs, use one rank per GPU; each rank picks its own (see [Running on clusters](#running-on-clusters)).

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

### Particles {#particles}

A restart file's particles weigh the partition: each particle counts as `particle_weight` cells (default 0.1, the cost measured on CPUs) in the cell that holds it, so a dense spray is spread over several ranks instead of crowding the rank whose piece holds the nozzle. Every partitioner takes the weights (`graph` as dKaMinPar's node weights). A cell weighs at most 1/32 of the average rank's weight, which keeps every piece nonempty. Results are bitwise those of an unweighted or serial run, so a restart is a rebalance that changes no bit: checkpoint a spray once it has developed and restart it ([Restarts](#restarts)).

```toml
[parallel]
particle_weight = 0.1   # cells' worth of work per particle; 0 weighs cells alone
```

Runs without particles, and runs that start without them (seeds and injectors, or a restart file without particles), are partitioned by cells alone, as before. When a restart file has particles, the run report's Mesh section gives the fewest and most on a rank and the work imbalance: the largest over the mean of the ranks' cells plus `particle_weight` per particle (0.1 when it is 0).

## Running on clusters

The [Running on a cluster](../tutorials/cluster.md) tutorial goes through all of this on a case that runs on a laptop: sizing the run, a job script, the rank report, `mallard ctl`, and a stop and resume.

### Job scripts

[`tools/jobs/`](https://github.com/MatthewBonanni/mallard/tree/main/tools/jobs) has a script for each way of launching Mallard (installed with Mallard in `share/mallard/tools/jobs/`). Copy one into the case directory, fill in the lines marked `<...>` (nodes, GPUs, cores, time limit, the modules Mallard was built with) and submit it:

| Script | Launches with | Submit |
|---|---|---|
| `slurm_single_node.sh` | `srun`, one node | `sbatch slurm_single_node.sh` |
| `slurm_multi_node.sh` | `srun`, several nodes | `sbatch slurm_multi_node.sh` |
| `pbs.sh` | `mpirun` under PBS Pro or Torque | `qsub pbs.sh` |
| `kubernetes_job.yaml` | `mpirun` in one pod of the [release container](https://github.com/MatthewBonanni/mallard#container) | `kubectl apply -f kubernetes_job.yaml` |
| `mpirun.sh` | `mpirun` on the machine you are on | `./mpirun.sh` |

All of them run one rank per GPU (on CPUs, one rank per group of cores, with `OMP_NUM_THREADS` threads each), bind each rank to cores of its own, and run `mallard -i input.toml --restart latest`: the first job starts from the input's `[initialize]`, and every later one resumes from the newest complete restart file ([resuming](initialization.md#resuming-from-the-newest-restart)), with the same command. They also stop runs cleanly ([Running and controlling jobs](running.md)):

- **Time limits.** Slurm sends `SIGUSR2` five minutes before the limit (`#SBATCH --signal=B:USR2@300`), and the PBS script does the same from a timer set to the walltime. Mallard writes a restart after the current step and exits with status 3; the script then submits its continuation, which resumes from that restart, up to `MAX_JOBS` times. Choose the margin longer than a step plus a restart write.
- **Preemption and cancellation.** A `SIGTERM` from the scheduler, or the pod's termination, becomes a stop request, because `mpirun` would end the ranks at once on `SIGTERM`: the Slurm scripts pass it on to `srun` as `SIGUSR2`, and the `mpirun` scripts ask through the control socket (`mallard ctl . stop`), since some `mpirun` wrappers (the NVIDIA HPC SDK's) pass no signal on, falling back to `SIGUSR2` before the time loop opens the socket. The Kubernetes Job starts a new pod after an eviction or preemption (`podFailurePolicy`), which resumes from the restart, but ends after an error or divergence (status 1) or a stop you asked for (status 3). Give the scheduler's grace period (`terminationGracePeriodSeconds`, Slurm's `KillWait` or `GraceTime`) the same margin.
- **Ctrl-C** under `mpirun.sh` writes a restart and stops; a second Ctrl-C stops at once.

### GPUs and cores

Before Kokkos starts, the ranks of each node find out which of them share a node (`MPI_COMM_TYPE_SHARED`) and give each rank its own GPU among those it can see:

- Ranks bound to cores (as in the scripts) get a GPU on the same NUMA node as their cores, so data between host and device do not cross between sockets; ranks that may run anywhere get GPUs in turn, rank 0 the first.
- Where the launcher gives ranks different devices (`CUDA_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES`, `ZE_AFFINITY_MASK`, `KOKKOS_VISIBLE_DEVICES`), the GPUs are shared out among the ranks that see the same ones; a rank that sees a single GPU uses it.
- `--kokkos-device-id`, `--kokkos-map-device-id-by`, `KOKKOS_DEVICE_ID` or `KOKKOS_MAP_DEVICE_ID_BY` turn this off.

Single-process runs are unchanged. With Slurm, let every rank see every GPU of its node (`--gpus-per-node`, not `--gpus-per-task`): Slurm otherwise confines each task to its own GPU, which keeps a GPU-aware MPI from copying between GPUs directly.

For OpenMP threads, set `OMP_PROC_BIND=spread` and `OMP_PLACES=threads` (the scripts and the containers do), and bind each rank to cores of its own: `srun --cpu-bind=cores`, Open MPI's `mpirun --map-by slot:PE=<threads> --bind-to core`, or MPICH's `mpiexec -bind-to core:<threads>`. Mallard leaves these settings to you.

### The rank report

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

## Multi-GPU scaling

The [performance dashboard](https://matthewbonanni.github.io/mallard/docs/dashboard/#scaling) plots the efficiencies below.

### 3D Taylor–Green vortex, Mallard 0.11.0 {#scaling-3d-taylor-green}

The viscous Taylor–Green vortex at Re = 1600 with fifth-order TENO-E, HLLC and SSPRK3, on hexahedra, from `examples/taylor_green_3d/scaling.toml`. The hardware is NVIDIA A100-SXM4-80GB GPUs, 8 per node, with NVLink within a node and HDR InfiniBand with GPUDirect RDMA between nodes. There is one rank per GPU (12 OpenMP host threads each), NCCL halo exchanges, multi-jagged partitions and the step's CUDA graph, all defaults. Each point is the median time per step from step 60 to 160 over its runs, setup excluded. Efficiency is T<sub>1</sub>/(n T<sub>n</sub>) for strong scaling and T<sub>1</sub>/T<sub>n</sub> for weak scaling.

![Strong scaling of a 128³ box and weak scaling at 64³ hexahedra per GPU of the Taylor-Green vortex on A100s](../images/guide/scaling-taylor-green-3d-light.svg#gh-light-mode-only)
![Strong scaling of a 128³ box and weak scaling at 64³ hexahedra per GPU of the Taylor-Green vortex on A100s](../images/guide/scaling-taylor-green-3d-dark.svg#gh-dark-mode-only)

**Strong scaling**, 128³ hexahedra (2,097,152 cells), main a7a5432e4:

| GPUs | cells per GPU | time per step | efficiency |
|---:|---:|---:|---:|
| 1 | 2,097,152 | 244.9 ms | |
| 2 | 1,048,576 | 119.6 ms | 102% |
| 4 | 524,288 | 60.9 ms | 100.5% |
| 8 | 262,144 | 32.0 ms | 95.7% |

**Weak scaling**, 64³ hexahedra per GPU (Nx = 64 n), main b3c2c91f7, the median over six runs on one node and four on two nodes:

| GPUs | mesh | one node | efficiency | two nodes | efficiency |
|---:|---|---:|---:|---:|---:|
| 1 | 64³ | 29.64 ms | | | |
| 2 | 128 × 64 × 64 | 29.70 ms | 99.8% | | |
| 4 | 256 × 64 × 64 | 29.68 ms | 99.9% | | |
| 8 | 512 × 64 × 64 | 29.81 ms | 99.4% | | |
| 14 | 896 × 64 × 64 | | | 30.27 ms (7 + 7) | 97.9% |

- **Strong scaling:** at or above 100% up to 4 GPUs. An A100 advances 8.77M cells per second with 1M cells, against 8.56M with 2.1M or 262,144 cells. At 8 GPUs each rank holds a 64³ cube with neighbors on all six sides, whereas the weak-scaling boxes are cut along x only. The larger partition surface is the likely cause of the extra 1 ms per step over the weak-scaling run with the same cells per GPU on main 9da4ab1e7 (32.0 against 31.0 ms).
- **One node loses at most 0.6%:** 0.17 ms per step at 8 GPUs, where the halo-dependent cells' and NCCL's kernels share the device with the interior cells' reconstruction.
- **Crossing nodes costs 0.46 ms per step** (7 + 7 against 8 GPUs on one node), the inter-node exchange that the interior work does not yet hide. The step stays a single CUDA graph across nodes.

**Measuring your own machine.** `scaling.py` in the example writes the inputs of the whole study. Run them one after the other, then reduce their run logs:

```bash
cd examples/taylor_green_3d
python scaling.py --gpus 1 2 4 8          # writes strong/n1 ... weak/n8 and prints the command of each run
# run the printed commands one at a time (on a cluster, from your job script), then:
python ../../tools/docs/scaling.py --strong strong/n* --weak weak/n* --out scaling.json
```

The input is the example's flow, shortened to 160 steps with no output, so the time per step is all that is measured:

```toml
[run]
n_steps = 160
cfl = 0.4

[mesh]
type = "cartesian"
Nx = 128   # weak scaling: Nx = 64 n and Lx = 2 pi n on n GPUs, Ny = Nz = 64
Ny = 128
Nz = 128
Lx = 6.283185307179586
Ly = 6.283185307179586
Lz = 6.283185307179586
```

It adds no keys; `[output] check_interval = 20` sets how often the progress records that `tools/docs/scaling.py` reads are written. Pitfalls:

- **Grow the box, not the cells.** The weak-scaling boxes keep cubic cells and grow along x. Refining in one direction changes TENO's stencils and their cost, so the time per step would no longer compare.
- **Skip the first steps.** The first steps include capturing the step graph and warming up the GPU, so the times start at step 60 (`--from`).
- **One run per GPU at a time.** Two runs sharing a GPU, or a rank count above the GPUs of the node without `--kokkos-map-device-id-by=mpi_rank`, measure contention rather than Mallard.

### 3D, Mallard 0.8.0 {#scaling-3d}

The Taylor–Green vortex (viscous) on hexahedra with fifth-order TENO-E and HLLC, on NVIDIA A100-80GB GPUs: 4 per node, NVLink within a node, HDR InfiniBand with GPUDirect RDMA between nodes, GPU-aware MPI. Times are steady times per step, setup excluded; efficiency is T<sub>1</sub>/(n T<sub>n</sub>) for strong and T<sub>1</sub>/T<sub>n</sub> for weak scaling. Measured with the development code of [#261](https://github.com/MatthewBonanni/mallard/pull/261), which made multi-jagged partitions the default; `docs/design/performance.md` in the repository has the details.

**Strong scaling**, 96³ hexahedra (one GPU: 154 ms per step):

| GPUs | Hilbert | graph | multi-jagged (default) | efficiency, multi-jagged |
|---:|---:|---:|---:|---:|
| 4 | 41.2 ms | | 41.4 ms | 93% |
| 8 | 23.1 ms | 23.5 ms | 23.1 ms | 83% |
| 12 | 17.8 ms | 17.2 ms | 16.6 ms | 77% (Hilbert 72%) |
| 16 | 13.4 ms | 13.3 ms | 13.1 ms | 73% |

**Weak scaling**, 64³ hexahedra per GPU (one GPU: 48.1 ms per step):

| GPUs | mesh | Hilbert | graph | multi-jagged (default) | efficiency, multi-jagged |
|---:|---|---:|---:|---:|---:|
| 4 | 128 × 128 × 64 | 49.8 ms | | 49.8 ms | 97% |
| 8 | 128³ | 50.8 ms | 51.4 ms | 50.5 ms | 95% |
| 12 | 192 × 128 × 128 | 54.7 ms | 52.7 ms | 51.9 ms | 93% (Hilbert 88%) |
| 16 | 256 × 128 × 128 | 55.8 ms | 53.9 ms | 52.7 ms | 91% (Hilbert 86%) |

- **Multi-jagged partitions:** the parts of a box are cuboid blocks. These are the same as Hilbert parts at power-of-two rank counts on cubes, and have 30–45% fewer cells in the first halo layer otherwise (12 ranks, and the weak-scaling boxes). In 2D at 16 GPUs the partitioners are within 1–4% of each other.
- **Strong-scaling loss:** most of what is left at 16 GPUs (55k cells per GPU) is the TENO kernel itself running less efficiently on fewer cells, and the redundant reconstruction of halo layer 1, which grows with the partition surface.
- **Slimmer halo exchanges** ([#258](https://github.com/MatthewBonanni/mallard/pull/258)): 3D TENO5 at 12 GPUs went from 85% to 88% weak and from 68% to 72% strong scaling.
- **Small meshes per GPU:** there the step is latency-bound. The CUDA graph and NCCL exchange ([#217](https://github.com/MatthewBonanni/mallard/pull/217)) take 262,000 MUSCL cells on 4 GPUs from 667 to 523 µs per step, and a 4,000-cell MUSCL step from 286 to 230 µs.

### 3D weak scaling, owner-computes partition faces {#weak-scaling-3d}

The Taylor–Green vortex of the 0.8.0 measurements, on the same hardware, with 64³ hexahedra per GPU and multi-jagged partitions; median of the steady intervals of 160-step runs (one GPU: 46.8 ms per step):

| GPUs | time per step | efficiency vs 1 GPU | vs 4 GPUs (one node) |
|---:|---:|---:|---:|
| 4 | 47.0 ms | 99.6% | |
| 8 | 48.6 ms | 96% | 97% |
| 12 | 48.9 ms | 96% | 96% |
| 16 | 48.5 ms | 96.5% | 97% |

With 128³ cells per GPU, 4 GPUs take 346 ms per step and one takes 344 ms (99.4%).

- **Owner-computes partition faces:** each rank reconstructs only the cells it owns and receives the far side of each partition face from the rank owning it, while the other faces' fluxes are computed. TENO keeps its tables for those cells only, so halo cells cost little memory. Mixtures also reconstruct the first halo layer.
- **Overlapped time step:** the first stage's reconstruction starts before the time-step exchange and the time-step reduction, and covers both; halo-dependent cells, the exchanges and the time-step reduction run on a high-priority stream, also inside the step's CUDA graph, so that they fill the device alongside the interior cells instead of in a tail of their own.
- **What is left** (one node, NCCL and CUDA graphs, 33.1 ms per step on one GPU; 33.45 ms on 2 GPUs, 99.0%, and 33.5 ms on 4, 98.8%): the interior cells' reconstruction takes longer while the halo-dependent cells' and NCCL's kernels share the device with it, and NCCL's send and receive kernels hold their SMs while they wait for the other rank. Each rank numbers its cells and faces as [interior | near the partition], so the cells reconstructed before and after the halo arrives and the faces that wait for the partition faces are contiguous ranges.

### 2D, Mallard 0.3.0 {#scaling-2d}

The 2D Riemann problem (configuration 3) on Cartesian quadrilaterals, fifth-order TENO-E, HLLC, SSPRK3, double precision, with Mallard 0.3.0 on NVIDIA A100-80GB GPUs, one MPI rank per GPU, the Hilbert partition and GPU-aware MPI. Builds use `-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON -DKokkos_ENABLE_OPENMP=ON -DMallard_ENABLE_MPI=ON -DMallard_GPU_AWARE_MPI=ON`. Up to 8 GPUs share one node over NVLink; 16 GPUs are 4 nodes of 4, connected by HDR InfiniBand with GPUDirect RDMA. Times are seconds of wall time for 50 time steps, excluding setup; efficiency is relative to one GPU (for 16M cells, to 8).

**Strong scaling** (fixed mesh):

| GPUs | 1M cells | efficiency | 4M cells | efficiency | 16M cells | efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.938 s | | 3.50 s | | | |
| 2 | 0.553 s | 85% | 1.93 s | 91% | | |
| 4 | 0.311 s | 75% | 1.00 s | 88% | | |
| 8 | 0.190 s | 62% | 0.534 s | 82% | 1.93 s | |
| 16 | 0.152 s | 39% | 0.316 s | 69% | 1.01 s | 96% |

**Weak scaling** (1M cells per GPU):

| GPUs | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| cells | 1M | 2M | 4M | 8M | 16M |
| time | 0.938 s | 0.999 s | 1.000 s | 1.005 s | 1.013 s |
| efficiency | | 94% | 94% | 93% | 93% |

Eight GPUs on 2 nodes of 4 run as fast as on one node of 8. Staging halo data through host memory, without `Mallard_GPU_AWARE_MPI`, makes multi-GPU runs 15–25% slower, and the `graph` partitioner is within a few percent of `hilbert` on this mesh. On one GPU this build takes 18.8 ms per step of 1M cells, against 20.1 ms for the plain single-GPU build of the [Performance](performance.md) page (no MPI, serial host backend), on a different A100. The halo exchange overlaps the reconstruction of interior cells, and the work of TENO's troubled cells is split across faces and characteristic variables, so that the few troubled cells of a small partition do not serialize a stage; the [MPI design notes](../design/mpi.md) have the profile behind these choices.

Design notes: [distributed memory (MPI)](../design/mpi.md), on how the partitioning, halos and exchanges work.
