# Tutorials

The files of the step-by-step tutorials in [`docs/tutorials/`](../docs/tutorials/index.md)
(on the website: *Tutorials*): one directory per tutorial with its Gmsh script (if any),
input file and the Python scripts that set it up and draw its figures, and
`common/` with what they share (figure style, mesh and snapshot readers).

| Directory | Tutorial |
|---|---|
| `wedge/` | [Oblique shock on a ramp](../docs/tutorials/wedge.md) (2D, generated mesh) against the θ-β-M relation |
| `cylinder/` | [Vortex shedding behind a cylinder](../docs/tutorials/cylinder.md) (2D, Gmsh) at Re = 100 against reference computations |
| `measuring/` | [Measuring a flow](../docs/tutorials/measuring.md) (2D, the cylinder's Gmsh mesh): regions, probes, fluxes and phase averages, checked by the wall force and the conservation laws |
| `cone/` | [Supersonic flow over a cone](../docs/tutorials/cone.md) (3D) against the Taylor-Maccoll solution |
| `premixed_flame/` | [Premixed flame](../docs/tutorials/premixed_flame.md): H2/air flame speeds against Cantera |
| `channel_les/` | [Channel LES](../docs/tutorials/channel_les.md): turbulent channel at Re_τ = 180 against DNS |
| `post_processing/` | [From run to figure](../docs/tutorials/post_processing.md) (2D, the cylinder's Gmsh script): `mallard info`, `mallard post extract` and `mallard post convergence` on a steady wake at Re = 40 on three meshes, figures with the Python package |
| `cluster/` | [Running on a cluster](../docs/tutorials/cluster.md): a coarse double Mach reflection through the job scripts, stopped and resumed |
| `airfoil/` | [Laminar airfoil](../docs/tutorials/airfoil.md) (2D, Gmsh): NACA 0012 drag and lift against the High-Order CFD Workshop |
| `tracers/` | [Tracers in a cylinder wake](../docs/tutorials/tracers.md) (2D, the cylinder's Gmsh mesh): tracers seeded in the developed wake, pathlines, streaklines, the residence time in the recirculation, and Lagrangian statistics |
| `campaign/` | [Campaigns](../docs/tutorials/campaigns.md) (2D, the cylinder's input and Gmsh script): a Reynolds sweep against Williamson's Strouhal curve and a mesh study with the GCI, as two campaign files |
| `droplet_evaporation/` | [Single-droplet evaporation](../docs/tutorials/droplet_evaporation.md) (2D, generated mesh): a water droplet against the d² law and Ranz & Marshall's measurements (`ranz_marshall_1952.csv`) |
| `sampling/` | [Sampling a design space](../docs/tutorials/sampling.md) (2D, the wedge's generated mesh): a Sobol design over the Mach number and γ against the θ-β-M relation, run again with continuation |

`ci.sh` runs every tutorial at reduced size on two MPI ranks, as CI does, with the steps in each
tutorial's own `ci.sh`, through the `mallard` of an install with both dimensions:

```sh
cmake --install build --prefix install && cmake --install build-3d --prefix install
tutorials/ci.sh install/bin/mallard /tmp/tutorials
```

Python packages: `uv pip install -r tutorials/requirements.txt -e tools` (which also
installs the `gmsh` command and the [Python package](../docs/guide/python.md), whose
library a build makes by default). The figure scripts write light and dark SVGs to
`docs/images/tutorials/`, or to the directory given with `--out`.
