"""Draw every figure of the user guide into docs/images/guide/ and of the theory
manual and TENO-E reference into docs/images/theory/, light and dark.

    python tools/docs/make_figures.py [--mallard build/src/mallard] [--mallard3d build-3d/src/mallard]

Schematics and domain diagrams need numpy, scipy and matplotlib only.
With --mallard (a 2D build; an MPI build for the partitions) the figures from
short runs and the sample run report are redrawn too (the Python package's with a
build that has its library, the default).
With --mallard3d the 3D region, probe and mesh-field figures are drawn too.
With either, the local coordinates of boundary faces are checked against Mallard's, and with
--mallard the structured blocks of the cell numbering figure too.
MALLARD_FIGURE_PREVIEW=dir also writes PNGs on the site's backgrounds there, for
review.

Each module's figures are drawn by one call below, in alphabetical order.
"""
import argparse
import sys

import ash_plume
import axisymmetric_curved
import boundary_coordinates
import boundary_data
import case_view
import check_resolution
import chemistry
import conjugate
import conjugate_walls
import continuous_surfaces
import continuous_volumes
import domains
import effective_resolution
import entropy_flux
import flamelet
import flamelet_fpi
import flash_boiling
import geometry
import gui_mockups
import high_order_cost
import high_order_view
import inlets
import jump_damping
import lebesgue
import les_models
import limiter_frames
import limiters
import liquid_library
import mesh_fields
import moving_heat_source
import particle_breakup
import particle_clustering
import particle_coupling
import particle_dispersion
import particle_evaporation
import particle_injection
import particle_output
import particles
import polyhedra
import post_flame
import post_signal
import precursor_inflow
import pressure_equilibrium
import probes
import python
import python_read
import regions
import rotating_frame
import run_report
import runs
import scaling
import schematics
import structured_blocks
import structured_fast_path
import surface_high_order
import teno
import thickened_flames
import theory
import time_integrators
import triple_flame_sensor
import viscous_gradients
import wall_constraints
import work_precision


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mallard", help="2D Mallard executable, for the figures from runs")
    ap.add_argument("--mallard3d", help="3D Mallard executable, for the 3D region, probe and mesh-field figures")
    ap.add_argument("--mpirun", default="mpirun")
    args = ap.parse_args()
    ash_plume.figures()
    axisymmetric_curved.figures()
    boundary_coordinates.figures(args.mallard, args.mallard3d)
    boundary_data.figures()
    check_resolution.figures()
    chemistry.figures()
    conjugate.figures()
    conjugate_walls.figures()
    domains.figures()
    effective_resolution.figures()
    entropy_flux.figures()
    flamelet.figures()
    flamelet_fpi.figures()
    flash_boiling.figures(args.mallard)
    geometry.figures(args.mallard, args.mallard3d)
    gui_mockups.figures()
    high_order_cost.figures()
    inlets.figures()
    jump_damping.figures()
    lebesgue.figures()
    les_models.figures()
    limiter_frames.figures()
    limiters.figures()
    liquid_library.figures()
    moving_heat_source.figures()
    particle_breakup.figures(args.mallard)
    particle_clustering.figures()
    particle_coupling.figures(args.mallard)
    particle_dispersion.figures(args.mallard)
    particle_evaporation.figures(args.mallard)
    particle_injection.figures(args.mallard)
    particle_output.figures(args.mallard)
    particles.figures(args.mallard)
    polyhedra.figures()
    post_flame.figures()
    post_signal.figures()
    precursor_inflow.figures()
    pressure_equilibrium.figures()
    python_read.figures()
    rotating_frame.figures()
    scaling.figures()
    schematics.figures()
    structured_blocks.figures(args.mallard)
    teno.figures()
    thickened_flames.figures()
    theory.figures()
    time_integrators.figures()
    triple_flame_sensor.figures()
    viscous_gradients.figures()
    wall_constraints.figures()
    work_precision.figures()
    if args.mallard:
        case_view.figures(args.mallard, args.mallard3d)
        continuous_surfaces.figures(args.mallard)
        continuous_volumes.figures(args.mallard)
        high_order_view.figures(args.mallard)
        mesh_fields.figures(args.mallard, args.mallard3d)
        sys.argv = [sys.argv[0], "--mallard", args.mallard] + (["--mallard3d", args.mallard3d] if args.mallard3d else [])
        probes.main()
        python.figures(args.mallard)
        regions.figures(args.mallard, args.mallard3d)
        surface_high_order.figures(args.mallard)
        sys.argv = [sys.argv[0], "--mallard", args.mallard]
        run_report.main()
        sys.argv = [sys.argv[0], "--mallard", args.mallard, "--mpirun", args.mpirun]
        runs.main()
        structured_fast_path.figures(args.mallard)


if __name__ == "__main__":
    main()
