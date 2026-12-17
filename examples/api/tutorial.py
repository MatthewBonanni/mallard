"""The Python tutorial (docs/guide/python.md#tutorial-a-case-from-python): a shock tube built in code with typed
configs, checked, run with callbacks, its fields read at the end. The same script runs on several processes:
mpirun -n 2 python3 tutorial.py.
"""
# <docs:imports>
import sys

import mallard
from mallard import config
# </docs:imports>

# <docs:session>
session = mallard.Session(sys.argv[1:])  # MPI and Kokkos; takes --kokkos-num-threads=N
root = session.rank() == 0               # print once, from rank 0
# </docs:session>

# <docs:case>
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
# </docs:case>

# <docs:check>
report = case.check(log=lambda message: None)  # the report only, without the setup's console output
for d in report.diagnostics:
    if root:
        print(f"{d.level} {d.code}: {d.message}")
if not report.ok:
    sys.exit(1)
if root:
    print(f"dt {report.time_step.dt:.3g} s, {report.cost.cells} cells")
# </docs:check>

# <docs:run>
solver = mallard.Solver(case)
solver.setup()
mass0 = solver.monitor("tube_INTEGRAL_RHO").value
peak = []
solver.on_step(lambda s: peak.append(s.monitor("tube_MAX_P").value))
solver.on_output(lambda o: print(f"wrote {o.path} at t = {o.time:.3g} s"))  # on rank 0, which writes the files
while solver.step():
    pass
# </docs:run>

# <docs:fields>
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
# </docs:fields>

# <docs:finish>
sys.exit(solver.finish())
# </docs:finish>
