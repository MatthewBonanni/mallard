"""The snippets of the Python guide's "Running cases" (docs/guide/python.md#running-cases), as one script: a small
shock tube, configured with typed configs, stepped from Python, then swept over the CFL number."""
import sys

import mallard

INPUT = """
[run]
n_steps = 20
cfl = 0.8

[mesh]
type = "cartesian"
Nx = 32
Ny = 2
Lx = 1.0
Ly = 0.0625

[physics]
type = "euler"
gamma = 1.4
p_ref = "1 atm"
T_ref = "288.15 K"
rho_ref = 1.225

[initialize]
type = "analytical"
rho = "x < 0.5 ? 1.0 : 0.125"
u = [0.0, 0.0]
p = "x < 0.5 ? 1e5 : 1e4"

[integrals]
interval = 1

[[write_data]]
prefix = "solut/flow"
format = "vtu"
fields = ["RHO"]
interval = 10

[[probes]]
name = "tube"
region = "domain"
fields = ["P"]
reductions = ["max"]
interval = 1
"""
for zone in ("left", "right", "bottom", "top"):
    INPUT += f'\n[[boundaries]]\nname = "{zone}"\ntype = "symmetry"\n'
mallard.Case.from_toml(INPUT).save("input.toml")

# <docs:typed>
from mallard import config
case = (mallard.Case.from_toml_file("input.toml")
        .set(config.Run(cfl=0.5, t_stop=(0.2, "ms")))
        .set(config.Numerics(face_reconstruction={"type": "TENO", "order": 5}))
        .set(config.Probes(1, name="wall", fields=["P"], point=[0.95, 0.03], file="wall.csv")))
# </docs:typed>
case.save("input.toml")

# <docs:loop>
import mallard

mallard.Session(["--kokkos-num-threads=2"])           # optional: Kokkos' defaults otherwise
solver = mallard.Solver(mallard.Case.from_toml_file("input.toml"))
solver.setup()
while solver.advance_to(solver.time() + 5e-5):
    p = solver.field("P")                              # numpy, the solver's own memory
    print(solver.time(), p.max(), solver.monitor("integrals_KINETIC_ENERGY").value)
solver.finish()
# </docs:loop>
if not solver.finished():
    sys.exit(1)

# <docs:sweep>
import os
base = mallard.Case.from_toml_file("input.toml")
for cfl in (0.3, 0.5, 0.7):
    os.makedirs(f"cfl_{cfl}", exist_ok=True)
    case = base.set("run.cfl", cfl).set("write_data[0].prefix", f"cfl_{cfl}/flow")
    mallard.Solver(case.set("output.run_log", f"cfl_{cfl}/mallard.jsonl").save(f"cfl_{cfl}/input.toml")).run()
# </docs:sweep>
