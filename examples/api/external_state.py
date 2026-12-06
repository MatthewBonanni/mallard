"""Setting the state from external data (docs/guide/api_cookbook.md#setting-the-state-from-external-data): a
pressure pulse given as a table, as a measurement or another code would give it, interpolated onto the cells and set
as the initial state. It splits into two acoustic waves that run at the speed of sound."""
import sys

import numpy as np

import mallard
from tube import tube

mallard.Session(sys.argv[1:])
gamma, rho0, p0 = 1.4, 1.225, 101325.0
x = np.linspace(0.0, 1.0, 41)
np.savetxt("profile.csv", np.column_stack([x, p0 + 2000.0 * np.exp(-((x - 0.5) / 0.05) ** 2)]),
           delimiter=",", header="x [m],p [Pa]", comments="")

# <docs:external>
profile = np.loadtxt("profile.csv", delimiter=",", skiprows=1)  # x [m], p [Pa]
solver = mallard.Solver(tube(rho=str(rho0), p=str(p0), t_stop=(0.6, "ms"), Nx=200, Ny=2))
solver.set_log(lambda message: None)
solver.setup()
cells = solver.field("CENTROID", memory="host")[:, 0]
p = np.interp(cells, profile[:, 0], profile[:, 1])
rho = rho0 * (p / p0) ** (1 / gamma)                     # isentropic, so the pulse is purely acoustic
solver.writable_field("RHO", memory="host")[:] = rho
solver.writable_field("RHOU_X", memory="host")[:] = 0.0
solver.writable_field("RHOE", memory="host")[:] = p / (gamma - 1)  # at rest: all internal energy
solver.commit_state()                                     # the run log records a state_set event
while solver.step():
    pass
# </docs:external>
p = solver.field("P", memory="host")
x = solver.field("CENTROID", memory="host")[:, 0]
c = np.sqrt(gamma * p0 / rho0)
right = x[x > 0.5][np.argmax(p[x > 0.5])]
print(f"the right-going wave is at x = {right:.3f} m; at the speed of sound, {0.5 + c * solver.time():.3f} m")
solver.finish()
assert abs(right - (0.5 + c * solver.time())) < 0.01, right
