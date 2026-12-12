"""A parameter sweep (docs/guide/api_cookbook.md#parameter-sweeps): the shock tube at five pressure ratios, the shock
speed of each measured from the density, against the exact solution. Each run has a directory of its own, with its
input, run log and report, so that mallard -i reruns any of them."""
import sys

import numpy as np

import mallard
from mallard import config
from tube import tube

mallard.Session(sys.argv[1:])


def exact_shock_speed(ratio, gamma=1.4, p_right=1e4, rho_left=1.0, rho_right=0.125):
    """The shock speed of a shock tube at rest, from the star-region pressure that matches the velocity behind the
    shock with that behind the rarefaction (Toro, Riemann Solvers and Numerical Methods, 2009, chapter 4)."""
    p_left = ratio * p_right
    c_left, c_right = np.sqrt(gamma * p_left / rho_left), np.sqrt(gamma * p_right / rho_right)

    def velocity_mismatch(p):
        behind_shock = (p - p_right) * np.sqrt(2 / ((gamma + 1) * rho_right) / (p + (gamma - 1) / (gamma + 1) * p_right))
        behind_fan = 2 * c_left / (gamma - 1) * (1 - (p / p_left) ** ((gamma - 1) / (2 * gamma)))
        return behind_shock - behind_fan
    low, high = p_right, p_left
    for _ in range(100):
        low, high = (low, (low + high) / 2) if velocity_mismatch((low + high) / 2) > 0 else ((low + high) / 2, high)
    return c_right * np.sqrt((gamma + 1) / (2 * gamma) * low / p_right + (gamma - 1) / (2 * gamma))


# <docs:sweep>
import os

rows = []
for ratio in (2, 5, 10, 20, 50):
    directory = f"ratio_{ratio}"
    os.makedirs(directory, exist_ok=True)
    case = (tube(p=f"x < 0.5 ? {ratio * 1e4} : 1e4", t_stop=(0.3, "ms"), Nx=256, Ny=2)
            .set(config.Output(run_log=f"{directory}/mallard.jsonl", report=f"{directory}/report.html"))
            .save(f"{directory}/input.toml"))
    solver = mallard.Solver(case)
    solver.set_log(lambda message: None)               # quiet: the run log has it all
    while solver.step():
        pass
    x = solver.field("CENTROID")[:, 0]
    shock = x[solver.field("RHO") > 1.05 * 0.125].max()  # the farthest gas the shock compressed
    rows.append((ratio, (shock - 0.5) / solver.time(), exact_shock_speed(ratio)))
    solver.finish()

print("p_left/p_right  shock speed [m/s]  exact [m/s]")
for ratio, speed, exact in rows:
    print(f"{ratio:14d}  {speed:17.1f}  {exact:11.1f}")
np.savetxt("sweep.csv", rows, delimiter=",", header="ratio,shock_speed,exact", comments="")
# </docs:sweep>
for ratio, speed, exact in rows:
    assert abs(speed - exact) < 0.05 * exact, (ratio, speed, exact)
