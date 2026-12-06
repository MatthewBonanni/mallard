"""Mallard on some of a job's processes (docs/guide/python.md#running-cases): the first half of the ranks run a case
on their own communicator, and the others are free for another code. Needs a build with MPI and mpi4py:

    mpirun -n 2 python3 communicator.py
"""
import mallard

INPUT = """
[run]
n_steps = 5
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
""" + "".join(f'[[boundaries]]\nname = "{z}"\ntype = "symmetry"\n' for z in ("left", "right", "bottom", "top"))

from mpi4py import MPI
n = max(1, MPI.COMM_WORLD.Get_size() // 2)
# <docs:communicator>
from mpi4py import MPI
world = MPI.COMM_WORLD
comm = world.Split(color=int(world.Get_rank() < n))   # the first n ranks run Mallard
# </docs:communicator>
if world.Get_rank() < n:
    session = mallard.Session(comm=comm)
    solver = mallard.Solver(mallard.Case.from_toml(INPUT))
    solver.run()
    if session.rank() == 0:
        print(f"{solver.step_count()} steps on {session.size()} of {world.Get_size()} ranks")
