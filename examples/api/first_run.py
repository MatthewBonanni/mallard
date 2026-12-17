"""The first run of the Python tutorial (docs/guide/python.md#tutorial-a-case-from-python): an input file, run as mallard -i runs it.

    mallard new sod sod && cd sod && python3 first_run.py input.toml
"""
# <docs:all>
import sys

import mallard

case = mallard.Case.from_toml_file(sys.argv[1] if len(sys.argv) > 1 else "input.toml")
solver = mallard.Solver(case)
status = solver.run()  # setup, every step to the case's stop condition, the final output
print(f"{solver.step_count()} steps to t = {solver.time()} s")
sys.exit(status)
# </docs:all>
