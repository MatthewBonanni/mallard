"""Batch runs for a dataset (docs/guide/api_cookbook.md#batch-runs-for-a-dataset): shock tubes at eight pressure
ratios, two at a time in worker processes, each run's final pressure field gathered into one array, as training data
for a surrogate model would be."""
import concurrent.futures
import multiprocessing
import os
import sys

import numpy as np

import mallard
from mallard import config
from tube import tube


# <docs:batch>
def start_worker():
    mallard.Session(["--kokkos-num-threads=1"])  # one session per worker process: Kokkos starts once per process


def simulate(i, ratio):
    case = (tube(p=f"x < 0.5 ? {ratio * 1e4} : 1e4", t_stop=(0.3, "ms"))
            .set(config.Output(run_log=f"runs/{i}.jsonl", report=f"runs/{i}.html")))  # files of its own
    solver = mallard.Solver(case.save(f"runs/{i}.toml"))  # and its input, to rerun any of them
    solver.set_log(lambda message: None)
    while solver.step():
        pass
    order = np.argsort(solver.field("GLOBAL_ID", memory="host"))  # the mesh's order, whatever the partition
    p = np.array(solver.field("P", memory="host"))[order]
    solver.finish()
    return p


if __name__ == "__main__":
    os.makedirs("runs", exist_ok=True)
    ratios = np.linspace(2.0, 30.0, 8)
    context = multiprocessing.get_context("spawn")       # a fresh process, without the parent's Kokkos
    with concurrent.futures.ProcessPoolExecutor(2, mp_context=context, initializer=start_worker) as pool:
        fields = list(pool.map(simulate, range(len(ratios)), ratios))
    np.savez("dataset.npz", ratio=ratios, p=np.stack(fields))
    print(f"dataset.npz: {len(fields)} runs of {fields[0].size} cells")
# </docs:batch>
    data = np.load("dataset.npz")
    assert data["p"].shape == (8, 256) and np.all(np.diff(data["p"].max(axis=1)) > 0), data["p"].max(axis=1)
    sys.exit(0)
