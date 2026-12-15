"""ParaView's side of the read benchmark (benchmarks/README.md): what read_mallard.py does, with the reader
OpenDataFile picks. Only the arrays used are enabled, and they are taken from the filters' own output
(GetClientSideObject), without the copy of servermanager.Fetch. `probe` is ProbeLocation at the point, updated
at each time; `average` is TemporalStatistics' average alone.

Usage: pvbatch read_pvbatch.py PATH TASK [--npy NPY] [--point X,Y,Z]
"""
import argparse
import time

import numpy as np
from paraview import simple
from vtkmodules.numpy_interface import dataset_adapter as dsa

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("task", choices=["open", "field", "one", "series", "probe", "average"])
ap.add_argument("--npy")
ap.add_argument("--point")
args = ap.parse_args()
task = args.task

t0 = time.perf_counter()
r = simple.OpenDataFile(args.path)
out, check = np.zeros(0), 0.0
if task != "open":
    for prop in ("CellArrayStatus", "CellArrays"):
        if r.GetProperty(prop) is not None:
            r.SetPropertyWithName(prop, ["RHO", "U"] if task == "one" else ["RHO"])
            break
    tv = r.TimestepValues
    times = [float(t) for t in tv] if hasattr(tv, "__len__") else [float(tv or 0.0)]


def output(proxy, t=None):
    proxy.UpdatePipeline(time=t) if t is not None else proxy.UpdatePipeline()
    return dsa.WrapDataObject(proxy.GetClientSideObject().GetOutputDataObject(0))


def array(a):
    if isinstance(a, dsa.VTKCompositeDataArray):
        return np.concatenate([np.asarray(x) for x in a.Arrays])
    return np.asarray(a)


if task == "field":
    out = array(output(r, times[-1]).CellData["RHO"])
    check = out.sum()
elif task == "one":
    d = output(r, times[-1])
    out, u = array(d.CellData["RHO"]), array(d.CellData["U"])
    check = out.sum() + u.sum() + array(d.Points).sum()
elif task == "series":
    for t in times:
        out = array(output(r, t).CellData["RHO"])
        check += out.sum()
elif task == "probe":
    probe = simple.ProbeLocation(Input=r, ProbeType="Fixed Radius Point Source")
    probe.ProbeType.Center = [float(x) for x in args.point.split(",")]
    out = np.array([array(output(probe, t).PointData["RHO"])[0] for t in times])
    check = out.sum()
elif task == "average":
    stats = simple.TemporalStatistics(Input=r, ComputeMinimum=0, ComputeMaximum=0, ComputeStandardDeviation=0)
    out = array(output(stats).CellData["RHO_average"])
    check = out.sum()
print(f"READ {time.perf_counter() - t0:.4f} {check:.10e}")
if args.npy:
    np.save(args.npy, out)
