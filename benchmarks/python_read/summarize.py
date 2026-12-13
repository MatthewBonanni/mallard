"""The table of a run of run.sh: for each case, file and task, the best of its repeats (time in the script, whole
script's wall time and peak memory, each the least of the repeats) of the package and of pvbatch, and whether
the values the two saved to npy/ agree.

Usage: python summarize.py read.csv [--npy npy] [--json OUT.json]
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--npy", default="npy")
ap.add_argument("--json")
args = ap.parse_args()

runs = defaultdict(list)
with open(args.csv) as f:
    for case, file, task, tool, _, script, _, wall, rss in csv.reader(f):
        if script != "failed":
            runs[case, file, task, tool].append((float(script), float(wall), int(rss) / 1024))


def agreement(case, file, task):
    a, b = (os.path.join(args.npy, f"{case}_{file.split('.')[0]}_{task}_{tool}.npy") for tool in ("mallard", "pvbatch"))
    if not (os.path.exists(a) and os.path.exists(b)):
        return "n/a"
    a, b = np.load(a), np.load(b)
    if a.shape != b.shape:
        return f"shapes {a.shape} / {b.shape}"
    if np.array_equal(a, b):
        return "identical"
    return f"max rel. diff {np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)):.1e}"


rows = []
for case, file, task in dict.fromkeys(k[:3] for k in runs):
    best = {tool: [min(x[i] for x in runs[case, file, task, tool]) for i in range(3)]
            for tool in ("mallard", "pvbatch") if runs[case, file, task, tool]}
    if len(best) == 2:
        rows.append(dict(case=case, file=file, task=task, mallard=best["mallard"], pvbatch=best["pvbatch"],
                         agreement=agreement(case, file, task)))

print("| Case | File | Task | In the script (s) | Whole script (s) | Peak memory (MB) | Values |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    m, p = r["mallard"], r["pvbatch"]
    print(f"| {r['case']} | {r['file']} | {r['task']} | {m[0]:.2f} / {p[0]:.2f} | {m[1]:.2f} / {p[1]:.2f} "
          f"| {m[2]:.0f} / {p[2]:.0f} | {r['agreement']} |")
if args.json:
    with open(args.json, "w") as f:
        json.dump(rows, f, indent=1)
        f.write("\n")
