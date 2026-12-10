"""Every file Mallard writes or reads, through its C++ reader (src/io/output_reader.h)."""
import builtins
import ctypes
import fnmatch
import json
import os
import re
from dataclasses import dataclass

import numpy as np

from . import _lib


@dataclass(frozen=True)
class Field:
    """A field of a file, as the file records it.

    - `name`: `"RHO"`, `"U"`, `"MEAN_P"`, a table's column (`"F_X_PRESSURE"`).
    - `components`: 1, or 3 for vectors (z is zero in 2D).
    - `units`: [UDUNITS](https://docs.unidata.ucar.edu/udunits/current/) units in SI base units (`"kg m-3"`,
      `"1"` for dimensionless and for every quantity of a nondimensional case); `""` where the file records none.
    - `long_name`: `"density"`, `"velocity"`, ...
    - `location`: `"cell"`, `"point"` or `"column"` (tables).
    """
    name: str
    components: int
    units: str
    long_name: str
    location: str


@dataclass(frozen=True)
class Snapshot:
    """One time of a file: a snapshot of a series, a sample of a probe file, a block of a table's rows.

    - `t`: the simulated time, in s.
    - `step`: the step, or `None` where the file records none (files written before Mallard 0.10).
    - `file`: the file holding it: the file itself, or a member of a series index.
    - `index`: its index in that file (series files, probe files, tables).
    - `run_id`: the run that wrote it, or `None` if the file does not say.
    - `block`: its snapshot block, as a dict (`reason`, `written_at`, `fields` with their stored precision,
      `statistics` of averaged fields, ...), or `None` (files written before Mallard 0.10).
    """
    t: float
    step: int | None
    file: str
    index: int
    run_id: str | None
    block: dict | None


@dataclass(frozen=True)
class Geometry:
    """The points and cells a file's values are on, in the file's order (the order of `File.read`).

    - `points`: `(n_points, 3)` coordinates, in m (z is zero in 2D).
    - `offsets`: `(n_cells + 1,)`: cell `i` is the points `connectivity[offsets[i]:offsets[i + 1]]`.
    - `connectivity`: point indices of every cell, one cell after the other.
    - `types`: the [VTK cell type](https://vtk.org/doc/nightly/html/vtkCellType_8h.html) of each cell
      (5 triangle, 9 quadrilateral, 10 tetrahedron, 12 hexahedron, 13 prism, 14 pyramid, 3 line, 4 polyline,
      7 polygon, 1 vertex); probe HDF5 files hold sample points and no cells.
    """
    points: np.ndarray
    offsets: np.ndarray
    connectivity: np.ndarray
    types: np.ndarray

    @property
    def n_cells(self):
        """The number of cells."""
        return self.offsets.size - 1

    def vertex_averages(self):
        """The average of each cell's points, `(n_cells, 3)`: the centroid of a triangle, tetrahedron or
        parallelogram, close to it for other cells; for plotting cell values at points."""
        counts = np.diff(self.offsets)
        cell = np.repeat(np.arange(self.n_cells), counts)
        sums = np.zeros((self.n_cells, 3))
        np.add.at(sums, cell, self.points[self.connectivity])
        return sums / counts[:, None]

    def triangles(self):
        """A triangle fan of each 2D cell, of its outline for Lagrange cells of any order (corners and edge points in turn):
        `(triangles, cell)`, the `(n_triangles, 3)` point indices and the cell of each triangle, for
        matplotlib's `tripcolor(points[:, 0], points[:, 1], triangles, facecolors=values[cell])`. Raises
        `ValueError` for 3D cells."""
        if np.isin(self.types, list(_VOLUME_TYPES)).any():
            raise ValueError("triangles() draws 2D cells; these are 3D cells")
        starts, sizes = self.offsets[:-1], np.diff(self.offsets)
        tris, cells = [], []
        for t, n in sorted(set(zip(self.types.tolist(), sizes.tolist()))):
            sel = np.nonzero((self.types == t) & (sizes == n))[0]
            outline = self.connectivity[starts[sel, None] + _outline(t, n)]
            for k in range(1, outline.shape[1] - 1):
                tris.append(outline[:, [0, k, k + 1]])
                cells.append(sel)
        if not tris:
            return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
        return np.vstack(tris), np.concatenate(cells)


_VOLUME_TYPES = {10, 12, 13, 14, 27, 71, 72, 73}


def _outline(vtk_type, n):
    """The corners and edge nodes of a cell around its boundary, as indices into its n nodes. VTK numbers a Lagrange
    triangle's (69) edges 0-1, 1-2, 2-0 and a Lagrange quadrilateral's (70) 0-1, 1-2, 3-2, 0-3, each after the corners."""
    if vtk_type == 69:
        p = round((np.sqrt(8 * n + 1) - 3) / 2)
        corners, edges = 3, [False, False, False]
    elif vtk_type == 70:
        p = round(np.sqrt(n)) - 1
        corners, edges = 4, [False, False, True, True]
    else:
        return np.arange(n)
    out = []
    for e, backward in enumerate(edges):
        nodes = corners + e * (p - 1) + np.arange(p - 1)
        out += [e, *(nodes[::-1] if backward else nodes)]
    return np.array(out)


class _Result:
    """A result of the reader library (a mallard_array): the arrays it returns view its memory, without a copy,
    and the last of them to go frees it."""

    def __init__(self, lib, array):
        self._lib = lib
        self.handle = array
        lib.check(array)

    def array(self, ptr, n, dtype):
        if not n:
            return np.zeros(0, dtype)
        return np.asarray(_View(self, ctypes.cast(ptr, ctypes.c_void_p).value, n, dtype))

    def __del__(self):
        if self.handle:
            self._lib.lib.mallard_array_free(self.handle)


class _View:
    def __init__(self, result, address, n, dtype):
        self.result = result
        self.__array_interface__ = {"shape": (n,), "typestr": np.dtype(dtype).str, "data": (address, False),
                                    "version": 3}


class File:
    """An open file: what it holds, and its values. `mallard.open` returns one.

    Its attributes are those of `mallard info FILE --format json`:

    - `path`, `format` (`"VTKHDF"`, `"VTU"`, `"XDMF series index (XDMF output snapshots)"`, `"restart"`, ...),
      `version` (the Mallard format version, or `None`), `dim` (2, 3 or `None`), `precision` (`"double"`,
      `"single"` or `None`), `compressed`.
    - `kind`: `"mesh"`, `"snapshot"`, `"restart"`, `"probe"` or `"table"`.
    - `fields`: `{name: Field}`, in the file's order; `species`: the species of `Y_`, `X_` and `RHOY_` fields.
    - `snapshots`: `[Snapshot]`, in time order; `times`: their times as an array.
    - `mesh`: the mesh it holds or refers to: `cells`, `points`, `cell_types`, `bounds`, `boundary_zones`,
      `cell_zones`, and `file` (the mesh file of XDMF output).
    - `global_order`: whether cell values come in the global cell order of the run's mesh (restart files, and
      XDMF and VTKHDF output of the whole mesh), so that two such files compare cell by cell.
    - `run`: the run block (the code, build, resolved input, mesh, start and `run_id` of the run that wrote
      it), as a dict; `None` if it has none.
    - `notes`: what a reader of the file should know (no units, written before a format change, ...).
    - `contents`: all of the above as the JSON dict `mallard info` prints.

    A file is also a context manager: `with mallard.open(path) as f:` closes it at the end.
    """

    def __init__(self, lib, handle):
        self._lib = lib
        self._handle = handle
        self.contents = json.loads(lib.lib.mallard_contents(handle).decode())
        c = self.contents
        self.path = c["path"]
        self.kind = c["kind"]
        self.format = c["format"]
        self.version = c["version"]
        self.dim = c["dim"]
        self.precision = c["precision"]
        self.compressed = c["compressed"]
        self.global_order = c["global_order"]
        self.mesh = c["mesh"]
        self.run = c["run"]
        self.notes = c["notes"]
        self.species = c["species"]
        self.fields = {f["name"]: Field(f["name"], f["components"], f["units"], f["long_name"], f["location"])
                       for f in c["fields"]}
        self.snapshots = [Snapshot(s["t"], s["step"], s["file"], s["index"], s["run_id"], s["snapshot"])
                          for s in c["snapshots"]]

    @property
    def times(self):
        """The time of each snapshot, in s, as an array."""
        return np.array([s.t for s in self.snapshots])

    def _snapshot(self, snapshot):
        n = len(self.snapshots)
        if not -n <= snapshot < n:
            raise IndexError(f"{self.path} has {n} snapshots; there is no snapshot {snapshot}")
        return snapshot % n

    def _values(self, array):
        result = _Result(self._lib, array)
        n = ctypes.c_uint64()
        ptr = self._lib.lib.mallard_array_values(result.handle, ctypes.byref(n))
        return result.array(ptr, n.value, np.float64)

    def _shape(self, values, field, leading=()):
        k = self.fields[field].components if field in self.fields else 1
        return values.reshape(*leading, -1, k) if k > 1 else values.reshape(*leading, -1)

    def read(self, field, snapshot=-1):
        """A field's values at a snapshot, as stored: `(n,)`, or `(n, components)` for vectors, in the order
        of `geometry()` (cells, points, or a table's rows of that snapshot). `snapshot` is a position in
        `snapshots`, negative from the end (default: the last). Values come as float64 whatever precision
        wrote them; restart files hold the conservative variables (`RHO`, `RHOU_X`, ..., `RHOE`, `RHOY_<s>`)."""
        array = self._lib.lib.mallard_read(self._handle, field.encode(), self._snapshot(snapshot))
        return self._shape(self._values(array), field)

    def read_all(self, field):
        """A field at every snapshot: `(n_snapshots, n)` or `(n_snapshots, n, components)`; for a table, its
        whole column `(n_rows,)`. One read for tables and probe HDF5 files."""
        values = self._values(self._lib.lib.mallard_read_all(self._handle, field.encode()))
        if self.kind == "table":
            return values
        n = len(self.snapshots)
        if n == 0 or values.size % n:
            raise ValueError(f"{self.path}: the snapshots of {field} differ in size; read them one by one with read()")
        return self._shape(values, field, (n,))

    def geometry(self, snapshot=-1):
        """The `Geometry` of a snapshot (default the last): the cells of snapshots and mesh files, the points
        and cells of probe files. Restart files and tables hold none: the error says where to look."""
        index = 0 if self.kind == "mesh" else self._snapshot(snapshot)
        result = _Result(self._lib, self._lib.lib.mallard_read_geometry(self._handle, index))
        dp = ctypes.POINTER(ctypes.c_double)()
        op, cp = ctypes.POINTER(ctypes.c_uint64)(), ctypes.POINTER(ctypes.c_uint64)()
        tp = ctypes.POINTER(ctypes.c_uint8)()
        n = [ctypes.c_uint64() for _ in range(4)]
        self._lib.lib.mallard_array_geometry(result.handle, ctypes.byref(dp), ctypes.byref(n[0]), ctypes.byref(op),
                                             ctypes.byref(n[1]), ctypes.byref(cp), ctypes.byref(n[2]),
                                             ctypes.byref(tp), ctypes.byref(n[3]))
        # Offsets and connectivity are uint64, read as int64 (indices below 2^63) for numpy's indexing
        return Geometry(result.array(dp, n[0].value, np.float64).reshape(-1, 3),
                        result.array(op, n[1].value, np.int64), result.array(cp, n[2].value, np.int64),
                        result.array(tp, n[3].value, np.uint8))

    def to_xarray(self, fields=None):
        """The file as an [xarray](https://docs.xarray.dev) `Dataset`, one variable per field (`fields`, a list
        of names, selects some): over `time` and `cell` (`point` for probe files), and `component` (`x`, `y`,
        `z`) for vectors; a table's columns over `row`. Each variable has its field's `units` and `long_name`
        as attributes, where the file records them; the coordinate `time` is the snapshots' times, in s, and
        `step` their steps where the file records them. The values are `read_all`'s, without a copy. Needs
        xarray: `pip install "mallard-python[xarray]"`. Raises `ValueError` for mesh files, which hold no
        values, and for series whose snapshots differ in size."""
        try:
            import xarray as xr
        except ImportError:
            raise ImportError('File.to_xarray() needs xarray: pip install "mallard-python[xarray]"') from None
        if self.kind == "mesh":
            raise ValueError(f"{self.path} is a mesh file, which holds no values; read it with geometry()")
        table = self.kind == "table"
        coords = {}
        if not table:
            coords["time"] = ("time", self.times, {"units": "s", "long_name": "time"})
            steps = [s.step for s in self.snapshots]
            if None not in steps:
                coords["step"] = ("time", np.array(steps, np.int64))
        variables = {}
        for name in self.fields if fields is None else fields:
            field = self.fields[name]
            dims = ("row",) if table else ("time", "point" if field.location == "point" else "cell")
            if field.components > 1:
                dims += ("component",)
                coords["component"] = ("component", ["x", "y", "z"][:field.components])
            attrs = {k: v for k, v in (("units", field.units), ("long_name", field.long_name)) if v}
            variables[name] = xr.Variable(dims, self.read_all(name), attrs)
        attrs = {k: getattr(self, k) for k in ("path", "format", "kind", "dim", "precision", "version")
                 if getattr(self, k) is not None}
        return xr.Dataset(variables, coords=coords, attrs=attrs)

    def __getitem__(self, field):
        """`f["RHO"]` is `f.read("RHO")`: the last snapshot."""
        return self.read(field)

    def close(self):
        """Releases the file; `del` and the end of a `with` block do too."""
        if self._handle:
            self._lib.lib.mallard_close(self._handle)
            self._handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def __repr__(self):
        return f"<mallard.File {self.path}: {self.kind}, {self.format}, {len(self.snapshots)} snapshots>"


def open(path, dim=None):
    """Opens any file Mallard writes or reads and returns a `File`: snapshots (`.vtkhdf`, `.vtu`, `.pvtu`,
    `.h5` and the series indexes `.vtkhdf.series`, `.pvd`, `.xmf`), restart files (compressed too), probe
    files (`.csv`, `.h5`, `.vtkhdf`, `.pvd` of `.vtp`), CSV tables (forces, integrals, probe reductions,
    spectra) and mesh files (`.msh`, `.cas`, `.cgns`, Mallard HDF5 meshes, OpenFOAM cases). Output files are
    read whatever the dimension of the library; a mesh file is read by the library of its dimension: `dim`, or
    each library found in turn. Raises `RuntimeError` with the reader's message (a missing file, a file
    Mallard did not write, a format version newer than the library reads)."""
    path = os.fspath(path)
    libs = _lib.libraries()
    if dim is not None:
        libs = [lib for lib in libs if lib.dim == dim] or libs
    error = None
    for lib in libs:
        handle = lib.lib.mallard_open(path.encode())
        if handle:
            return File(lib, handle)
        error = error or lib.lib.mallard_error().decode()
    raise RuntimeError(error)


def run_files(directory):
    """The output files of a run directory, sorted: its series indexes and the snapshots no index lists,
    restart files, probe and CSV files, one level of subdirectories (`solut/`) included; members of an index
    are listed through it."""
    lib = _lib.libraries()[0]
    array = lib.check(lib.lib.mallard_run_files(os.fspath(directory).encode()))
    try:
        return json.loads(lib.lib.mallard_array_text(array).decode())
    finally:
        lib.lib.mallard_array_free(array)


HIGH_ORDER_VIEW = re.compile(r"_high_order(_\d+)?\.(vtkhdf|vtkhdf\.series|pvd|pvtu|vtu)$")


def is_high_order_view(path, pattern="*"):
    """Whether a file of a directory is a snapshot's high-order view (`PREFIX_high_order...`) that `pattern`
    does not name: another view of the snapshots beside it, which listing a directory leaves out."""
    return "high_order" not in pattern and HIGH_ORDER_VIEW.search(os.path.basename(path)) is not None


def series(path, pattern="*"):
    """The snapshots of a series, as `(File, index)` pairs in time order (then step): of a series index or
    snapshot file, or of every series index and snapshot file in a directory (not its subdirectories) whose
    name matches `pattern`, as `run_files` lists them, but files still being written and high-order views
    (`PREFIX_high_order...`, unless `pattern` names them). `file.read(field, index)` reads one."""
    path = os.fspath(path)
    if os.path.isdir(path):
        paths = [p for p in run_files(path) if os.path.samefile(os.path.dirname(p), path)
                 and fnmatch.fnmatch(os.path.basename(p), pattern) and not p.endswith(".partial")
                 and not is_high_order_view(p, pattern)]
    else:
        paths = [path]
    pairs = []
    for p in paths:
        f = open(p)
        if f.kind == "snapshot":
            pairs += [(f, i) for i in range(len(f.snapshots))]

    def order(pair):
        s = pair[0].snapshots[pair[1]]
        return s.t, -1 if s.step is None else s.step
    return sorted(pairs, key=order)


def run_record(path):
    """The records of a run record (`[output] run_log`): a run directory's `mallard.jsonl`, or the file
    itself. A list of dicts in the order written, each with its `type`: `start` (the run block, placement,
    setup times), `progress`, `output` (a snapshot written: its files with their sizes and SHA-256), `event`,
    `divergence`, `warning`, `error` and `end` (how the run ended), as the
    [run record](output.md#run-record-mallardjsonl) describes them."""
    path = os.fspath(path)
    with builtins.open(os.path.join(path, "mallard.jsonl") if os.path.isdir(path) else path) as f:
        return [json.loads(line) for line in f if line.strip()]
