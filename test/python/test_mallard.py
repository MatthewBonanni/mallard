"""The Python package (tools/mallard) on the output of a run of test/data/formats/snapshots.toml.

Needs a build with -DMallard_ENABLE_PYTHON=ON and HDF5: MALLARD_EXECUTABLE (or mallard on PATH) and its library.
"""
import gc
import os
import shutil
import subprocess
import sys
import tarfile

import numpy as np
import pytest

import mallard

HERE = os.path.dirname(os.path.abspath(__file__))
FORMATS = os.path.join(HERE, "..", "data", "formats")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    d = tmp_path_factory.mktemp("run")
    shutil.copy(os.path.join(FORMATS, "snapshots.toml"), d)
    subprocess.run([mallard._lib.executable(), "-i", "snapshots.toml", "--kokkos-num-threads=2"], cwd=d,
                   check=True, capture_output=True)
    return d


SERIES = ["snapshots_vtkhdf.vtkhdf.series", "snapshots_series.vtkhdf", "snapshots_vtu.pvd", "snapshots_xdmf.xmf"]


def cell_corners(g):
    """Each cell's corner coordinates, sorted, so that cells compare whatever their point numbering."""
    return [np.array(sorted(map(tuple, g.points[g.connectivity[a:b]]))) for a, b in zip(g.offsets[:-1], g.offsets[1:])]


def test_every_format_holds_the_same_snapshots(run):
    files = [mallard.open(run / name) for name in SERIES]
    for f in files:
        assert [(s.t, s.step) for s in f.snapshots] == [(s.t, s.step) for s in files[0].snapshots]
        assert f.fields["U"].components == 3 and f.fields["RHO"].units == "kg m-3"
        for k in range(len(f.snapshots)):
            np.testing.assert_array_equal(f.read("RHO", k), files[0].read("RHO", k))
            np.testing.assert_array_equal(f.read("U", k), files[0].read("U", k))
        ref = cell_corners(files[0].geometry())
        assert all(np.array_equal(a, b) for a, b in zip(cell_corners(f.geometry()), ref))


def test_values_line_up_with_their_cells(run):
    # The initial density is 1 + 0.3 x + 0.2 y^2, whose average over a cell of height h is 1 + 0.3 xc + 0.2 (yc^2 + h^2 / 12)
    f = mallard.open(run / "snapshots_vtkhdf.vtkhdf.series")
    g = f.geometry(0)
    assert g.n_cells == f.mesh["cells"] == 30 and set(g.types) == {9}
    corners = [g.points[g.connectivity[a:b]] for a, b in zip(g.offsets[:-1], g.offsets[1:])]
    xc = np.array([c[:, 0].mean() for c in corners])
    yc = np.array([c[:, 1].mean() for c in corners])
    h = np.array([np.ptp(c[:, 1]) for c in corners])
    np.testing.assert_allclose(f.read("RHO", 0), 1 + 0.3 * xc + 0.2 * (yc**2 + h**2 / 12), rtol=1e-12)


def test_read_all_is_every_snapshot(run):
    f = mallard.open(run / "snapshots_series.vtkhdf")
    u = f.read_all("U")
    assert u.shape == (2, 30, 3)
    for k in range(2):
        np.testing.assert_array_equal(u[k], f.read("U", k))
    np.testing.assert_array_equal(f["RHO"], f.read("RHO", -1))
    with pytest.raises(IndexError):
        f.read("RHO", 2)


def test_series_of_a_directory_is_every_snapshot_in_time_order(run):
    pairs = mallard.series(run, "snapshots_vtkhdf*")
    assert [f.snapshots[i].step for f, i in pairs] == [0, 1]
    files = mallard.series(run)
    assert len(files) == len(SERIES) * 2 and [f.snapshots[i].t for f, i in files] == sorted(f.snapshots[i].t for f, i in files)
    f, i = mallard.series(run / "snapshots_series.vtkhdf")[-1]
    np.testing.assert_array_equal(f.read("RHO", i), mallard.open(run / "snapshots_vtkhdf_000001.vtkhdf")["RHO"])


def test_pure_python_listing_reads_each_snapshot_of_a_series_index_once(run):
    from mallard.vtu import read_vtu_cells, series
    snaps = series(str(run), "snapshots_series*.vtkhdf")
    assert [read_vtu_cells(s)[4]["TIME"] for s in snaps] == [s.t for s in mallard.open(run / "snapshots_series.vtkhdf").snapshots]


def test_listing_a_directory_leaves_out_high_order_views():
    from mallard.reader import is_high_order_view
    for name in ["flow_high_order.vtkhdf", "flow_high_order.vtkhdf.series", "flow_high_order_000010.vtkhdf",
                 "flow_high_order.pvd", "flow_high_order_000010.vtu", "flow_high_order_000010.pvtu"]:
        assert is_high_order_view(name) and not is_high_order_view(name, "flow_high_order*")
    for name in ["flow.vtkhdf", "flow_000010.vtu", "high_order.vtkhdf", "flow_high_order_000010.restart"]:
        assert not is_high_order_view(name)


def test_triangles_cover_each_cell_once(run):
    g = mallard.open(run / "snapshots_series.vtkhdf").geometry()
    triangles, cell = g.triangles()
    assert triangles.shape == (2 * g.n_cells, 3) and np.array_equal(np.bincount(cell), np.full(g.n_cells, 2))
    p = g.points[triangles]
    area = 0.5 * np.abs(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2])
    cell_area = np.bincount(cell, weights=area)
    corners = [g.points[g.connectivity[a:b]] for a, b in zip(g.offsets[:-1], g.offsets[1:])]
    np.testing.assert_allclose(cell_area, [np.ptp(c[:, 0]) * np.ptp(c[:, 1]) for c in corners], rtol=1e-12)


def lagrange_nodes(vtk_type, p):
    """The nodes of a straight-sided Lagrange triangle (unit right triangle) or quadrilateral (unit square) of order p,
    in VTK's order: corners, edge nodes edge by edge (triangle 0-1, 1-2, 2-0; quadrilateral 0-1, 1-2, 3-2, 0-3), interior."""
    t = np.arange(1, p) / p
    if vtk_type == 69:
        corners = [(0, 0), (1, 0), (0, 1)]
        edges = [np.c_[t, 0 * t], np.c_[1 - t, t], np.c_[0 * t, 1 - t]]
        interior = [(i / p, j / p) for j in range(1, p) for i in range(1, p - j)]
    else:
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        edges = [np.c_[t, 0 * t], np.c_[1 + 0 * t, t], np.c_[t, 1 + 0 * t], np.c_[0 * t, t]]
        interior = [(i / p, j / p) for j in range(1, p) for i in range(1, p)]
    xy = np.vstack([corners, *edges, np.reshape(interior, (-1, 2))])
    return np.c_[xy, np.zeros(len(xy))]


@pytest.mark.parametrize("vtk_type, p, area", [(69, 2, 0.5), (69, 3, 0.5), (69, 4, 0.5), (70, 2, 1.0), (70, 3, 1.0)])
def test_triangles_of_lagrange_cells_fan_their_outline(vtk_type, p, area):
    points = lagrange_nodes(vtk_type, p)
    g = mallard.reader.Geometry(points, np.array([0, len(points)]), np.arange(len(points)), np.array([vtk_type]))
    triangles, cell = g.triangles()
    q = points[triangles]
    signed = 0.5 * np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])[:, 2]
    assert np.all(cell == 0) and np.all(signed >= -1e-14)
    np.testing.assert_allclose(signed.sum(), area, rtol=1e-12)


def test_restart_files(run):
    f = mallard.open(run / "snapshots_000001.restart")
    assert f.kind == "restart" and f.snapshots[0].step == 1
    snapshot = mallard.open(run / "snapshots_vtkhdf.vtkhdf.series")
    np.testing.assert_array_equal(f.read("RHO"), snapshot.read("RHO", 1))
    with pytest.raises(RuntimeError, match="holds no mesh"):
        f.geometry()


def test_probes_and_tables(run):
    csv = mallard.open(run / "snapshots_probe.csv")
    h5 = mallard.open(run / "snapshots_probe.h5")
    assert h5.kind == "probe" and csv.kind == "table"
    np.testing.assert_array_equal(h5.read_all("RHO").ravel(), csv.read_all("RHO"))
    np.testing.assert_allclose(h5.geometry().points[:, 0], [0.1, 0.5, 0.9])
    integrals = mallard.open(run / "snapshots_integrals.csv")
    np.testing.assert_array_equal(integrals.read_all("t"), integrals.times)


def test_mesh_files():
    f = mallard.open(os.path.join(FORMATS, "v0.8.0", "mesh.h5"), dim=2)
    g = f.geometry()
    assert f.kind == "mesh" and g.n_cells == f.mesh["cells"]
    assert np.all(g.points[:, 2] == 0) and g.offsets[-1] == g.connectivity.size


def test_to_xarray_gives_each_field_its_dimensions_and_cf_attributes(run):
    pytest.importorskip("xarray")
    f = mallard.open(run / "snapshots_series.vtkhdf")
    ds = f.to_xarray()
    assert list(ds.data_vars) == list(f.fields)
    assert ds["RHO"].dims == ("time", "cell") and ds["RHO"].attrs == {"units": "kg m-3", "long_name": "density"}
    assert ds["U"].dims == ("time", "cell", "component") and list(ds["component"].values) == ["x", "y", "z"]
    np.testing.assert_array_equal(ds["time"], f.times)
    assert ds["time"].attrs["units"] == "s" and list(ds["step"].values) == [0, 1]
    np.testing.assert_array_equal(ds["U"].isel(time=0), f.read("U", 0))
    np.testing.assert_array_equal(ds["RHO"].sel(time=f.times[-1]), f.read("RHO"))
    assert ds.attrs["kind"] == "snapshot" and list(f.to_xarray(["P"]).data_vars) == ["P"]


def test_to_xarray_of_probes_tables_and_meshes(run):
    pytest.importorskip("xarray")
    probe = mallard.open(run / "snapshots_probe.h5")
    assert probe.to_xarray()["RHO"].dims == ("time", "point")
    table = mallard.open(run / "snapshots_probe.csv")
    ds = table.to_xarray()
    assert ds["RHO"].dims == ("row",) and "time" not in ds.coords
    np.testing.assert_array_equal(ds["RHO"], table.read_all("RHO"))
    with pytest.raises(ValueError, match="mesh file"):
        mallard.open(os.path.join(FORMATS, "v0.8.0", "mesh.h5"), dim=2).to_xarray()


def test_to_xarray_without_xarray_names_the_extra(run, monkeypatch):
    monkeypatch.setitem(sys.modules, "xarray", None)
    with pytest.raises(ImportError, match=r"mallard-python\[xarray\]"):
        mallard.open(run / "snapshots_series.vtkhdf").to_xarray()


def test_without_mallard_errors_name_the_wheels_and_pure_readers_still_work(monkeypatch):
    from mallard import vtu
    monkeypatch.delenv("MALLARD_LIBRARY", raising=False)
    monkeypatch.delenv("MALLARD_EXECUTABLE", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(mallard._lib, "_search_dirs", lambda: [])
    mallard._lib.libraries.cache_clear()
    try:
        d = os.path.join(FORMATS, "v0.10.0")
        with pytest.raises(RuntimeError, match="uv pip install mallard-python"):
            mallard.open(os.path.join(d, "snapshots_series.vtkhdf"))
        with pytest.raises(RuntimeError, match="uv pip install mallard-solver"):
            mallard.info(os.path.join(d, "snapshots_series.vtkhdf"))
        points = vtu.read_vtu_cells(os.path.join(d, "snapshots_vtu_000000.vtu"))[0]
        assert points.shape[1] == 3 and len(points) > 0
    finally:
        mallard._lib.libraries.cache_clear()


def test_reads_view_the_readers_memory(run):
    def owner(a):
        while isinstance(a, np.ndarray):
            a = a.base
        return a

    f = mallard.open(run / "snapshots_series.vtkhdf")
    g = f.geometry(0)
    arrays = [f.read("U", 0), f.read_all("RHO"), g.points, g.offsets, g.connectivity, g.types]
    # A copy numpy allocated is the end of its base chain
    assert all(owner(a) is not None for a in arrays)
    copies = [a.copy() for a in arrays]
    f.close()
    del f, g
    gc.collect()
    mallard.open(run / "snapshots_series.vtkhdf").read("RHO", 1)
    for a, c in zip(arrays, copies):
        np.testing.assert_array_equal(a, c)


def test_run_directory(run):
    files = [os.path.basename(p) for p in mallard.run_files(run)]
    assert "snapshots_vtkhdf.vtkhdf.series" in files and "snapshots_vtkhdf_000000.vtkhdf" not in files
    records = mallard.run_record(run / "snapshots.jsonl")
    assert records[0]["type"] == "start" and records[-1]["type"] == "end"


def test_post_extract_gives_the_run_probe(run, tmp_path):
    restarts = [run / "snapshots_000000.restart", run / "snapshots_000001.restart"]
    report = mallard.post.extract(restarts, probe="line", output=tmp_path, threads=2, cwd=run)
    assert report is not None
    extracted = mallard.open(tmp_path / "snapshots_probe.csv")
    np.testing.assert_array_equal(extracted.read_all("RHO"), mallard.open(run / "snapshots_probe.csv").read_all("RHO"))


def test_command_errors(run):
    with pytest.raises(mallard.CommandError) as e:
        mallard.post.extract(run / "snapshots_000001.restart", no_such_option=True, cwd=run)
    assert e.value.returncode == 2


def test_diff_reports_differences_as_a_result(run):
    same = mallard.diff(run / "snapshots_vtkhdf_000001.vtkhdf", run / "snapshots_xdmf_000001.h5")
    assert same["exit_status"] == 0 and all(f["absolute"]["linf"] == 0 for f in same["fields"])
    changed = mallard.diff(run / "snapshots_vtkhdf_000000.vtkhdf", run / "snapshots_vtkhdf_000001.vtkhdf")
    assert changed["exit_status"] == 1 and changed["fields"][0]["absolute"]["linf"] > 0


@pytest.fixture(scope="module")
def logged_run(tmp_path_factory):
    """The run of snapshots.toml with its run record in mallard.jsonl, as mallard pack and --html need."""
    d = tmp_path_factory.mktemp("logged")
    text = open(os.path.join(FORMATS, "snapshots.toml")).read()
    (d / "input.toml").write_text(text.replace('run_log = "snapshots.jsonl"\n', ""))
    subprocess.run([mallard._lib.executable(), "-i", "input.toml", "--kokkos-num-threads=2"], cwd=d, check=True,
                   capture_output=True)
    return d


RESTARTS = ["snapshots_000000.restart", "snapshots_000001.restart"]


def mach(restart, gamma=1.4):
    r = mallard.open(restart)
    rho = r.read("RHO")
    u2 = (r.read("RHOU_X") ** 2 + r.read("RHOU_Y") ** 2) / rho**2
    p = (gamma - 1) * (r.read("RHOE") - 0.5 * rho * u2)
    return np.sqrt(u2 / (gamma * p / rho))


def test_post_derive(run, tmp_path):
    report = mallard.post.derive([run / f for f in RESTARTS], ["MACH"], latest=True, output=tmp_path, threads=2,
                                 cwd=run)
    assert len(report["snapshots"]) == 1
    derived = mallard.open(report["written"][0]["path"])
    assert len(derived.snapshots) == 1 and "MACH" in derived.fields and "RHO" not in derived.fields
    np.testing.assert_allclose(derived.read("MACH"), mach(run / RESTARTS[1]), rtol=1e-12)
    with_state = mallard.post.derive(run / RESTARTS[1], ["MACH"], with_state=True, output=tmp_path / "state",
                                     threads=2, cwd=run)
    assert "RHO" in mallard.open(with_state["written"][0]["path"]).fields


def test_post_average(run, tmp_path):
    report = mallard.post.average([run / f for f in RESTARTS], fields=["RHO"], products="none", output=tmp_path,
                                  threads=2, cwd=run)
    assert report["fields"] == ["RHO"] and report["products"] == []
    averages = mallard.open(report["written"][0])
    assert "MEAN_RHO" in averages.fields and "MEAN_P" not in averages.fields
    assert not any(name.startswith("COV_") for name in averages.fields)
    w = np.array([s["weight"] for s in report["snapshots"]])
    rho = np.array([mallard.open(run / f).read("RHO") for f in RESTARTS])
    np.testing.assert_allclose(averages.read("MEAN_RHO"), w @ rho / w.sum(), rtol=1e-12)
    one = mallard.post.average([run / f for f in RESTARTS], fields=["RHO"], steps=[1], t_start=0,
                               output=tmp_path / "one", threads=2, cwd=run)
    assert [s["snapshot"]["step"] for s in one["snapshots"]] == [1]
    assert one["window"]["start"] == 0 and one["snapshots"][0]["weight"] == pytest.approx(one["window"]["end"])


def test_post_signal(tmp_path):
    t = 0.05 * np.arange(2000)
    path = tmp_path / "probe.csv"
    with open(path, "w") as f:
        f.write("step,t,U_Y\n# units: 1,s,m s-1\n")
        for i, ti in enumerate(t):
            f.write(f"{i},{float(ti)!r},{float(0.4 * np.sin(2 * np.pi * 0.5 * ti))!r}\n")
    report = mallard.post.signal(path, "U_Y", segment=20, strouhal="1,2")
    assert report["schema"] == "mallard-signal" and report["units"] == "m s-1"
    assert report["spectrum"]["peak"]["f"] == pytest.approx(0.5, abs=1e-3)
    assert report["spectrum"]["peak"]["St"] == pytest.approx(0.25, abs=1e-3)
    assert report["spectrum"]["units"]["psd"] == "m2 s-1"
    with pytest.raises(mallard.CommandError) as error:
        mallard.post.signal(path, "U_X")
    assert error.value.returncode == 1 and "did you mean" in error.value.stderr


def test_report(logged_run, tmp_path):
    (logged_run / "report.html").unlink(missing_ok=True)
    report = mallard.report(logged_run)
    assert report["report"] == os.path.join(str(logged_run), "report.html")
    assert "<html" in open(report["report"]).read().lower()
    with pytest.raises(mallard.CommandError, match="has no mallard.jsonl") as e:
        mallard.report(tmp_path)
    assert e.value.returncode == 1


def test_pack_and_verify(logged_run, tmp_path):
    small = mallard.pack(logged_run, output=tmp_path / "small.tar")
    assert os.path.exists(small["archive"]) and small["with_outputs"] == "small"
    outputs = {f["path"] for f in small["files"] if f["role"] == "output"}
    assert "output/snapshots_probe.csv" in outputs and not any(p.endswith(".restart") for p in outputs)
    assert small["rerun"]["command"] == "mallard -i input.toml"
    none = mallard.pack(logged_run, output=tmp_path / "none.tar", with_outputs="none")
    assert not any(f["role"] == "output" for f in none["files"])

    ok = mallard.pack(small["archive"], verify=True)
    assert ok["result"] == "ok" and ok["exit_status"] == 0 and ok["problems"] == []
    with tarfile.open(small["archive"]) as t:
        t.extractall(tmp_path / "x", filter="data")
    top = small["rerun"]["directory"].split("/")[0]
    with open(tmp_path / "x" / top / "resolved.toml", "a") as f:
        f.write("\n")
    with tarfile.open(tmp_path / "tampered.tar", "w") as t:
        t.add(tmp_path / "x" / top, arcname=top)
    tampered = mallard.pack(tmp_path / "tampered.tar", verify=True)
    assert tampered["result"] == "differs" and tampered["exit_status"] == 1
    assert [p["path"] for p in tampered["problems"]] == ["resolved.toml"]

    with pytest.raises(mallard.CommandError, match="not a run directory"):
        mallard.pack(tmp_path / "tampered.tar")
