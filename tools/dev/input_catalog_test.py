#!/usr/bin/env python3
"""Tests of tools/dev/input_catalog.py (run by tools/dev/precheck.sh): the merge of the inputs' catalogs, the builds
it refuses, whose catalog would differ from CI's, and a string key whose row of docs/input.md names a choice has the
accepted values in the catalog, so that front ends offer the choices instead of free text."""
import json
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import input_catalog  # noqa: E402


def merged(*catalogs):
    out, untyped = {}, set()
    for i, keys in enumerate(catalogs):
        input_catalog.merge(out, keys, 2, f"input{i}.toml", untyped)
    input_catalog.finish(out, untyped)
    return out


class Merge(unittest.TestCase):
    def test_types_merge_unless_an_input_reads_the_key_without_one(self):
        typed = {"p.radius": {"set": True, "type": "number", "required": True, "for_types": ["circle"],
                              "required_for": ["circle"]}}
        other = {"p.radius": {"set": False, "type": "number", "default": "1.0", "for_types": ["arc"]}}
        out = merged(typed, other)["p.radius"]
        self.assertEqual(out["for_types"], ["arc", "circle"])
        self.assertEqual(out["required_for"], ["circle"])
        untyped = {"p.radius": {"set": True, "type": "number", "required": True}}
        out = merged(typed, untyped)["p.radius"]
        self.assertNotIn("for_types", out)
        self.assertNotIn("required_for", out)

    def test_alternatives_are_required_only_if_every_input_requires_them(self):
        a = {"t": {"set": True, "alternatives": [{"keys": [["X"], ["Y"]], "required": True}]}}
        b = {"t": {"set": True, "alternatives": [{"keys": [["X"], ["Y"]], "required": False},
                                                 {"keys": [["dt"], ["cfl"]], "required": True}]}}
        self.assertEqual(merged(a)["t"]["alternatives"], [{"keys": [["X"], ["Y"]], "required": True}])
        self.assertEqual(merged(a, b)["t"]["alternatives"], [{"keys": [["X"], ["Y"]], "required": False},
                                                             {"keys": [["dt"], ["cfl"]], "required": True}])

    def test_paths_and_references_carry_through(self):
        keys = {"m.file": {"set": True, "type": "string", "path": {"io": "input", "kind": "file"}},
                "m.zone": {"set": True, "type": "string", "references": "zones"}}
        out = merged(keys)
        self.assertEqual(out["m.file"]["path"], {"io": "input", "kind": "file"})
        self.assertEqual(out["m.zone"]["references"], "zones")

    def test_models_merge_over_the_inputs(self):
        # Each input's setup records the models it lists; the catalog keeps those of every input
        a = {"les.filter_width": {"set": False, "models": {"scotti": {"docs": "docs/theory/les.md#filter-width"}}}}
        b = {"les.filter_width": {"set": False, "models": {"volume": {"docs": "docs/theory/les.md#filter-width"}}}}
        self.assertEqual(set(merged(a, b)["les.filter_width"]["models"]), {"scotti", "volume"})


def fake_mallard(d, build):
    path = os.path.join(d, "mallard")
    with open(path, "w") as f:
        f.write(f"#!/bin/sh\necho '{json.dumps({'build': build})}'\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


class RequireBuildTest(unittest.TestCase):
    def refusal(self, build):
        with tempfile.TemporaryDirectory() as d:
            try:
                input_catalog.require_build(fake_mallard(d, build))
            except SystemExit as e:
                return str(e.code)
        return None

    def test_hdf5_and_coolprop_accepted(self):
        self.assertIsNone(self.refusal({"hdf5": True, "coolprop": True}))

    def test_without_hdf5_refused(self):
        self.assertIn("-DMallard_ENABLE_HDF5=ON", self.refusal({"hdf5": False, "coolprop": True}))

    def test_without_coolprop_refused(self):
        self.assertIn("-DMallard_ENABLE_COOLPROP=ON", self.refusal({"hdf5": True, "coolprop": False}))

    def test_build_predating_the_field_refused(self):
        self.assertIn("-DMallard_ENABLE_COOLPROP=ON", self.refusal({"hdf5": True}))


def row(path, text):
    return ([path], True, text)


class UnlistedChoicesTest(unittest.TestCase):
    def test_a_named_choice_needs_values_that_have_it(self):
        catalog = {"a.two_point": {"type": "string"},
                   "a.central": {"type": "string", "values": ["reconstructed"]},
                   "a.dissipation": {"type": "string", "values": ["entropy_stable", "riemann"]}}
        errors = input_catalog.unlisted_choices(catalog, [
            row("a.two_point", "`keep` (default), KEEP; or `ranocha` |"),
            row("a.central", "`cell_averages` or `reconstructed`. Default `cell_averages` with TENO |"),
            row("a.dissipation", "`riemann` (the default) or `entropy_stable` |"),
        ])
        self.assertEqual(errors, ["a.two_point: docs/input.md names the choice keep, the catalog has no values",
                                  "a.central: docs/input.md names the choice cell_averages, not one of reconstructed"])

    def test_names_files_and_other_types_are_not_choices(self):
        catalog = {"o.file": {"type": "string"}, "o.prefix": {"type": "string"}, "o.enabled": {"type": "bool"}}
        self.assertEqual(input_catalog.unlisted_choices(catalog, [
            row("o.file", "Output file, default `forces_<zone>.csv` |"),
            row("o.prefix", "Prefix of the report. Default `\"divergence_report\"` |"),
            row("o.enabled", "`true` (default) |"),
        ]), [])


if __name__ == "__main__":
    unittest.main()
