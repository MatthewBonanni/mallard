#!/usr/bin/env python3
"""Tests of input_catalog.py: builds whose catalog would differ from CI's are refused, and how inputs' catalogs merge."""
import json
import re
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import input_catalog  # noqa: E402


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


class MergeTest(unittest.TestCase):
    def merged(self, *catalogs):
        out = {}
        for i, keys in enumerate(catalogs):
            input_catalog.merge(out, keys, 2, f"input{i}.toml")
        input_catalog.finish(out)
        return out

    def test_for_types_are_the_union_of_the_inputs_types(self):
        line = {"probes.fields": {"set": True, "type": "array", "for_types": ["line"], "references": "fields"},
                "probes.n_points": {"set": True, "type": "integer", "for_types": ["line"]}}
        point = {"probes.fields": {"set": True, "type": "array", "for_types": ["point"], "references": "fields"}}
        region = {"probes.fields": {"set": True, "type": "array", "for_types": [""], "references": "fields"},
                  "probes.n_points": {"set": True, "type": "integer", "for_types": [""]}}
        m = self.merged(line, point, region)
        self.assertEqual(m["probes.fields"]["for_types"], ["", "line", "point"])
        self.assertEqual(m["probes.fields"]["references"], "fields")
        self.assertEqual(m["probes.n_points"]["for_types"], ["", "line"])

    def test_with_is_kept(self):
        m = self.merged({"probes.copies": {"set": False, "type": "string", "with": [{"key": "region"}]}})
        self.assertEqual(m["probes.copies"]["with"], [{"key": "region"}])

    def test_requires_is_kept(self):
        need = [[{"key": "chemistry"}]]
        m = self.merged({"les.combustion": {"set": True, "type": "", "requires": need}})
        self.assertEqual(m["les.combustion"]["requires"], need)

    def physics(self, gas, equations, keys):
        """The catalog of one input: [physics] of this gas and equations, with keys (name: required) read."""
        under = {"gas": gas, "type": equations}
        out = {"physics": {"set": True, "entries": [under]},
               "physics.gas": {"set": True, "type": "string", "values": ["flamelet", "mixture", "perfect"],
                               "read_under": [{"type": equations}]},
               "physics.type": {"set": True, "type": "string", "values": ["euler", "navier_stokes"],
                                "read_under": [{"gas": gas}]}}
        for key, required in keys.items():
            out[f"physics.{key}"] = {"set": True, "type": "string", "for_types": [equations], "read_under": [under]}
            if required:
                out[f"physics.{key}"] |= {"required": True, "required_under": [under]}
        return out

    def test_applies_when_names_the_selectors_that_tell_where_a_key_is_read(self):
        m = self.merged(self.physics("perfect", "euler", {"gamma": False}),
                        self.physics("perfect", "navier_stokes", {"gamma": False}),
                        self.physics("mixture", "euler", {"mechanism": True}),
                        self.physics("mixture", "navier_stokes", {"mechanism": True, "transport": False}),
                        self.physics("flamelet", "navier_stokes", {"table": True}))
        self.assertEqual(m["physics.mechanism"]["applies_when"], [{"physics.gas": ["mixture"]}])
        self.assertTrue(m["physics.mechanism"]["required"])
        self.assertNotIn("for_types", m["physics.mechanism"])
        self.assertEqual(m["physics.transport"]["applies_when"],
                         [{"physics.gas": ["mixture"], "physics.type": ["navier_stokes"]}])
        self.assertEqual(m["physics.gamma"]["applies_when"], [{"physics.gas": ["perfect"]}])
        self.assertNotIn("applies_when", m["physics.gas"])

    def test_an_incomplete_check_does_not_say_where_a_key_is_not_read(self):
        m = {}
        input_catalog.merge(m, self.physics("perfect", "euler", {"gamma": False}), 2, "a.toml")
        input_catalog.merge(m, self.physics("mixture", "euler", {}), 2, "b.toml", complete=False)
        input_catalog.finish(m)
        self.assertNotIn("applies_when", m["physics.gamma"])

    def test_required_when_says_under_which_values_a_key_is_required(self):
        def region(kind, required):
            under = {"type": kind}
            entry = {"set": True, "type": "number", "read_under": [under]}
            return {"regions.<name>": {"set": True, "entries": [under]},
                    "regions.<name>.length": entry | ({"required": True, "required_under": [under]} if required else {})}
        m = self.merged(region("box", True), region("cylinder", False), region("disk", False))
        self.assertEqual(m["regions.<name>.length"]["required_when"], [{"regions.<name>.type": ["box"]}])
        self.assertNotIn("required", m["regions.<name>.length"])

    def test_alternatives_join_values_of_one_selector(self):
        self.assertEqual(input_catalog.alternatives({("a", "x"), ("b", "x"), ("c", "y")}, ["s", "t"], "p"),
                         [{"p.s": ["a", "b"], "p.t": ["x"]}, {"p.s": ["c"], "p.t": ["y"]}])


CATALOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "input-keys")

# String keys that take free text: files, names, units, species, expressions. Every other string key takes one of
# fixed names, which setup records (find_choice, find_option, record_options) so that the catalog lists them.
FREE_TEXT = {
    "boundaries.data.file", "boundaries.data.name", "boundaries.data.units.n_m", "boundaries.precursor.planes",
    "check.statistics", "forces.file", "initialize.balance", "initialize.data.file", "initialize.data.name",
    "initialize.file", "initialize.regions.name", "initialize.turbulence.file", "integrals.file",
    "les.combustion.flame_table", "mesh.filename", "numerics.face_reconstruction.cache_file",
    "output.divergence_report", "output.report", "output.run_log", "output.write_stencils",
    "particles.crossings.file", "particles.crossings.name", "particles.fluxes.file", "particles.fluxes.name",
    "particles.injectors.name", "particles.probes.file", "particles.probes.name", "particles.quantities.max",
    "particles.quantities.name", "particles.trajectories.file", "particles.trajectories.name", "physics.mechanism",
    "physics.phase", "physics.table", "probes.file", "probes.name", "probes.points_file", "probes.reductions_file",
    "regions.<name>.file", "regions.<name>.units", "sources.name", "sponges.balance", "statistics.conditional.file",
    "statistics.convergence.file", "statistics.spectra.file", "triggers.name", "triggers.when", "write_data.prefix",
}


def applies(entry, case):
    """Whether a key applies in a case (selector paths and their values; a selector it leaves out is "")."""
    alternatives = entry.get("applies_when")
    return not alternatives or any(all(case.get(k, "") in v for k, v in alt.items()) for alt in alternatives)


def committed():
    for name in sorted(os.listdir(CATALOG)):
        with open(os.path.join(CATALOG, name)) as f:
            yield input_catalog.urllib.parse.unquote(name[: -len(".json")]), json.load(f)


class CommittedCatalogTest(unittest.TestCase):
    def test_string_keys_of_fixed_names_list_them(self):
        unlisted = {key for key, entry in committed()
                    if entry.get("type") == "string" and not entry.get("values")
                    and not entry.get("references") and not entry.get("expression")}
        self.assertEqual(sorted(unlisted - FREE_TEXT), [], "record their accepted values, or add free text here")

    def test_efficiency_lists_its_models(self):
        entry = dict(committed())["les.combustion.efficiency"]
        self.assertEqual(entry["values"], ["charlette", "dynamic", "none"])

    def test_the_users_cases_under_each_gas_model(self):
        """Under perfect-gas Euler, a mixture's Navier-Stokes and the flamelet gas: where mechanism, phase,
        transport and table apply, are required, and what they take."""
        catalog = dict(committed())
        cases = {"perfect_euler": {"physics.gas": "perfect", "physics.type": "euler"},
                 "mixture_ns": {"physics.gas": "mixture", "physics.type": "navier_stokes"},
                 "flamelet_ns": {"physics.gas": "flamelet", "physics.type": "navier_stokes"}}
        expected = {"physics.mechanism": {"mixture_ns"}, "physics.phase": {"mixture_ns"},
                    "physics.transport": {"mixture_ns"}, "physics.table": {"flamelet_ns"},
                    "physics.gamma": {"perfect_euler"}, "physics.gas": set(cases), "physics.type": set(cases)}
        for key, where in expected.items():
            self.assertEqual({c for c, case in cases.items() if applies(catalog[key], case)}, where, key)
        self.assertTrue(catalog["physics.mechanism"]["required"])
        self.assertTrue(catalog["physics.table"]["required"])
        self.assertNotIn("required", catalog["physics.phase"])
        self.assertNotIn("required", catalog["physics.transport"])
        for key in ("physics.mechanism", "physics.phase", "physics.transport"):
            self.assertNotIn("for_types", catalog[key])
            self.assertIn('gas = "mixture"', catalog[key]["description"])
        self.assertIn("Cantera phase", catalog["physics.phase"]["description"])
        self.assertEqual(catalog["physics.transport"]["values"], ["constant_lewis", "mixture_averaged", "unity_lewis"])
        self.assertEqual(catalog["physics.transport"]["default"], '"mixture_averaged"')

    def test_combustion_les_requires_a_reacting_viscous_gas(self):
        entry = dict(committed())["les.combustion"]
        self.assertEqual(entry["requires"], [
            [{"key": "physics.gas", "value": "mixture"}, {"key": "physics.type", "value": "navier_stokes"},
             {"key": "chemistry"}, {"key": "chemistry.enabled", "value": "true"}],
            [{"key": "physics.gas", "value": "flamelet"}, {"key": "physics.type", "value": "navier_stokes"},
             {"key": "chemistry.enabled", "value": "true"}]])


SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
STRING_READ = re.compile(r"(?:const\s+)?(?:std::string|auto)\s+(\w+)\s*=\s*(?:find_value_or|find_value|find_optional)"
                         r"<std::string>\(([^;]*?)\)(?:\.value_or\([^)]*\))?\s*;", re.S)
RECORDS = re.compile(r"(?:record_options|find_option|find_choice_or|find_choice)\(((?:[^,;]*,){0,2})", re.S)
# Keys read as strings and compared with names that also take other values: a number or "burnt" (C), a count or
# "cells" (n_points); and the reactor inputs of mallard benchmark chemistry, which the key catalog does not cover
MIXED = {("physics/mixture.cpp", "C"), ("solver/probe_geometry.cpp", "n_points"),
         ("solver/chemistry_benchmark.cpp", "gas"), ("solver/chemistry_benchmark.cpp", "type")}


class SourceTest(unittest.TestCase):
    def test_string_keys_compared_with_names_record_them(self):
        """A string key setup compares with literal names (== "x", or a lookup in a map of them) must be read
        through an accessor that records the names (find_choice, find_option, record_options) somewhere."""
        files = {}
        for d, _, names in os.walk(SRC):
            if "external" in d.split(os.sep):
                continue
            for n in names:
                if n.endswith((".cpp", ".h")):
                    with open(os.path.join(d, n)) as f:
                        files[os.path.relpath(os.path.join(d, n), SRC)] = f.read()
        recorded = {lit.rpartition(".")[2] for text in files.values() for m in RECORDS.finditer(text)
                    for lit in re.findall(r'"([^"]*)"', m.group(1))}
        unrecorded = []
        for name, text in files.items():
            for m in STRING_READ.finditer(text):
                var = m.group(1)
                rest = text[m.end():m.end() + 4000]
                compared = re.search(rf'\b{var}\s*[!=]=\s*"|"[^"]*"\s*[!=]=\s*{var}\b'
                                     rf"|\.(?:find|count|contains|at)\(\s*{var}\s*\)", rest)
                keys = [k for k in re.findall(r'"([^"]*)"', m.group(2)) if re.fullmatch(r"[A-Za-z_]\w*", k)]
                if compared and not any(k in recorded for k in keys) and not any((name, k) in MIXED for k in keys):
                    unrecorded.append(f"src/{name}:{text[:m.start()].count(chr(10)) + 1}: {keys}")
        self.assertEqual(unrecorded, [], "read these keys with find_choice or find_choice_or")


if __name__ == "__main__":
    unittest.main()
