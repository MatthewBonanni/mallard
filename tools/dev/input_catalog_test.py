#!/usr/bin/env python3
"""Tests of input_catalog.py's check that a string key whose row of docs/input.md names a choice has the
accepted values in the catalog, so that front ends offer the choices instead of free text."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import input_catalog  # noqa: E402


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
