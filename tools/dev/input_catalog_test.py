#!/usr/bin/env python3
"""Tests of input_catalog.py's build requirements: builds whose catalog would differ from CI's are refused."""
import json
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


if __name__ == "__main__":
    unittest.main()
