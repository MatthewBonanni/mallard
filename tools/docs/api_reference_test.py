#!/usr/bin/env python3
"""Tests of the API references' checks, tools/docs/cpp_api.py and python_api.py (run by tools/dev/precheck.sh)."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpp_api  # noqa: E402
import python_api  # noqa: E402

HEADER = cpp_api.ROOT / "include" / "mallard" / "test.h"


def missing(text):
    decls = cpp_api.Parser(text, HEADER).scope("", "public")
    return [entry.rsplit(": ", 1)[1] for entry in cpp_api.undocumented(decls, HEADER)]


class Undocumented(unittest.TestCase):
    def test_a_public_member_without_a_comment_is_reported(self):
        text = """namespace mallard {
/** @brief A thing. */
class Thing {
    public:
        /** @brief Does it. */
        void run();
        int count() const;
        int size = 0;
    private:
        int hidden();
};
}
"""
        self.assertEqual(missing(text), ["mallard::Thing::count", "mallard::Thing::size"])

    def test_trailing_comments_document_members_and_enumerators(self):
        text = """namespace mallard {
/** @brief A record. */
struct Record {
    int a = 0;  ///< the first
    int b = 0;
};
/** @brief Kinds. */
enum class Kind : int {
    one,  ///< the first
    two,
};
}
"""
        self.assertEqual(missing(text), ["mallard::Record::b", "mallard::Kind::two"])

    def test_overloads_share_a_comment_and_special_members_need_none(self):
        text = """namespace mallard {
/** @brief A value. */
class Value {
    public:
        /** @brief From a number. */
        Value(double x);
        Value(int i);
        ~Value();
        Value(const Value &) = delete;
        Value & operator=(Value &&) noexcept;
        Value & operator+=(const Value & other);
};
}
"""
        self.assertEqual(missing(text), ["mallard::Value::operator+="])


class PythonCoverage(unittest.TestCase):
    def package(self, init, post="def extract():\n    \"\"\"Extracts.\"\"\"\n"):
        d = Path(tempfile.mkdtemp())
        (d / "__init__.py").write_text(init)
        (d / "post.py").write_text(post)
        return d

    def test_a_public_name_left_out_of_the_reference_is_reported_and_so_is_a_removed_one(self):
        d = self.package('__all__ = ["open", "added", "post"]\n',
                         post="def extract():\n    \"\"\"E.\"\"\"\n\ndef new():\n    \"\"\"N.\"\"\"\n")
        sections = [("Reading", "reader", "mallard.", ["open", "removed"]),
                    ("post", "post", "mallard.post.", ["extract", "gone"])]
        with mock.patch.object(python_api, "PACKAGE", d), mock.patch.object(python_api, "SECTIONS", sections):
            missing, stale = python_api.coverage()
        self.assertEqual(missing, ["added", "post.new"])
        self.assertEqual(stale, ["removed", "post.gone"])

    def test_an_attribute_takes_the_comment_of_the_member_it_binds_not_of_its_name(self):
        lines = python_api.results_reference()
        self.assertTrue(any(line.startswith("| `default` | str | as TOML; empty if required") for line in lines))


if __name__ == "__main__":
    unittest.main()
