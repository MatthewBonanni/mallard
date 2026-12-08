#!/usr/bin/env python3
"""Check that a branch keeps the compatibility promises of docs/guide/compatibility.md.

    python tools/dev/check_compat.py [BASE]     (BASE: default origin/main)

Compares the tree it runs in with its merge base with BASE:

- input keys: a key of BASE's key catalog (docs/input-keys/) missing from this tree's has a
  rule in src/common/input_upgrade.cpp (a renamed, moved or removed key: KeyRule or
  ArrayRule), and an accepted value missing from a key's `values` has an OptionRule. Keys of
  named tables (species of a composition, columns of a data table) are a case's names, not
  Mallard's, and are left out;
- command line: a command (`### mallard ...`) or option of BASE's docs/guide/cli.md missing
  from this tree's was marked "Deprecated" in BASE;
- from 1.0: such removals land only with a major version bump (CMakeLists.txt);
- file formats: every format fixture set (test/data/formats/vX.Y.Z/) is read by a test, and
  every minor release from 1.0 in CHANGELOG.md but the newest has one.

Exits 1 and lists each break. A deliberate break (a major release, or a key that never had
an effect) lands with the pull request labeled `breaking`, which skips this check in CI.
Standard library only.
"""
import argparse
import json
import re
import subprocess
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = "docs/input-keys"
CLI_PAGE = "docs/guide/cli.md"
RULES = "src/common/input_upgrade.cpp"
FORMATS = ROOT / "test" / "data" / "formats"
FIXTURE_TESTS = ("test/format_compat_test.cpp", "test/output_reader_test.cpp")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def at_base(base, path):
    return git("show", f"{base}:{path}")


def version(cmake_text):
    m = re.search(r"project\(Mallard VERSION (\d+)\.(\d+)\.(\d+)", cmake_text)
    return tuple(int(x) for x in m.groups())


def catalog(files):
    """{key: entry} from {file name: JSON text}."""
    return {urllib.parse.unquote(name.removesuffix(".json")): json.loads(text) for name, text in files.items()}


def base_catalog(base):
    names = git("ls-tree", "--name-only", f"{base}:{CATALOG}").split()
    return catalog({n: at_base(base, f"{CATALOG}/{n}") for n in names if n.endswith(".json")})


def head_catalog():
    return catalog({f.name: f.read_text() for f in (ROOT / CATALOG).glob("*.json")})


def strings(text):
    return re.findall(r'"((?:[^"\\]|\\.)*)"', text)


def rule_groups(source):
    """The three brace groups of rules()'s table (keys, options, arrays), each a list of entries' text."""
    start = source.index("{", source.index("static const Rules table ="))
    groups, depth, entry, quote = [], 0, None, False
    for i in range(start, len(source)):
        c = source[i]
        if quote:
            quote = not (c == '"' and source[i - 1] != "\\")
            continue
        if c == '"':
            quote = True
        elif c == "{":
            depth += 1
            if depth == 2:
                groups.append([])
            elif depth == 3:
                entry = i
        elif c == "}":
            if depth == 3:
                groups[-1].append(source[entry:i + 1])
            depth -= 1
            if depth == 0:
                break
    return groups


def rules(source):
    """(key paths a key or array rule covers, (key, value) pairs an option rule covers); `[]` dropped."""
    keys, options, arrays = rule_groups(source)
    if not (keys and options and arrays):
        sys.exit(f"check_compat.py: no rules found in {RULES}: update rule_groups()")
    path = lambda s: s.replace("[]", "")
    covered_keys = {path(strings(e)[0]) for e in keys + arrays}
    covered_values = {(path(strings(e)[0]), strings(e)[1]) for e in options}
    return covered_keys, covered_values


def input_breaks(base):
    old, new = base_catalog(base), head_catalog()
    keys, values = rules((ROOT / RULES).read_text())
    named = {k for k, e in old.items() if e.get("form") == "named"}
    breaks = []
    for key in sorted(set(old) - set(new)):
        if any(key.startswith(n + ".") for n in named):
            continue
        if not any(key == k or key.startswith(k + ".") for k in keys):
            breaks.append(f"input key {key} is no longer read, and {RULES} has no rule for it: deprecate it "
                          "(a KeyRule), or, if setup still reads it, add an input that sets it up to "
                          "tools/dev/catalog_inputs/")
    for key in sorted(set(old) & set(new)):
        for value in sorted(set(old[key].get("values", [])) - set(new[key].get("values", []))):
            if (key, value) not in values:
                breaks.append(f'{key} = "{value}" is no longer accepted, and {RULES} has no rule for it: '
                              "deprecate it (an OptionRule)")
    return breaks


def cli(text):
    """{command: (deprecated, {option: deprecated})} of the help pages of docs/guide/cli.md."""
    out = {}
    for section in re.split(r"^### ", text, flags=re.M)[1:]:
        title, _, body = section.partition("\n")
        if not title.startswith("mallard"):
            continue
        page = re.search(r"^```text\n(.*?)^```", body, flags=re.M | re.S)
        page = page.group(1) if page else ""
        options, current, in_options = {}, None, False
        for line in page.splitlines():
            if line == "Options:":
                in_options = True
            elif in_options and not line.strip():
                in_options = False
            elif in_options and re.match(r"^  -", line):
                current = re.findall(r"(?<![\w-])--?[A-Za-z0-9][\w-]*", line[2:].split("  ")[0])
                for name in current:
                    options[name] = "Deprecated" in line
            elif in_options and current and "Deprecated" in line:
                for name in current:
                    options[name] = True
        description = page.split("Options:")[0]
        out[title.strip()] = ("Deprecated" in description, options)
    return out


def cli_breaks(base, major_bump):
    old, new = cli(at_base(base, CLI_PAGE)), cli((ROOT / CLI_PAGE).read_text())
    if len(old) < 10 or sum(len(o) for _, o in old.values()) < 20:
        sys.exit(f"check_compat.py: found too few commands or options in {CLI_PAGE}: update cli()")
    breaks = []

    def removed(what, deprecated):
        if not deprecated:
            breaks.append(f"{what} was removed without a deprecation: keep it as a deprecated alias for at "
                          "least one minor release (docs/design/cli.md#rules)")
        elif not major_bump:
            breaks.append(f"{what} was deprecated, but from 1.0 it is removed only in a major release")

    for command, (deprecated, options) in old.items():
        if command not in new:
            removed(f"command `{command}`", deprecated)
            continue
        for option, option_deprecated in options.items():
            if option not in new[command][1]:
                removed(f"option `{command} {option}`", option_deprecated or deprecated)
    return breaks


def fixture_breaks():
    breaks = []
    sets = sorted(d.name for d in FORMATS.iterdir() if re.fullmatch(r"v\d+\.\d+\.\d+", d.name))
    tests = "".join((ROOT / t).read_text() for t in FIXTURE_TESTS)
    for name in sets:
        if not re.search(rf"(?<![\w.]){re.escape(name)}(?![\w.])", tests):
            breaks.append(f"test/data/formats/{name}/ is read by no test: list it in {' or '.join(FIXTURE_TESTS)}")
    releases = re.findall(r"^## \[(\d+)\.(\d+)\.(\d+)\] - ", (ROOT / "CHANGELOG.md").read_text(), flags=re.M)
    minors = sorted({(int(a), int(b)) for a, b, _ in releases if int(a) >= 1})
    have = {tuple(int(x) for x in s[1:].split(".")[:2]) for s in sets}
    for major, minor in minors[:-1]:
        if (major, minor) not in have:
            breaks.append(f"release {major}.{minor} has no format fixtures: add test/data/formats/v{major}.{minor}.0/ "
                          "(test/data/formats/README.md)")
    return breaks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base", nargs="?", default="origin/main")
    given = ap.parse_args().base
    base = git("merge-base", given, "HEAD").strip()
    old, new = version(at_base(base, "CMakeLists.txt")), version((ROOT / "CMakeLists.txt").read_text())
    major_bump = new[0] < 1 or new[0] > old[0]
    breaks = input_breaks(base) + cli_breaks(base, major_bump) + fixture_breaks()
    for b in breaks:
        print(b, file=sys.stderr)
    if breaks:
        print("See docs/guide/compatibility.md and CONTRIBUTING.md#compatibility.", file=sys.stderr)
        return 1
    print(f"inputs, command line and format fixtures keep what {given} has")
    return 0


if __name__ == "__main__":
    sys.exit(main())
