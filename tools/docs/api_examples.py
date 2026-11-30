"""The code blocks of the API guides, from the programs of examples/api/ that the build compiles and the tests run.

    python tools/docs/api_examples.py           rewrite them
    python tools/docs/api_examples.py --check   exit 1 if one differs from its program, or is not from one

A block is preceded by a marker naming its program, and a region of it if not the whole:

    <!-- example: examples/api/tutorial.cpp#case -->
    ```cpp
    ...
    ```

A region of a program lies between `// <docs:case>` and `// </docs:case>` (`#` in Python); markers of other
regions inside it are left out, and its lines are dedented. Every cpp and python block of the sections of
REQUIRED must have a marker, so no code there is left unbuilt or unrun. Standard library only.
"""
import argparse
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "api"
# page: the headings ("## ...") whose sections (up to the next "## ") hold only blocks from examples/api; None: all
REQUIRED = {
    "docs/guide/cpp_api.md": None,
    "docs/guide/python.md": ["## Tutorial: a case from Python", "## Running cases"],
    "docs/guide/api_cookbook.md": None,
}
MARKER = re.compile(r"^( *)<!-- example: (examples/api/[\w./-]+?)(?:#([\w-]+))? -->$")
FENCE = re.compile(r"^( *)```(\w*)$")
REGION = re.compile(r"^\s*(?://|#) <(/?)docs:([\w-]+)>\s*$")


class ExampleError(Exception):
    pass


def region(path, name):
    """The lines of a program's region (or of the whole program), without region markers, dedented."""
    file = ROOT / path
    if not file.is_file():
        raise ExampleError(f"no program {path}")
    lines, inside, found = [], name is None, False
    for line in file.read_text().splitlines():
        m = REGION.match(line)
        if m:
            if m[2] == name:
                if not m[1] and found:
                    raise ExampleError(f"{path}: region {name} begins twice")
                inside, found = not m[1], True
            continue
        if inside:
            lines.append(line)
    if name is not None and not found:
        raise ExampleError(f"{path} has no region {name}")
    if name is not None and inside:
        raise ExampleError(f"{path}: region {name} does not end")
    return textwrap.dedent("\n".join(lines)).strip("\n").splitlines()


def required_lines(page, lines):
    """The line numbers (from 0) in the sections whose blocks must come from programs."""
    sections = REQUIRED[page]
    if sections is None:
        return set(range(len(lines)))
    out, inside = set(), False
    for n, line in enumerate(lines):
        if line.startswith("## "):
            inside = line.strip() in sections
        if inside:
            out.add(n)
    return out


def sync(page):
    """The page with its marked blocks rewritten from their programs, and the problems found."""
    lines = (ROOT / page).read_text().splitlines()
    required = required_lines(page, lines)
    out, problems, n = [], [], 0
    while n < len(lines):
        line = lines[n]
        m = MARKER.match(line)
        fence = FENCE.match(line)
        if m:
            out.append(line)
            n += 1
            open_ = FENCE.match(lines[n]) if n < len(lines) else None
            if not open_ or open_[1] != m[1] or not open_[2]:
                problems.append(f"{page}:{n}: an example marker not followed by a code block at its indentation")
                continue
            end = next((k for k in range(n + 1, len(lines)) if lines[k] == open_[1] + "```"), None)
            if end is None:
                problems.append(f"{page}:{n + 1}: a code block that does not end")
                break
            try:
                code = region(m[2], m[3])
            except ExampleError as e:
                problems.append(f"{page}:{n}: {e}")
                code = lines[n + 1:end]
                code = [c[len(m[1]):] for c in code]
            out.append(lines[n])
            out += [(m[1] + c) if c else "" for c in code]
            out.append(lines[end])
            n = end + 1
            continue
        if fence and fence[2]:
            end = next((k for k in range(n + 1, len(lines)) if lines[k] == fence[1] + "```"), len(lines) - 1)
            if fence[2] in ("cpp", "python") and n in required:
                problems.append(f"{page}:{n + 1}: a {fence[2]} block without an example marker: put the code in a "
                                "program of examples/api/ and include it")
            out += lines[n:end + 1]
            n = end + 1
            continue
        out.append(line)
        n += 1
    return "\n".join(out) + "\n", problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a block differs from its program")
    args = parser.parse_args()
    stale, problems = [], []
    for page in REQUIRED:
        if not (ROOT / page).exists():
            continue
        text, found = sync(page)
        problems += found
        if text != (ROOT / page).read_text():
            stale.append(page)
            if not args.check and not found:
                (ROOT / page).write_text(text)
    if problems:
        sys.exit("api_examples.py:\n  " + "\n  ".join(problems))
    if args.check and stale:
        sys.exit(f"api_examples.py: {', '.join(stale)} differ from their programs: run python3 tools/docs/api_examples.py")


if __name__ == "__main__":
    main()
