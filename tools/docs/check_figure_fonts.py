"""Check that the figures name no fonts: figstyle draws plain text in Helvetica and math in
Computer Modern as glyph outlines, so no SVG under docs/images has a <text> element with a
font-family. The GUI mockups of docs/images/design are exempt: they mimic the app's own
interface font.

    python tools/docs/check_figure_fonts.py
"""
import re
import sys
from pathlib import Path

import figstyle

ROOT = Path(__file__).resolve().parents[2]
EXEMPT = "docs/images/design/gui-"
NAMED = re.compile(r"<text\b[^>]*font-family|font-family\s*:", re.S)


def main():
    rc = figstyle._rc(figstyle.LIGHT)
    problems = []
    if rc["svg.fonttype"] != "path":
        problems.append('figstyle: svg.fonttype must be "path"')
    if rc["mathtext.fontset"] != "cm":
        problems.append('figstyle: mathtext.fontset must be "cm"')
    if rc["font.family"] != ["Helvetica"]:
        problems.append('figstyle: font.family must be ["Helvetica"]')
    for path in sorted((ROOT / "docs" / "images").rglob("*.svg")):
        rel = path.relative_to(ROOT).as_posix()
        if not rel.startswith(EXEMPT) and NAMED.search(path.read_text(encoding="utf-8")):
            problems.append(f"{rel}: names a font; redraw it with tools/docs/make_figures.py")
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
