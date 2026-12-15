#!/usr/bin/env python3
"""Check the links between the documentation's pages, as the website's strict build does.

    python tools/dev/check_doc_links.py

Every relative link in docs/**/*.md to a Markdown page (`page.md`, `page.md#anchor`,
`#anchor`) must name a page that exists and, with an anchor, a heading of that page (as
Python-Markdown's toc extension names it), an `{#id}` attribute, or an HTML `id`. The
website builds in strict mode, so one broken anchor stops its deploy.

Exits 1 and lists the file and line of each broken link. Standard library only.
"""
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
FENCE = re.compile(r"^ *(```|~~~)")
HEADING = re.compile(r"^(#{1,6}) +(.*?) *#*$")
ATTR_ID = re.compile(r"\{[^}]*#([\w-]+)[^}]*\}\s*$")
HTML_ID = re.compile(r"""\bid=["']([^"']+)["']""")
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INLINE_CODE = re.compile(r"`[^`]*`")


def slugify(text):
    """Python-Markdown toc's default slug of a heading's text."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links and images: their text
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("`", "").replace("*", "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    return re.sub(r"[-\s]+", "-", text)


def lines_outside_fences(path):
    fenced = False
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE.match(line):
            fenced = not fenced
            continue
        if not fenced:
            yield n, line


def anchors(path, cache={}):
    if path not in cache:
        found, seen = set(), {}
        for _, line in lines_outside_fences(path):
            found.update(HTML_ID.findall(line))
            m = HEADING.match(line)
            if not m:
                continue
            attr = ATTR_ID.search(m.group(2))
            if attr:
                found.add(attr.group(1))
                continue
            slug = slugify(m.group(2))
            k = seen.get(slug, 0)
            seen[slug] = k + 1
            found.add(slug if k == 0 else f"{slug}_{k}")
        cache[path] = found
    return cache[path]


def main():
    broken = []
    for page in sorted(DOCS.rglob("*.md")):
        for n, line in lines_outside_fences(page):
            for target in LINK.findall(INLINE_CODE.sub("", line)):
                if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("/"):
                    continue
                path, _, anchor = target.partition("#")
                if path and not path.endswith(".md"):
                    continue
                dest = (page.parent / path).resolve() if path else page
                where = f"{page.relative_to(ROOT)}:{n}: {target}"
                if not dest.is_file():
                    broken.append(f"{where}: no page {path}")
                elif anchor and anchor not in anchors(dest):
                    broken.append(f"{where}: {dest.relative_to(ROOT)} has no anchor #{anchor}")
    for b in broken:
        print(b)
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
