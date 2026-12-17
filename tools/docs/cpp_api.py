"""The reference of the C++ API (docs/guide/cpp_api_reference.md), from the headers of include/mallard/.

    python tools/docs/cpp_api.py           rewrite it
    python tools/docs/cpp_api.py --check   exit 1 if out of date, or if a public symbol has no documentation

Reads include/mallard/*.h (standard library only, no compiler) and writes every public symbol, with its
declaration and Doxygen comment, between the GENERATED markers of the page. A public declaration without a comment
fails both modes, so a symbol cannot be added undocumented, and the page is regenerated from the headers, so one
that disappears leaves the page. Special members (destructors, copy and move operations) need no comment; the
typed configs (config.h, generated with a comment on each setter) are listed as a table of classes and setters.
`mallard::X` and `Class::member` names in backticks in the C++ guides must name a symbol of the headers.
"""
import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEADERS = ROOT / "include" / "mallard"
PAGE = ROOT / "docs" / "guide" / "cpp_api_reference.md"
GUIDES = [ROOT / "docs" / "guide" / "cpp_api.md", ROOT / "docs" / "guide" / "api_cookbook.md"]
BEGIN, END = "<!-- BEGIN GENERATED reference -->", "<!-- END GENERATED reference -->"


@dataclass
class Decl:
    """A declaration: a function, variable, alias, macro, or a type with its members."""
    kind: str             # "function", "variable", "alias", "macro", "class", "struct", "enum", "enumerator"
    name: str
    text: str             # as written, without its body
    doc: str = ""
    access: str = "public"
    line: int = 0
    members: list = field(default_factory=list)
    special: bool = False  # destructor, copy or move operation: needs no comment
    base: str = ""
    raw: str = ""          # a function's declaration with its constructor initializers
    qualified: str = ""    # with its namespaces and classes: "mallard::Solver::step"


class ParseError(Exception):
    pass


def clean_doc(raw):
    """A Doxygen comment's text as Markdown: @brief dropped, @param and @return as list items."""
    body = raw.strip()
    if body.startswith("/**"):
        body = body[3:-2]
        lines = [re.sub(r"^\s*\*? ?", "", line) for line in body.splitlines()]
    else:
        lines = [body[4:] if body.startswith("///<") else body[3:]]
    text = "\n".join(line.rstrip() for line in lines).strip()
    text = re.sub(r"@brief\s+", "", text)
    paragraphs, items = [], []
    for part in re.split(r"\n(?=\s*@(?:param|return)\b)", text):
        part = " ".join(part.split())
        m = re.match(r"@param\s+(\w+)\s+(.*)", part)
        if m:
            items.append(f"- `{m[1]}`: {m[2]}")
        elif part.startswith("@return"):
            items.append(f"- Returns: {part[len('@return'):].strip()}")
        elif part:
            paragraphs.append(part)
    return "\n\n".join(paragraphs + (["\n".join(items)] if items else []))


class Parser:
    """A scanner of the headers' declarations: comments, preprocessor lines, namespaces, types and members."""

    def __init__(self, text, path):
        self.s, self.i, self.path = text, 0, path

    def line(self, i=None):
        return self.s.count("\n", 0, self.i if i is None else i) + 1

    def fail(self, message):
        raise ParseError(f"{self.path.relative_to(ROOT)}:{self.line()}: {message}")

    def skip_space(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def balanced(self, open_, close):
        """From an opening bracket at i, past its closing one; returns the text inside."""
        depth, start = 0, self.i
        while self.i < len(self.s):
            c = self.s[self.i]
            if c == '"':
                self.i = self.s.index('"', self.i + 1) + 1
                while self.s[self.i - 2] == "\\":
                    self.i = self.s.index('"', self.i) + 1
                continue
            if self.s.startswith("//", self.i):
                self.i = self.s.index("\n", self.i)
                continue
            if c == open_:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    self.i += 1
                    return self.s[start + 1:self.i - 1]
            self.i += 1
        self.fail(f"unbalanced {open_}")

    def scope(self, owner, access):
        """Declarations up to the closing brace of a namespace or type (or the end of the file)."""
        decls, doc = [], ""
        while True:
            self.skip_space()
            if self.i >= len(self.s):
                return decls
            s, i = self.s, self.i
            if s.startswith("}", i):
                self.i += 1
                return decls
            if s.startswith("/**", i):
                end = s.index("*/", i) + 2
                doc, self.i = clean_doc(s[i:end]), end
                continue
            if s.startswith("///<", i):
                end = s.index("\n", i)
                if not decls:
                    self.fail("///< with no declaration before it")
                decls[-1].doc = (decls[-1].doc + " " if decls[-1].doc else "") + clean_doc(s[i:end])
                self.i = end
                continue
            if s.startswith("//", i):
                self.i = s.index("\n", i)
                continue
            if s.startswith("#", i):
                end = i
                while True:
                    end = s.index("\n", end)
                    if s[end - 1] != "\\":
                        break
                    end += 1
                directive, self.i = s[i:end], end
                m = re.match(r"#define\s+(\w+)", directive)
                if m and not m[1].endswith("_H") and not any(d.name == m[1] for d in decls):
                    decls.append(Decl("macro", m[1], directive, doc, line=self.line(i)))
                    doc = ""
                continue
            m = re.match(r"(public|private|protected)\s*:", s[i:])
            if m:
                access, self.i = m[1], i + m.end()
                continue
            m = re.match(r"namespace\s+([\w:]+)\s*\{", s[i:])
            if m:
                self.i = i + m.end()
                decls.append(Decl("namespace", m[1], "", doc, line=self.line(i), members=self.scope(m[1], "public")))
                doc = ""
                continue
            decls.append(self.declaration(owner, access, doc))
            doc = ""

    def declaration(self, owner, access, doc):
        start, line = self.i, self.line()
        while True:
            c = self.s[self.i]
            if c == "(":
                self.balanced("(", ")")
                continue
            if c == "<" and re.search(r"(template|[\w:])\s*$", self.s[start:self.i]):
                self.balanced("<", ">")
                continue
            if c == ";":
                text = " ".join(self.s[start:self.i].split())
                self.i += 1
                return self.make(text, owner, access, doc, line)
            if c == "{":
                text = " ".join(self.s[start:self.i].split())
                m = re.match(r"(?:enum\s+class|class|struct)\s+(?:MALLARD_VISIBLE\s+)?(\w+)", text)
                if m:
                    kind = "enum" if text.startswith("enum") else text.split()[0]
                    self.i += 1
                    if kind == "enum":
                        members = self.enumerators()
                    else:
                        members = self.scope(m[1], "private" if kind == "class" else "public")
                    self.skip_space()
                    if self.s.startswith(";", self.i):
                        self.i += 1
                    base = re.search(r":\s*public\s+([\w:]+)", text)
                    return Decl(kind, m[1], text, doc, access, line, members, base=base[1] if base else "")
                self.balanced("{", "}")
                self.skip_space()
                if self.s.startswith(";", self.i):
                    self.i += 1
                return self.make(text, owner, access, doc, line)
            self.i += 1
            if self.i >= len(self.s):
                self.fail("a declaration without its end")

    def enumerators(self):
        items, doc = [], ""
        self.i -= 1
        body_start = self.i
        body = self.balanced("{", "}")
        for raw in re.finditer(r"(/\*\*.*?\*/)|(///<[^\n]*)|(\w+)\s*(?:=\s*[^,\n]+)?,?", body, re.S):
            if raw[1]:
                doc = clean_doc(raw[1])
            elif raw[2]:
                items[-1].doc = clean_doc(raw[2])
            else:
                items.append(Decl("enumerator", raw[3], raw[3], doc, line=self.line(body_start)))
                doc = ""
        return items

    def make(self, text, owner, access, doc, line):
        if text.startswith("using "):
            name = re.match(r"using\s+(\w+)", text)[1]
            return Decl("alias", name, text, doc, access, line)
        if text.startswith("friend ") or re.fullmatch(r"(class|struct)\s+\w+", text):
            return Decl("skip", "", text, doc, "private", line)
        declarator = re.sub(r"=\s*(delete|default)$", "", text).strip()
        m = re.search(r"(operator\s*[^\s(]+|~?\b\w+)\s*\((.*)\)[^()]*$", declarator)
        if m and "=" not in declarator[:m.start()]:
            name = m[1].replace(" ", "")
            params = m[2]
            special = (name.startswith("~") or text.endswith("= delete") or
                       (name == owner and re.fullmatch(rf"(const\s+)?{owner}\s*&&?\s*\w*", params.strip())) or
                       (name == "operator=" and re.search(rf"\b{owner}\s*&&?", params)))
            shown = re.sub(r"\)\s*:\s.*$", ")", text) if name == owner else text  # without initializers
            return Decl("function", name, shown + ";", doc, access, line, special=bool(special), raw=text)
        name = re.match(r"(.*?)(\w+)\s*(?:=.*)?$", text)
        if not name:
            raise ParseError(f"{line}: cannot read the declaration {text!r}")
        return Decl("variable", name[2], text + ";", doc, access, line)


def parse(path):
    parser = Parser(path.read_text(), path)
    return parser.scope("", "public")


def public(decls):
    return [d for d in decls if d.access == "public" and d.kind != "skip"]


def undocumented(decls, path, owner="", generated=False):
    """'path:line: name' of each public declaration without a comment."""
    out = []
    for d in public(decls):
        qualified = f"{owner}::{d.name}" if owner else d.name
        if d.kind == "namespace":
            out += undocumented(d.members, path, qualified, generated)
            continue
        constructor = d.kind == "function" and d.name == owner.rsplit("::", 1)[-1]
        if not d.doc and not d.special and not (generated and constructor):
            out.append(f"{path.relative_to(ROOT)}:{d.line}: {qualified}")
        if d.kind in ("class", "struct", "enum"):
            out += undocumented(d.members, path, qualified, generated)
    # A run of overloads shares the comment one of them has
    documented = set()
    for d in public(decls):
        if d.kind == "function" and d.doc:
            documented.add(f"{owner}::{d.name}" if owner else d.name)
    return [e for e in out if e.rsplit(": ", 1)[1] not in documented]


def groups(members):
    """Consecutive declarations of one name, as one entry."""
    out = []
    for d in members:
        if out and out[-1][0].name == d.name and d.kind == "function" and out[-1][0].kind == "function":
            out[-1].append(d)
        else:
            out.append([d])
    return out


def entry(group, heading):
    out = [f"{heading} `{group[0].qualified}`\n", "```cpp", *[d.text for d in group], "```\n"]
    docs = [d for d in group if d.doc]
    if len(group) == 1:
        out += [docs[0].doc + "\n"] if docs else []
    else:
        # A loose list: an item's doc may hold paragraphs and a list of its own
        items = [f"- `{d.text.rstrip(';')}`: " + re.sub(r"\n(?=.)", "\n    ", d.doc) for d in docs]
        out += ["\n\n".join(items) + "\n"]
    return out


def fields_table(fields):
    rows = ["| Member | Declaration | Description |", "|---|---|---|"]
    for d in fields:
        rows.append(f"| `{d.name}` | `{d.text.rstrip(';')}` | {d.doc.replace('|', '\\|').replace(chr(10), ' ')} |")
    return rows + [""]


def qualify(decls, owner):
    for d in decls:
        d.qualified = f"{owner}::{d.name}" if owner else d.name
        if d.kind in ("namespace", "class", "struct", "enum"):
            qualify(d.members, d.qualified)


def type_entry(d):
    out = [f"### `{d.qualified}`\n"]
    out += ["```cpp", d.text.replace("MALLARD_VISIBLE ", "") + ";" if d.kind != "enum" else d.text + ";", "```\n"]
    out.append(d.doc + "\n")
    members = [m for m in public(d.members) if not m.special]
    if d.kind == "enum":
        rows = ["| Value | Description |", "|---|---|"]
        rows += [f"| `{m.name}` | {m.doc} |" for m in members]
        return out + rows + [""]
    fields = [m for m in members if m.kind == "variable"]
    if fields:
        out += fields_table(fields)
    for group in groups(m for m in members if m.kind != "variable"):
        out += entry(group, "####")
    return out


def symbols(decls):
    """Every public qualified name, for the guides' check."""
    names = set()
    for d in public(decls):
        names.add(d.qualified)
        if d.kind in ("namespace", "class", "struct", "enum"):
            names |= symbols(d.members)
    return names


def api_reference(decls):
    out = []
    for d in public(decls):
        if d.kind == "namespace":
            out += api_reference(d.members)
        elif d.kind in ("class", "struct", "enum"):
            out += type_entry(d)
        else:
            out += entry([d], "###")
    return out


def config_reference(decls):
    """The typed configs as one table: class, the table it sets, its setters."""
    rows = ["| Class | Table | Setters |", "|---|---|---|"]
    for ns in decls:
        if ns.kind != "namespace":
            continue
        for d in public(ns.members):
            if d.kind != "class":
                continue
            ctor = next((m for m in public(d.members) if m.kind == "function" and m.name == d.name), None)
            raw = ctor.raw if ctor else ""
            path = re.search(r'Table\("([^"]*)"', raw)
            if "std::size_t element" in raw:
                table = "`[[" + re.search(r'Table\("([^"\[]*)', raw)[1] + "]]`, element `i`"
                cls = f"`config::{d.name}(i)`"
            elif "table_name" in raw:
                table = "`[" + re.search(r'\("([^"]*)\."', raw)[1] + ".NAME]`"
                cls = f"`config::{d.name}(NAME)`"
            elif path and path[1]:
                table, cls = f"`[{path[1]}]`", f"`config::{d.name}()`"
            else:
                table, cls = "its parent's setter", f"`config::{d.name}()`"
            setters = sorted({m.name for m in public(d.members) if m.kind == "function" and m.name != d.name})
            if d.base and d.base != "Table" and not setters:
                setters_text = f"those of `{d.base}`"
            else:
                setters_text = ", ".join(f"`{s}`" for s in setters)
            rows.append(f"| {cls} | {table} | {setters_text} |")
    return rows + [""]


def reference():
    main, config = parse(HEADERS / "mallard.h"), parse(HEADERS / "config.h")
    qualify(main, "")
    qualify(config, "")
    missing = undocumented(main, HEADERS / "mallard.h") + undocumented(config, HEADERS / "config.h", generated=True)
    if missing:
        sys.exit("cpp_api.py: public symbols without a Doxygen comment:\n  " + "\n  ".join(missing))
    other = sorted(p.name for p in HEADERS.glob("*.h") if p.name not in ("mallard.h", "config.h"))
    if other:
        sys.exit(f"cpp_api.py: include/mallard/ has headers this reference does not read: {', '.join(other)}")
    out = ["## `mallard/mallard.h`\n"] + api_reference(main)
    out += ["## `mallard/config.h`\n",
            "Typed configs (`mallard::config`): a class per table of the input, generated from the key catalog by",
            "`tools/dev/input_config.py`, with a setter per key that returns the table, so setters chain. Each",
            "setter's comment in the header is the key's row of [the input reference](../input.md). Every class",
            "derives from `mallard::config::Table`; `mallard::Case::set(table)` writes its keys.\n"]
    out += config_reference(config)
    return "\n".join(out), symbols(main) | symbols(config)


def guide_names(text):
    """`mallard::X...` and `X::y` names in backticks, outside code blocks, with their line."""
    names, fence = [], False
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        for span in re.findall(r"`([^`]+)`", line):
            for m in re.finditer(r"\b(mallard::[A-Za-z_][\w:]*)", span):
                names.append((n, m[1].rstrip(":")))
    return names


def stale_guide_names(known):
    out = []
    for guide in GUIDES:
        if not guide.exists():
            continue
        for n, name in guide_names(guide.read_text()):
            if name not in known and not any(k.startswith(name + "::") for k in known):
                out.append(f"{guide.relative_to(ROOT)}:{n}: {name}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the page is out of date")
    args = parser.parse_args()
    try:
        body, known = reference()
    except ParseError as e:
        sys.exit(f"cpp_api.py: {e}")
    stale = stale_guide_names(known)
    if stale:
        sys.exit("cpp_api.py: the guides name symbols the headers do not have:\n  " + "\n  ".join(stale))
    text = PAGE.read_text()
    start, end = text.index(BEGIN) + len(BEGIN), text.index(END)
    new = text[:start] + "\n\n" + body + "\n" + text[end:]
    if args.check:
        if new != text:
            sys.exit("docs/guide/cpp_api_reference.md is out of date: run python3 tools/docs/cpp_api.py")
        return
    PAGE.write_text(new)


if __name__ == "__main__":
    main()
