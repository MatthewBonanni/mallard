"""The reference of the Python package (docs/guide/python_api.md), from its docstrings and bindings.

    python tools/docs/python_api.py           rewrite it
    python tools/docs/python_api.py --check   exit 1 if out of date, or if a public name is not documented

Reads tools/mallard/*.py with ast (no import, so no numpy or library is needed) and writes each public
function and class, with its signature and docstring, between the GENERATED markers of the page; then the
classes the solver bindings return (src/api/python_module.cpp), each attribute with the comment of the C++
member it binds (include/mallard/mallard.h), and the typed configs of mallard.config with their keywords.
Every name of the package's __all__ must be in SECTIONS, and every name of SECTIONS in __all__, so a public
name cannot be added undocumented and a documented one cannot disappear; `mallard.X` names in backticks in
the Python guides must name something the package has.
"""
import argparse
import ast
import inspect
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cpp_api  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "tools" / "mallard"
PAGE = ROOT / "docs" / "guide" / "python_api.md"
BINDINGS = ROOT / "src" / "api" / "python_module.cpp"
GUIDES = [ROOT / "docs" / "guide" / "python.md", ROOT / "docs" / "guide" / "api_cookbook.md"]
# Classes programs construct (the others come from functions): their headings show the constructor
CONSTRUCTED = {"Session"}
# Names of __all__ that are not in SECTIONS: modules, which have sections of their own
MODULES = {"post": "`mallard.post`", "__version__": None}
# Modules outside this reference: the scripts' readers in tools/, and campaign (docs/guide/campaigns.md)
OTHER_MODULES = {"vtu", "vtkhdf", "h5", "tables", "stencils", "restart", "campaign"}
BEGIN, END = "<!-- BEGIN GENERATED reference -->", "<!-- END GENERATED reference -->"

# (section, module, prefix, names), in the order of the page
SECTIONS = [
    ("Reading files", "reader", "mallard.", ["open", "File", "Field", "Snapshot", "Geometry", "series",
                                              "run_files", "run_record"]),
    ("Commands", "commands", "mallard.", ["info", "diff", "report", "pack", "command", "CommandError", "share"]),
    ("`mallard.post`", "post", "mallard.post.", ["extract", "derive", "average", "convergence", "signal"]),
    ("`mallard.validate`", "validate", "mallard.validate.", ["verdict", "run", "figures", "cases", "load", "compare", "CaseError"]),
    ("Running cases", "_solver", "mallard.", ["Case", "Session", "Solver", "DeviceArray", "Error"]),
]


def signature(node, skip_self=False):
    args = node.args
    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    parts = [a.arg + ("" if d is None else "=" + ast.unparse(d)) for a, d in zip(positional, defaults)]
    if skip_self:
        parts = parts[1:]
    if args.vararg:
        parts.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        parts.append("*")
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        parts.append(a.arg + ("" if d is None else "=" + ast.unparse(d)))
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)
    return "(" + ", ".join(parts) + ")"


def doc(node):
    text = ast.get_docstring(node)
    if not text:
        sys.exit(f"python_api.py: {node.name} has no docstring")
    return inspect.cleandoc(text)


def is_classmethod(node):
    return any(isinstance(d, ast.Name) and d.id in ("classmethod", "staticmethod") for d in node.decorator_list)


def member(node, owner):
    """A method's or property's entry; None for private members."""
    if node.name == "__getitem__":
        return f"#### `{owner.lower()}[field]`\n\n{doc(node)}\n"
    if node.name.startswith("_"):
        return None
    is_property = any(isinstance(d, ast.Name) and d.id == "property" for d in node.decorator_list)
    head = node.name if is_property else node.name + signature(node, skip_self=not is_static(node))
    prefix = f"mallard.{owner}" if is_classmethod(node) else owner.lower()
    return f"#### `{prefix}.{head}`\n\n{doc(node)}\n"


def is_static(node):
    return any(isinstance(d, ast.Name) and d.id == "staticmethod" for d in node.decorator_list)


def reference():
    out = []
    for section, module, prefix, names in SECTIONS:
        tree = ast.parse((PACKAGE / f"{module}.py").read_text())
        defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        out.append(f"## {section}\n")
        for name in names:
            node = defs[name]
            if isinstance(node, ast.FunctionDef):
                out.append(f"### `{prefix}{name}{signature(node)}`\n\n{doc(node)}\n")
                continue
            init = next((c for c in node.body if isinstance(c, ast.FunctionDef) and c.name == "__init__"), None)
            head = name + signature(init, skip_self=True) if init and name in CONSTRUCTED else name
            out.append(f"### `{prefix}{head}`\n\n{doc(node)}\n")
            for child in node.body:
                if isinstance(child, ast.FunctionDef):
                    entry = member(child, name)
                    if entry:
                        out.append(entry)
    return "\n".join(out)


def python_type(decl):
    """The Python type of a bound C++ member, from its declaration."""
    t = re.sub(r"\s*\w+\s*(=.*)?;$", "", decl).strip()

    def convert(t):
        t = t.strip()
        m = re.fullmatch(r"std::optional<(.+)>", t)
        if m:
            return convert(m[1]) + " or None"
        m = re.fullmatch(r"std::vector<std::pair<(.+), (.+)>>", t)
        if m:
            return f"list of ({convert(m[1])}, {convert(m[2])})"
        m = re.fullmatch(r"std::vector<(.+)>", t)
        if m:
            return f"list of {convert(m[1])}"
        return {"std::string": "str", "double": "float", "bool": "bool", "int": "int", "uint64_t": "int",
                "LogLevel": "str"}.get(t, t)

    return convert(t)


def results():
    """The classes of the solver bindings: [(class, C++ struct, [(attribute, member)])], in their order."""
    text = BINDINGS.read_text()
    out = []
    for m in re.finditer(r'nb::class_<mallard::(\w+)>\(m, "(\w+)"\)(.*?)(?=nb::class_<|\Z)', text, re.S):
        attrs = []
        for a in re.finditer(r'\.def_(ro|prop_ro)\("(\w+)",\s*(?:&mallard::\w+::(\w+))?', m[3]):
            attrs.append((a[2], a[3] or a[2]))
        out.append((m[2], m[1], attrs))
    return out


def results_reference():
    decls = cpp_api.parse(cpp_api.HEADERS / "mallard.h")
    structs = {}

    def collect(ds):
        for d in ds:
            if d.kind == "namespace":
                collect(d.members)
            elif d.kind in ("struct", "class"):
                structs[d.name] = d

    collect(decls)
    out = ["## Results\n",
           "The classes of the objects the solver returns (`Case.check`, `Solver.monitor`, the callbacks' arguments).",
           "They belong to the solver bindings: programs read their attributes and do not construct them or",
           "import them. Each is the C++ struct of the same name ([C++ API reference](cpp_api_reference.md)), and",
           "each attribute its member, with Python's types.\n"]
    for name, struct, attrs in results():
        if struct not in structs:
            sys.exit(f"python_api.py: {BINDINGS.name} binds mallard::{struct}, which mallard.h does not declare")
        d = structs[struct]
        members = {m.name: m for m in d.members if m.kind == "variable"}
        out.append(f"### `{name}`\n\n{d.doc}\n")
        out += ["| Attribute | Type | Description |", "|---|---|---|"]
        for attr, member in attrs:
            if member not in members:
                sys.exit(f"python_api.py: {name}.{attr} binds mallard::{struct}::{member}, which mallard.h does not "
                         "declare")
            m = members[member]
            if not m.doc:
                sys.exit(f"python_api.py: mallard::{struct}::{member} ({name}.{attr}) has no comment in mallard.h")
            out.append(f"| `{attr}` | {python_type(m.text)} | {m.doc.replace('|', chr(92) + '|')} |")
        out.append("")
    return out


def config_reference():
    tree = ast.parse((PACKAGE / "config.py").read_text())
    names = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and
                 any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets))
    out = ["## `mallard.config`\n",
           "Typed configs: a class per table of the input, generated from the key catalog by",
           "`tools/dev/input_config.py`, with a keyword per key, documented in its docstring as",
           "[the input reference](../input.md) documents the key. `mallard.Case.set(table)` writes its keys;",
           "`mallard.config.Inline(dict)` passes a table as one inline value, and `mallard.config.Expression(text)`",
           "an expression to a key that takes one.\n",
           "| Class | Table | Keywords |", "|---|---|---|"]
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    for name in names:
        if name in ("Expression", "Inline", "Table"):
            continue
        node = classes.get(name)
        if node is None:
            sys.exit(f"python_api.py: mallard.config.__all__ names {name}, which config.py does not define")
        init = next((c for c in node.body if isinstance(c, ast.FunctionDef) and c.name == "__init__"), None)
        lead = [a.arg for a in (init.args.args[1:] if init else [])]
        keywords = [a.arg for a in init.args.kwonlyargs] if init else []
        table = doc(node).split(":", 1)[0]
        cls = f"`config.{name}({', '.join(lead)})`"
        out.append(f"| {cls} | `{table}` | {', '.join(f'`{k}`' for k in keywords) or 'those of `Region`'} |")
    return out + [""]


def all_names():
    tree = ast.parse((PACKAGE / "__init__.py").read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and
                any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets))


def coverage():
    """Names of __all__ the reference leaves out, and names it documents that __all__ does not have."""
    exported = set(all_names())
    documented = {n for _, _, prefix, names in SECTIONS if prefix == "mallard." for n in names}
    missing = sorted(exported - documented - set(MODULES))
    stale = sorted(documented - exported)
    post = ast.parse((PACKAGE / "post.py").read_text())
    post_public = {n.name for n in post.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
    post_documented = next(names for _, module, _, names in SECTIONS if module == "post")
    missing += sorted(f"post.{n}" for n in post_public - set(post_documented))
    stale += sorted(f"post.{n}" for n in set(post_documented) - post_public)
    return missing, stale


def known_names():
    """mallard.X and mallard.X.y names the package has."""
    known = {"mallard"} | {f"mallard.{n}" for n in all_names()} | {f"mallard.{m}" for m in OTHER_MODULES | {"config"}}
    for _, module, prefix, names in SECTIONS:
        tree = ast.parse((PACKAGE / f"{module}.py").read_text())
        defs = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        for name in names:
            known.add(prefix + name)
            if isinstance(defs[name], ast.ClassDef):
                for child in defs[name].body:
                    if isinstance(child, ast.FunctionDef) and not child.name.startswith("_"):
                        known.add(f"{prefix}{name}.{child.name}")
    config = ast.parse((PACKAGE / "config.py").read_text())
    known |= {f"mallard.config.{n.name}" for n in config.body if isinstance(n, ast.ClassDef)}
    return known


def stale_guide_names():
    known, out = known_names(), []
    for guide in GUIDES:
        if not guide.exists():
            continue
        fence = False
        for n, line in enumerate(guide.read_text().splitlines(), 1):
            if line.lstrip().startswith("```"):
                fence = not fence
                continue
            if fence:
                continue
            for span in re.findall(r"`([^`]+)`", line):
                for m in re.finditer(r"(?<![\w.])mallard\.[A-Za-z]\w*(?:\.[A-Za-z]\w*)*", span):
                    name = m[0]
                    if not any(name == k or k.startswith(name + ".") for k in known):
                        out.append(f"{guide.relative_to(ROOT)}:{n}: {name}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the page is out of date")
    args = parser.parse_args()
    missing, stale = coverage()
    if missing or stale:
        sys.exit("python_api.py: SECTIONS and mallard.__all__ differ:" +
                 "".join(f"\n  undocumented: mallard.{n}" for n in missing) +
                 "".join(f"\n  documented but not public: mallard.{n}" for n in stale))
    names = stale_guide_names()
    if names:
        sys.exit("python_api.py: the guides name what the package does not have:\n  " + "\n  ".join(names))
    text = PAGE.read_text()
    start, end = text.index(BEGIN) + len(BEGIN), text.index(END)
    body = reference() + "\n" + "\n".join(results_reference() + config_reference())
    new = text[:start] + "\n\n" + body + "\n" + text[end:]
    if args.check:
        if new != text:
            sys.exit("docs/guide/python_api.md is out of date: run python3 tools/docs/python_api.py")
        return
    PAGE.write_text(new)


if __name__ == "__main__":
    main()
