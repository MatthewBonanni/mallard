#!/usr/bin/env python3
"""The key catalog of Mallard's input (docs/input-keys/), made by the setup itself.

    python tools/dev/input_catalog.py build --mallard-2d build/src/mallard --mallard-3d build-3d/src/mallard [--check]
    python tools/dev/input_catalog.py docs [--catalog docs/input-keys]

build: runs `mallard check INPUT --catalog KEYS.json` on every input of examples/,
tutorials/ and tools/dev/catalog_inputs/ (2d/, 3d/: inputs of the keys no example or
tutorial sets up), in its directory on a temporary copy whose generated mesh is cut to
a few cells per direction (each check takes seconds; inputs whose mesh file is not
in the repository are skipped) and
merges what setup recorded into docs/input-keys/, one file per key path: its type,
physical dimension (and the unit of a plain number, when not SI), default (as TOML
text) or, for a default that depends on another key, the default for each of its
values ("default_by": les.C's by les.model), that it is required, or what leaving
it out means ("unset": a key with no default, whose absence turns its feature off
or lets the run choose), the accepted values (with what each does and costs, where
setup describes them), a table's form (table, array of tables, or named: a table
any input shows reading a key it lacks is a table), the variables of the
expressions it takes (without those of one case's species or data; per build in expression_by_dim when the builds differ), the builds (2D, 3D) whose setup
read it, the inputs that set it, and what setup records besides (path, references,
for_types, required_for, alternatives, models: docs/guide/input_files.md#the-key-catalog;
for_types and required_for only if every input read the key under a type). A key's file is its path, percent-encoded
outside [a-z0-9_.-] (file systems that ignore case keep sigma_t and sigma_T apart),
plus .json. With --check it compares with the committed files instead of writing
them, and exits 1 if they differ. After a build, python tools/dev/input_config.py
regenerates the typed configs (include/mallard/config.h, tools/mallard/config.py)
from the catalog.

docs: checks docs/input.md against the catalog and exits 1 on any difference:
every key of its key tables (those headed "| Key |") must be in the catalog, and
the defaults it states must be the catalog's, and a key with no default ("unset")
must state none. A table with a Default column states a key's default there: a
literal, "none", "required" (or "required ...", "required with `x`"), which a key
is marked with exactly when setup requires it, or prose, which is not compared;
older tables state it in the row ("default X", "Default: X", "X (default)"). Key
tables are read under every heading: where the heading names no table, each row
names its key's (`[reactor] type`), and the rows under a `mallard <command>`
heading, the input of another command, are read but not compared. A key-table row
whose keys cannot be read, or that names no table, is an error. A string
key whose row names a choice ("`x` (default)", "Default `x`") must have the accepted
values (setup records them with record_options or find_option), x among them. CI runs
build --check in the tutorials job, which has both builds, and docs in
tools/dev/precheck.sh.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import tomllib
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "docs" / "input-keys"
PLAIN = frozenset("abcdefghijklmnopqrstuvwxyz0123456789_.-")
SIZE_KEYS = ("Nx", "Ny", "Nz")
FORMS = ("array", "table", "named")  # a table one input reads by fixed keys is not named
TUTORIAL_DIMS = {"wedge": 2, "cylinder": 2, "measuring": 2, "cone": 3, "channel_les": 3, "cluster": 2, "post_processing": 2}


def inputs():
    """(path, dimension) of every input of examples/, tutorials/ and tools/dev/catalog_inputs/."""
    out = []
    for f in sorted((ROOT / "examples").rglob("*.toml")):
        if f.name == "card.toml" or "reference" in f.parts:
            continue
        case = f.relative_to(ROOT / "examples").parts[0]
        card = ROOT / "examples" / case / "card.toml"
        build = tomllib.loads(card.read_text()).get("build", "2d") if card.exists() else "2d"
        out.append((f, 3 if build == "3d" else 2))
    for name, dim in TUTORIAL_DIMS.items():
        f = ROOT / "tutorials" / name / "input.toml"
        if f.exists():
            out.append((f, dim))
    for dim in (2, 3):
        out += [(f, dim) for f in sorted((ROOT / "tools" / "dev" / "catalog_inputs" / f"{dim}d").glob("*.toml"))]
    return out


def shrink(text):
    """The input with the cell counts of a generated mesh cut to at most 8."""
    return re.sub(rf"^(\s*(?:{'|'.join(SIZE_KEYS)})\s*=\s*)(\d+)", lambda m: m.group(1) + str(min(int(m.group(2)), 8)),
                  text, flags=re.M)


def check(mallard, path, work):
    """The catalog of one input, from a check run in the input's own directory (so its
    relative paths hold) on a copy with a small mesh; None if its mesh file is missing."""
    inp = tomllib.loads(path.read_text())
    mesh = inp.get("mesh", {})
    if mesh.get("type", "file") == "file" and not (path.parent / mesh.get("filename", "")).is_file():
        return None
    copy = path.parent / f".catalog_{path.name}"
    keys = work / (path.relative_to(ROOT).as_posix().replace("/", "_") + ".json")
    try:
        copy.write_text(shrink(path.read_text()))
        subprocess.run([str(mallard), "check", copy.name, "--catalog", str(keys), "--kokkos-num-threads=1"],
                       cwd=path.parent, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    finally:
        copy.unlink(missing_ok=True)
    return json.loads(keys.read_text()) if keys.exists() else None


def merge(merged, keys, dim, source, untyped):
    """Merges one input's catalog (keys, of the build of dimension dim) into merged. untyped
    collects the keys some input read in a table without a type (their for_types and
    required_for are dropped at the end: they apply whatever the type) or read required
    without a type (required_for alone)."""
    for key, entry in keys.items():
        m = merged.setdefault(key, {"dims": [], "set_in": []})
        if dim not in m["dims"]:
            m["dims"].append(dim)
        if entry.get("set") and source not in m["set_in"]:
            m["set_in"].append(source)
        if "type" in entry:
            types = set(filter(None, m.get("type", "").split("|"))) | set(entry["type"].split("|"))
            m["type"] = "|".join(sorted(types))
        if ("type" in entry or entry.get("set")) and "for_types" not in entry:
            untyped.add((key, "for_types"))
        if entry.get("required") and "required_for" not in entry:
            untyped.add((key, "required_for"))
        if entry.get("required"):
            m["required"] = True
        if "default" in entry:
            if m.get("default") in (None, entry["default"]):
                m["default"] = entry["default"]
            else:
                m.setdefault("defaults_by_dim", {})[str(dim)] = entry["default"]
        for field in ("dimension", "unit", "unset", "references", "path", "when"):
            if field in entry:
                m[field] = entry[field]
        if "models" in entry:
            m["models"] = {**m.get("models", {}), **entry["models"]}
        if "default_by" in entry:
            by = m.setdefault("default_by", {"key": entry["default_by"]["key"], "defaults": {}})
            by["defaults"].update(entry["default_by"]["defaults"])
        for field in ("values", "for_types", "required_for"):
            if field in entry:
                m[field] = sorted(set(m.get(field, [])) | set(entry[field]))
        if "value_notes" in entry:
            m["value_notes"] = {**m.get("value_notes", {}), **entry["value_notes"]}
        if "form" in entry:
            m["form"] = min(m.get("form", entry["form"]), entry["form"], key=FORMS.index)
        if "alternatives" in entry:
            required = {}
            for a in m.get("alternatives", []) + entry["alternatives"]:
                groups = json.dumps(a["keys"])
                required[groups] = required.get(groups, True) and a["required"]
            m["alternatives"] = [{"keys": json.loads(g), "required": r} for g, r in sorted(required.items())]
        if "expression" in entry:
            # Within a build, the variables every case gives the key; case_variables (species, data) are left out
            names = entry["expression"]["variables"]
            by_dim = m.setdefault("expression_by_dim", {})
            have = by_dim.get(str(dim))
            by_dim[str(dim)] = names if have is None else [v for v in have if v in names]


def finish(merged, untyped):
    for key, field in untyped:
        merged[key].pop(field, None)
        if field == "for_types":
            merged[key].pop("required_for", None)
    for m in merged.values():
        if "default_by" in m:  # each case's default is its own value of the other key's
            m.pop("default", None)
            m.pop("defaults_by_dim", None)
        m["dims"].sort()
        m["set_in"].sort()
        by_dim = m.pop("expression_by_dim", None)
        if by_dim:
            union = []
            for names in sorted(by_dim.values(), key=len, reverse=True):
                union += [v for v in names if v not in union]
            m["expression"] = {"variables": union}
            if len({tuple(v) for v in by_dim.values()}) > 1:
                m["expression_by_dim"] = by_dim


def require_build(mallard):
    """The HDF5 builds' defaults (write_data's format differs without), and CoolProp, without which the
    inputs of named liquids stop at setup and their remaining keys go unrecorded."""
    out = subprocess.run([str(Path(mallard).resolve()), "version", "--format", "json"],
                         capture_output=True, text=True, check=True).stdout
    build = json.loads(out)["build"]
    if not build["hdf5"]:
        sys.exit(f"{mallard} is built without HDF5, whose defaults differ: build with -DMallard_ENABLE_HDF5=ON")
    if not build.get("coolprop"):
        sys.exit(f"{mallard} is built without CoolProp, without which the inputs of named liquids "
                 "(particles.liquid.fluid) lose their keys: build with -DMallard_ENABLE_COOLPROP=ON")


def build(args):
    require_build(args.mallard_2d)
    require_build(args.mallard_3d)
    merged, untyped = {}, set()
    with tempfile.TemporaryDirectory() as tmp:
        for path, dim in inputs():
            mallard = Path(args.mallard_2d if dim == 2 else args.mallard_3d).resolve()
            keys = check(mallard, path, Path(tmp))
            if keys is not None:
                merge(merged, keys, dim, path.relative_to(ROOT).as_posix(), untyped)
    finish(merged, untyped)
    for key, text in descriptions(merged).items():
        merged[key].update(text)
    files = {file_name(key): json.dumps(entry, indent=1, sort_keys=True) + "\n" for key, entry in merged.items()}
    present = {f.name: f.read_text() for f in CATALOG.glob("*.json")}
    where = CATALOG.relative_to(ROOT)
    if args.check:
        if present != files:
            stale = sorted(set(present) ^ set(files) | {n for n in files if present.get(n, files[n]) != files[n]})
            sys.exit(f"{where}/ is out of date ({', '.join(stale[:5])}{', ...' if len(stale) > 5 else ''}): "
                     "run python tools/dev/input_catalog.py build ...")
        print(f"{where}/: up to date ({len(files)} keys)")
    else:
        CATALOG.mkdir(exist_ok=True)
        for name in set(present) - set(files):
            (CATALOG / name).unlink()
        for name, text in files.items():
            if present.get(name) != text:
                (CATALOG / name).write_text(text)
        print(f"wrote {where}/: {len(files)} keys")


def file_name(key):
    return "".join(c if c in PLAIN else "".join(f"%{b:02X}" for b in c.encode()) for c in key) + ".json"


def key_of(name):
    return urllib.parse.unquote(name.removesuffix(".json"))


def load(directory):
    """{key path: entry} of a catalog directory."""
    return {key_of(f.name): json.loads(f.read_text()) for f in sorted(Path(directory).glob("*.json"))}


# A default stated as a literal: a number, true/false, or a quoted or backticked value
# without spaces or placeholders (prose like "default the first" is not compared)
LITERAL = r"(?>`[^`<\s]+`|-?\d[\d.]*(?:[eE][-+]?\d+)?|true|false)"
DEFAULT = re.compile(rf"[Dd]efault:?\s+({LITERAL})(?![\w<])(?!\s+in\s+[23]D)|({LITERAL})\s+\(default\)")


REGION = "<region>"  # the section of the keys of any region (## Regions)


def slug(heading):
    """The anchor MkDocs gives a heading (as ErrorMessages.EveryDocsLinkTheCodeWritesExists checks them)."""
    return "".join(c.lower() if c.isalnum() or c in "_-" else "-" if c == " " else "" for c in heading)


def repo_links(text):
    """Markdown links of docs/input.md made paths of the repository: (#mesh) is (docs/input.md#mesh),
    (guide/meshes.md#x) is (docs/guide/meshes.md#x)."""
    def path(m):
        target = m.group(2)
        if re.match(r"[a-z]+://", target):
            return m.group(0)
        target = "docs/input.md" + target if target.startswith("#") else "docs/" + target
        return f"{m.group(1)}({target})"
    return re.sub(r"(\[[^\]]*\])\(([^)\s]+)\)", path, text)


def documentation(text=None):
    """The key tables and section texts of docs/input.md (or of text): (rows, intros, unread). Each row is
    (paths, whether they are alternatives, row text, description, anchor, its Default cell or None); a row
    may name several keys (`Nx`, `Ny`),
    alternatives (`p` / `p0`, `X` or `Y`), a subkey (`repeat.count`) or a table by its path
    (`[initialize.mesh]`). intros: {table path: (its section's first paragraph, anchor)}.
    A heading names its table as `[table]`, a subtable of its section as (`name`), or a variant of
    its section as `type = "..."`; a heading of neither names its section's table, and ## Regions
    the keys of every region (REGION). Under a heading that names no table, a row names its key's
    (`[reactor] type`, `p`); under a `mallard <command>` heading, its paths start with <mallard command>.
    unread: the key cells of the key-table rows that name no key or no table."""
    rows, intros, unread, command = [], {}, [], ""
    top, section, anchor, key_table, previous, header, seen = "", "", "", False, "", [], {}
    paragraph, in_code = None, False
    for line in (text if text is not None else (ROOT / "docs" / "input.md").read_text()).splitlines():
        if line.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        h = re.match(r"^(#{2,4}) (.*)$", line)
        if h:
            title = h.group(2)
            base = slug(title)
            n = seen.get(base, 0)
            seen[base] = n + 1
            anchor = base if n == 0 else f"{base}-{n}"
            if len(h.group(1)) == 2:
                command = title.strip("`") if re.fullmatch(r"`mallard [\w-]+`", title) else ""
            table = re.search(r"`\[\[?([\w.]+)\]\]?`", title)
            subtable = re.search(r"\(`(\w+)`\)$", title)
            if table:
                section = table.group(1)
            elif subtable and top:
                section = f"{top}.{subtable.group(1)}"
            elif len(h.group(1)) == 2:
                section = REGION if title == "Regions" else ""
            else:
                section = top
            if len(h.group(1)) == 2:
                top = section
            paragraph = [] if section and section not in intros else None
            continue
        if paragraph is not None:
            if line.strip() and not line.startswith(("|", ">")):
                paragraph.append(line.strip())
            elif paragraph:
                intros[section] = (repo_links(" ".join(paragraph)), anchor)
                paragraph = None
        if line.startswith("|") and not previous.startswith("|"):
            key_table = line.startswith("| Key |")
            header = [c.strip() for c in line.strip("|").split("|")]
        previous = line
        name = r"`(?:\[\[?[\w.]+\]\]?|[\w.]+|<name>)`"
        row = re.match(rf"^\| ({name}(?:(?:, | / | or ){name})*) \| (.*)$", line)
        if row and section and key_table:
            paths = []
            for key in re.findall(r"`([^`]+)`", row.group(1)):
                table = re.fullmatch(r"\[\[?([\w.]+)\]\]?", key)
                paths.append(table.group(1) if table else f"{section}.{key}")
            cells = [c.strip() for c in row.group(2).rstrip().rstrip("|").split(" | ")]
            column = next((i - 1 for i, c in enumerate(header) if c in ("Description", "Meaning")), len(header) - 2)
            description = cells[column] if 0 <= column < len(cells) else cells[-1]
            rows.append((paths, ", " not in row.group(1), row.group(2), repo_links(description), anchor,
                         default_cell(header, cells)))
        elif key_table and re.match(r"\| [^-]", line) and not line.startswith("| Key |"):
            cell, _, rest = line[2:].partition(" | ")
            named = re.fullmatch(r"`\[([\w.]+)\](?: ([\w.]+))?`((?:(?:, | / | or )`[\w.]+`)*)", cell)
            if named:
                prefix = f"<{command}>." if command else ""
                keys = [k for k in [named.group(2)] + re.findall(r"`([\w.]+)`", named.group(3)) if k]
                paths = [f"{prefix}{named.group(1)}{'.' + k if k else ''}" for k in keys or [""]]
                cells = [c.strip() for c in rest.rstrip().rstrip("|").split(" | ")]
                rows.append((paths, ", " not in cell, rest,
                             repo_links(cells[-1]), anchor, default_cell(header, cells)))
            elif not cell.endswith(", ..."):  # `center`, `radius`, ...: an open list, not keys
                unread.append(f"{anchor}: {cell}")
    return rows, intros, unread


def default_cell(header, cells):
    """A row's Default cell, or None in a table without that column."""
    i = header.index("Default") - 1 if "Default" in header else -1
    return cells[i] if 0 <= i < len(cells) else None


def documented_rows():
    """(paths, whether they are alternatives, row text) of every row of the key tables of docs/input.md."""
    return [(paths, alternatives, text) for paths, alternatives, text, *_ in documentation()[0]
            if not any(p.startswith("<") for p in paths)]


# Tables documented as another one ("as [initialize.turbulence]"): their keys take its rows
SAME_AS = {
    "initialize.mesh": "mesh",
    "initialize.periodic": "periodic",
    "initialize.regions.turbulence": "initialize.turbulence",
    "boundaries.data": "initialize.data",
}
# Keys whose row documents the keys of their table too: those the case names (species, columns) and
# the few fixed ones the row lists ({length = ..., velocity = ...})
TABLE_ROWS = ("X", "Y", "units", "rhoY", "scale", "reference", "fuel", "oxidizer", "winding")
# Keys setup looks up where the input may not set them, which therefore have no description:
# the probe keys looked up on [[write_data]] entries (#1487 stops these lookups)
UNDESCRIBED = {f"write_data.{k}" for k in ("boundary", "boundary_type", "end", "point", "reference", "start", "type")}
# Keys whose value is a region, and those of a region whose values are regions too
REGION_KEYS = ("region", "curved")
REGION_PARTS = ("regions", "a", "b", "of")


def region_key(path):
    """The key of a region a path names (`center` for probes.region.regions.center), or None."""
    parts = path.split(".")
    if parts[0] == "regions" and len(parts) > 2:
        rest = parts[2:]
    else:
        i = max((i for i, p in enumerate(parts) if p in REGION_KEYS), default=None)
        if i is None or i == len(parts) - 1:
            return None
        rest = parts[i + 1:]
    while len(rest) > 1 and rest[0] in REGION_PARTS:
        rest = rest[1:]
    return ".".join(rest)


def descriptions(keys):
    """{path: {"description": ..., "docs": "docs/input.md#anchor"}} of the given key paths, from
    docs/input.md: a key's own row, else (in this order) the row of the table it is documented as
    (SAME_AS), of the key whose named entries it is (X.<species>), of the region key it is, or for a
    table the first paragraph of its section. Keys none of them documents are left out."""
    rows, intros, _ = documentation()
    by_path = {}
    for paths, _, _, description, anchor, _ in rows:
        for p in paths:
            by_path.setdefault(p, {"description": description, "docs": f"docs/input.md#{anchor}"})
    for table, (text, anchor) in intros.items():
        by_path.setdefault(table, {"description": text, "docs": f"docs/input.md#{anchor}"})

    def find(path):
        if path in by_path:
            return by_path[path]
        for table, documented in SAME_AS.items():
            if path.startswith(table + "."):
                found = find(documented + path[len(table):])
                if found:
                    return found
        parent = path.rpartition(".")[0]
        while parent:
            if parent.rpartition(".")[2] in TABLE_ROWS and parent in by_path:
                return by_path[parent]
            parent = parent.rpartition(".")[0]
        key = region_key(path)
        if key:
            return by_path.get(f"{REGION}.{key}")
        return None

    out = {}
    for path in keys:
        found = find(path)
        if found:
            out[path] = found
    return out


def documented_defaults(rows):
    """{path: default text} of the keys whose row of documentation() states one: in a Default
    column a literal, or None for "none", for each key of the row; in older tables the first key of a row
    of alternatives, `p` / `p0` (rows of several keys, `Nx`, `Ny`, are not compared)."""
    out = {}
    for paths, alternatives, text, _, _, default in rows:
        if any(p.startswith("<") for p in paths):
            continue
        if default is not None:
            if default == "none":
                out.update(dict.fromkeys(paths))
            elif re.fullmatch(LITERAL, default):
                out.update(dict.fromkeys(paths, default.strip("`\"'")))
            continue
        m = DEFAULT.search(text)
        if m and alternatives:
            out[paths[0]] = (m.group(1) or m.group(2)).strip("`\"'")
    return out


# A choice of a string key named in its row: "`keep` (default)", "`x` (the default ...)", "Default `riemann`"
CHOICE = re.compile(r"`([a-z][a-z0-9_-]*)` \((?:the )?default|[Dd]efault:? `([a-z][a-z0-9_-]*)`")


def unlisted_choices(catalog, rows):
    """Errors of the string keys whose row of docs/input.md names a choice that the catalog's values do not have."""
    errors = []
    for paths, _, text in rows:
        for m in CHOICE.finditer(text):
            choice = m.group(1) or m.group(2)
            for path in paths:
                entry = catalog.get(path)
                if not entry or "string" not in entry.get("type", "").split("|"):
                    continue
                if "values" not in entry:
                    errors.append(f"{path}: docs/input.md names the choice {choice}, the catalog has no values")
                elif choice not in entry["values"]:
                    errors.append(f"{path}: docs/input.md names the choice {choice}, not one of "
                                  + ", ".join(entry["values"]))
    return errors


def same(catalog_text, doc_text):
    a, b = catalog_text.strip('"'), doc_text
    try:
        return float(a) == float(b)
    except ValueError:
        return a.lower() == b.lower()


def described(catalog, directory, write):
    """Errors of the catalog's descriptions: keys docs/input.md does not describe, and descriptions that are
    not docs/input.md's (with write, rewritten instead)."""
    text = descriptions(catalog)
    errors = []
    undescribed = sorted(set(catalog) - set(text) - UNDESCRIBED)
    if undescribed:
        errors.append("keys of the catalog that docs/input.md does not describe (give each a row in a key table):\n  "
                      + "\n  ".join(undescribed))
    stale = sorted(k for k in catalog if {f: catalog[k].get(f) for f in ("description", "docs")}
                   != {f: text.get(k, {}).get(f) for f in ("description", "docs")})
    if stale and write:
        for key in stale:
            entry = {k: v for k, v in catalog[key].items() if k not in ("description", "docs")} | text.get(key, {})
            (Path(directory) / file_name(key)).write_text(json.dumps(entry, indent=1, sort_keys=True) + "\n")
        print(f"rewrote the descriptions of {len(stale)} keys")
    elif stale:
        errors.append("descriptions in the catalog that are not docs/input.md's (python tools/dev/input_catalog.py "
                      "docs --write):\n  " + "\n  ".join(stale[:10]) + ("\n  ..." if len(stale) > 10 else ""))
    return errors


SCALARS = ("bool", "integer", "number", "string")


def default_errors(catalog, rows):
    """Errors of the defaults and required marks the rows of documentation() state that are not the catalog's."""
    wrong = []
    for path, text in documented_defaults(rows).items():
        entry = catalog.get(path)
        if not entry:
            continue
        if text is None:
            if "default" in entry and entry.get("type") in SCALARS:
                wrong.append(f"{path}: setup uses {entry['default']}, docs/input.md says none")
            continue
        if "unset" in entry and "default" not in entry:
            wrong.append(f"{path}: setup has no default (unset: {entry['unset']}), docs/input.md says {text}")
            continue
        if "default" not in entry or entry.get("type") not in SCALARS:
            continue
        if not same(entry["default"], text) and not any(same(d, text) for d in entry.get("defaults_by_dim", {}).values()):
            wrong.append(f"{path}: setup uses {entry['default']}, docs/input.md says {text}")
    for paths, _, _, _, _, default in rows:
        if default is None or any(p.startswith("<") for p in paths):
            continue
        for path in paths:
            required = catalog.get(path, {}).get("required", False)
            if path in catalog and required != default.startswith("required"):
                wrong.append(f"{path}: setup {'requires' if required else 'does not require'} it, "
                             f"docs/input.md's Default column says {default}")
    return wrong


def docs(args):
    catalog = load(args.catalog)
    table_rows, _, unread_cells = documentation()
    documented = documented_defaults(table_rows)
    wrong = default_errors(catalog, table_rows)
    rows = documented_rows()
    keys = {path for paths, _, _ in rows for path in paths}
    unread = sorted(keys - catalog.keys())
    checked = sum(1 for p in documented if p in catalog and "default" in catalog[p])
    errors = described(catalog, args.catalog, args.write)
    if unread_cells:
        errors.append("rows of key tables in docs/input.md whose keys cannot be read (`key`, `a` / `b`, or under a "
                      "heading that names no table `[table] key`):\n  " + "\n  ".join(unread_cells))
    if unread:
        errors.append("keys in docs/input.md that setup never reads (or that no input of the catalog sets up):\n  "
                      + "\n  ".join(unread))
    if wrong:
        errors.append("defaults and required keys in docs/input.md that are not setup's:\n  " + "\n  ".join(wrong))
    unlisted = unlisted_choices(catalog, rows)
    if unlisted:
        errors.append("string keys whose choices setup does not record (record_options where it reads them, then "
                      "rebuild the catalog):\n  " + "\n  ".join(unlisted))
    if errors:
        sys.exit("\n".join(errors))
    print(f"{len(keys)} documented keys are in the catalog, {checked} documented defaults match it")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--mallard-2d", required=True)
    b.add_argument("--mallard-3d", required=True)
    b.add_argument("--check", action="store_true")
    d = sub.add_parser("docs")
    d.add_argument("--catalog", default=str(CATALOG))
    d.add_argument("--write", action="store_true", help="rewrite the catalog's descriptions from docs/input.md")
    args = ap.parse_args()
    {"build": build, "docs": docs}[args.cmd](args)


if __name__ == "__main__":
    main()
