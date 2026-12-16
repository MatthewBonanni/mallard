"""TOML in and out for campaign files and the points' inputs, and setting a key by its path."""
import json
import math
import re

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib

_BARE = re.compile(r"^[A-Za-z0-9_-]+$")


def load(path):
    with open(path, "rb") as f:
        try:
            return tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            raise ValueError(f"{path}: {e}") from None


def _key(k):
    return k if _BARE.match(k) else json.dumps(k)


def _value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + "}"
    raise TypeError(f"no TOML value for {v!r}")


def _is_table_array(v):
    return isinstance(v, list) and v and all(isinstance(x, dict) for x in v)


def dumps(data):
    """TOML text of a dict as `tomllib` reads it: `loads(dumps(d)) == d`."""
    lines = []

    def table(d, path):
        simple = [(k, v) for k, v in d.items() if not isinstance(v, dict) and not _is_table_array(v)]
        for k, v in simple:
            lines.append(f"{_key(k)} = {_value(v)}")
        for k, v in d.items():
            sub = path + [_key(k)]
            if isinstance(v, dict):
                if lines:
                    lines.append("")
                lines.append("[" + ".".join(sub) + "]")
                table(v, sub)
            elif _is_table_array(v):
                for x in v:
                    if lines:
                        lines.append("")
                    lines.append("[[" + ".".join(sub) + "]]")
                    table(x, sub)

    table(data, [])
    return "\n".join(lines) + "\n"


_SEGMENT = re.compile(r"^([^.\[\]]+)(?:\[([^\]]+)\])?$")


def _segments(path):
    out = []
    for part in path.split("."):
        m = _SEGMENT.match(part)
        if not m:
            raise ValueError(f"key {path!r}: {part!r} is not a key or key[selector]")
        out.append((m.group(1), m.group(2)))
    return out


def _select(entries, selector, path):
    if selector.lstrip("-").isdigit():
        i = int(selector)
        if not -len(entries) <= i < len(entries):
            raise ValueError(f"key {path!r}: there are {len(entries)} entries")
        return entries[i]
    found = [e for e in entries if isinstance(e, dict) and selector in (e.get("name"), e.get("zone"), e.get("prefix"))]
    if len(found) != 1:
        raise ValueError(f"key {path!r}: {len(found)} entries have the name, zone or prefix {selector!r}")
    return found[0]


def set_path(data, path, value):
    """Sets `path` (`physics.mu`, `boundaries[farfield].u`, `write_data[0].interval`) in `data`, making the
    tables on the way; an entry of an array of tables is chosen by its index or by its name, zone or prefix."""
    segs = _segments(path)
    d = data
    for i, (name, selector) in enumerate(segs):
        last = i == len(segs) - 1
        if selector is not None:
            entries = d.get(name)
            if not _is_table_array(entries):
                raise ValueError(f"key {path!r}: {name!r} is not an array of tables in the base input")
            target = _select(entries, selector, path)
            if last:
                raise ValueError(f"key {path!r} names a whole table; name a key of it")
            d = target
            continue
        if last:
            d[name] = value
            return
        nxt = d.setdefault(name, {})
        if not isinstance(nxt, dict):
            raise ValueError(f"key {path!r}: {name!r} is a value, not a table")
        d = nxt


def get_path(data, path):
    """The value at `path`, or None."""
    d = data
    try:
        for name, selector in _segments(path):
            d = d[name]
            if selector is not None:
                d = _select(d, selector, path)
    except (KeyError, TypeError, ValueError):
        return None
    return d


_HEADER = re.compile(r"^\s*(\[\[?)\s*([^\]]+?)\s*\]\]?\s*(#.*)?$")
_KEY = re.compile(r'^\s*("(?:[^"\\]|\\.)*"|\'[^\']*\'|[A-Za-z0-9_-]+)\s*[.=]')


def _parts(dotted):
    """`axis.set`, `"a.b"`: the parts of a TOML dotted key."""
    return [p.strip().strip('"\'') for p in re.findall(r'"[^"]*"|\'[^\']*\'|[^.]+', dotted)]


def locate(text, section, key=None):
    """The line (from 1) of `key` of the table `section` (`""`, `run`, `axis[1]`, `axis[0].set`) in TOML text: the
    line that sets it, else the line that sets the table it is in (an inline `set = {...}`), else the table's
    header; None if the text has none of them."""
    path = []
    for part in [p for p in section.split(".") if p] if section else []:
        m = re.fullmatch(r"(.+?)\[(\d+)\]", part)
        path += [m.group(1), int(m.group(2))] if m else [part]
    current, counts, keys, headers = [], {}, {}, {}
    for n, line in enumerate(text.splitlines(), 1):
        h = _HEADER.match(line)
        if h:
            current = _parts(h.group(2))
            if h.group(1) == "[[":
                name = tuple(current)
                counts[name] = counts.get(name, -1) + 1
                current = current + [counts[name]]
            else:
                for i in range(1, len(current)):  # [axis.set] inside the newest [[axis]]
                    prefix = tuple(current[:i])
                    if prefix in counts:
                        current = current[:i] + [counts[prefix]] + current[i:]
                        break
            headers.setdefault(tuple(current), n)
            continue
        k = _KEY.match(line)
        if k:
            dotted = line.split("=", 1)[0]
            keys.setdefault(tuple(current + _parts(dotted)), n)
    full = tuple(path + ([key] if key else []))
    for i in range(len(full), 0, -1):
        if full[:i] in keys:
            return keys[full[:i]]
        if full[:i] in headers:
            return headers[full[:i]]
    return None
