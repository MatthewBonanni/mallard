"""The key tables of docs/guide/campaigns.md, from the declaration the campaign driver reads its keys by.

    python tools/docs/campaign_keys.py           rewrite them
    python tools/docs/campaign_keys.py --check   exit 1 if out of date

Loads tools/mallard/campaign/keys.py by its path (standard library only: no numpy, no package import) and writes
each table's keys between its GENERATED markers of the page.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "guide" / "campaigns.md"
GROUPS = {("local",): "local", ("slurm", "pbs", "kubernetes"): "schedulers", ("kubernetes",): "kubernetes"}


def load_keys():
    spec = importlib.util.spec_from_file_location("campaign_keys", ROOT / "tools" / "mallard" / "campaign" / "keys.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses looks the module up by name
    spec.loader.exec_module(module)
    return module


def markers(section):
    name = section or "top level"
    return f"<!-- BEGIN GENERATED campaign keys: {name} -->", f"<!-- END GENERATED campaign keys: {name} -->"


def default(keys, k):
    if k.required:
        return "required"
    if k.one_of is not None:
        others = [o.rpartition(".")[2] for o in k.one_of if o != k.path]
        return f"required (or {' or '.join(f'`{o}`' for o in others)})" if k.one_of[0] == k.path else ""
    if k.default is not None:
        return f"`{keys.toml(k.default)}`"
    if k.default_by is not None:
        by = {}
        for value, d in k.default_by[1].items():
            by.setdefault(keys.toml(d), []).append(value)
        return ", ".join(f"`{d}` ({GROUPS.get(tuple(v), ', '.join(v))})" for d, v in by.items())
    return k.unset or ""


def meaning(k):
    text = k.description.replace("](docs/guide/campaigns.md#", "](#").replace("](docs/guide/", "](")
    launchers = (k.applies or {}).get("run.launcher")
    return f"({GROUPS[tuple(launchers)]}) {text}" if launchers else text


def table(keys, section):
    rows = ["| Key | Default | Meaning |", "|---|---|---|"]
    rows += [" ".join(["|", f"`{k.name}`", "|", default(keys, k), "|", meaning(k), "|"]).replace("|  |", "| |")
             for k in keys.KEYS if k.section == section]
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if the page is out of date")
    args = parser.parse_args()
    keys = load_keys()
    text = old = PAGE.read_text()
    for section in keys.SECTIONS:
        begin, end = markers(section)
        if begin not in text or end not in text:
            sys.exit(f"campaign_keys.py: {PAGE.relative_to(ROOT)} has no {begin}")
        start, stop = text.index(begin) + len(begin), text.index(end)
        text = text[:start] + "\n" + table(keys, section) + "\n" + text[stop:]
    if args.check:
        if text != old:
            sys.exit("docs/guide/campaigns.md is out of date: run python3 tools/docs/campaign_keys.py")
        return
    PAGE.write_text(text)


if __name__ == "__main__":
    main()
