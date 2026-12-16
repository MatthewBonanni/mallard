"""python -m mallard.campaign COMMAND campaign.toml: plan, run and analyze a campaign."""
import argparse
import json
import math
import sys

from . import cli


def _clean(v):
    """JSON has no NaN: a quantity that could not be computed is null."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def parsers():
    """The driver's parser and each command's; mallard campaign's rows in src/commands.cpp take the same options."""
    parser = argparse.ArgumentParser(prog="python -m mallard.campaign",
                                     description="Plan, run and analyze a simulation campaign "
                                                 "(docs/guide/campaigns.md).")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    commands = {}
    for name, (summary, add, _) in cli.COMMANDS.items():
        p = commands[name] = sub.add_parser(name, help=summary, description=summary)
        if name not in cli.NO_FILE:
            p.add_argument("campaign", metavar="campaign.toml", help="the campaign file")
        formats = cli.FORMATS.get(name, ("text", "json"))
        p.add_argument("--format", choices=formats, default="text",
                       help=", ".join(formats[:-1]) + " or " + formats[-1] + " (default: text)")
        add(p)
    return parser, commands


def _emit(record):
    """One line of JSON on stdout, at once (run --format jsonl)."""
    sys.stdout.write(json.dumps(_clean(record), allow_nan=False) + "\n")
    sys.stdout.flush()


def main(argv=None):
    args = parsers()[0].parse_args(argv)
    from .spec import CampaignError
    if args.format == "jsonl":
        args.report = _emit
    try:
        result = cli.COMMANDS[args.command][2](args)
    except CampaignError as e:
        if args.format == "text":
            print(f"mallard campaign {args.command}: {e}", file=sys.stderr)
            return 1
        error = {"schema": "mallard-campaign-error", "version": 1, "command": args.command, "errors": e.json()}
        if args.format == "jsonl":
            _emit({"type": "error", **error})
        else:
            json.dump(_clean(error), sys.stdout, indent=1, allow_nan=False)
            sys.stdout.write("\n")
        return 1
    status, text, data = result
    if args.format == "json":
        json.dump(_clean(data), sys.stdout, indent=1, allow_nan=False)
        sys.stdout.write("\n")
    elif args.format == "jsonl":
        _emit({"type": "done", "exit_status": status, **data})
    elif text:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
