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
        p.add_argument("campaign", metavar="campaign.toml", help="the campaign file")
        p.add_argument("--format", choices=["text", "json"], default="text", help="text (default) or json")
        add(p)
    return parser, commands


def main(argv=None):
    args = parsers()[0].parse_args(argv)
    from .spec import CampaignError
    try:
        result = cli.COMMANDS[args.command][2](args)
    except CampaignError as e:
        print(f"mallard campaign {args.command}: {e}", file=sys.stderr)
        return 1
    status, text, data = result
    if args.format == "json":
        json.dump(_clean(data), sys.stdout, indent=1, allow_nan=False)
        sys.stdout.write("\n")
    elif text:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
