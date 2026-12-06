"""python -m mallard.campaign COMMAND campaign.toml: plan, run and analyze a campaign."""
import argparse
import json
import sys

from . import cli


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m mallard.campaign",
                                     description="Plan, run and analyze a simulation campaign "
                                                 "(docs/guide/campaigns.md).")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    for name, (summary, add, _) in cli.COMMANDS.items():
        p = sub.add_parser(name, help=summary, description=summary)
        p.add_argument("campaign", metavar="campaign.toml", help="the campaign file")
        p.add_argument("--format", choices=["text", "json"], default="text", help="text (default) or json")
        add(p)
    args = parser.parse_args(argv)
    from .spec import CampaignError
    try:
        result = cli.COMMANDS[args.command][2](args)
    except CampaignError as e:
        print(f"mallard campaign {args.command}: {e}", file=sys.stderr)
        return 1
    status, text, data = result
    if args.format == "json":
        json.dump(data, sys.stdout, indent=1)
        sys.stdout.write("\n")
    elif text:
        sys.stdout.write(text if text.endswith("\n") else text + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
