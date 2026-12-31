"""Copy only explicitly selected samples for manual review."""

import argparse
from pathlib import Path

from makediffsinger.review import make_review_pack
from makediffsinger.script_utils import (add_metric_tails, add_quality_exclusions, add_resources,
                                        add_selection, criteria, get_resources, metric_tails, run)
from makediffsinger.selection import QualityRule, select, select_quality
from makediffsinger.storage import load_annotations


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    add_selection(parser, quality=False)
    add_resources(parser, statistics_only=True)
    add_quality_exclusions(parser)
    parser.add_argument("--output", type=Path, required=True)
    rule = parser.add_mutually_exclusive_group()
    rule.add_argument("--bottom-fraction", type=float, help="Select the worst fraction by alignment quality rank.")
    add_metric_tails(rule, "--metric-tails")
    parser.add_argument("--group-by", choices=("speaker", "subset", "language"),
                        help="Apply the quality rule separately to each group.")
    return parser


def execute(args):
    selected = select(load_annotations(args.input), criteria(args))
    if args.bottom_fraction is not None or args.metric_tails is not None:
        rule = QualityRule(args.bottom_fraction, group_by=args.group_by,
                           metric_tails=metric_tails(args.metric_tails, args.group_by))
        selected = select_quality(selected, rule, tifa_repo=get_resources(args).tifa_repo)
    elif args.group_by or not args.sample:
        raise ValueError("Select --sample IDs/patterns, --bottom-fraction or --metric-tails.")
    return make_review_pack(selected, args.output), 0


def main(argv=None):
    return run(build_parser(), execute, argv)


if __name__ == "__main__":
    raise SystemExit(main())
