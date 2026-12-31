"""Inspect the ranked quality tail and preview exclusions without writing files."""

import argparse
from pathlib import Path

from makediffsinger.quality import quality_tail_summary
from makediffsinger.script_utils import (add_metric_tails, add_quality_exclusions, add_resources,
                                        add_selection, criteria, get_resources, metric_tails, run)
from makediffsinger.storage import load_annotations


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Saved annotation directory.")
    add_selection(parser, quality=False)
    add_resources(parser, statistics_only=True)
    add_quality_exclusions(parser)
    parser.add_argument("--percentile-group", choices=("speaker", "subset", "language"),
                        help="Rank and summarize each existing group separately.")
    parser.add_argument("--bands", type=int, default=10, help="Number of rank bands per group for display.")
    rule = parser.add_mutually_exclusive_group()
    rule.add_argument("--preview-fraction", type=float, help="Preview this exclusion fraction without applying it.")
    add_metric_tails(rule, "--preview-metric-tails")
    return parser


def execute(args):
    policy = metric_tails(args.preview_metric_tails, args.percentile_group)
    report = quality_tail_summary(load_annotations(args.input), criteria(args), bands=args.bands, preview_metric_tails=policy,
                                  preview_fraction=args.preview_fraction, tifa_repo=get_resources(args).tifa_repo)
    return report, 0


def main(argv=None):
    return run(build_parser(), execute, argv)


if __name__ == "__main__":
    raise SystemExit(main())
