"""Command line interface: ``geoweightcheck scores|rank|pairs|chance``."""
from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from . import __version__
from .compare import chance_of_changes, compare_pairs, rank_models
from .core import regional_scores


def _names(text):
    """Parse ``col1,col2=Label``."""
    pairs = [item.split("=", 1) for item in text.split(",") if item]
    return {p[0].strip(): p[-1].strip() for p in pairs}


def _columns(text):
    return [c.strip() for c in text.split(",") if c.strip()]


def parser():
    p = argparse.ArgumentParser(prog="geoweightcheck", description="Check whether a model comparison depends on how regions are weighted.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    for name, text in (("scores", "aggregate held-out predictions to regional errors"),
                       ("rank", "error and rank of each model under both weightings"),
                       ("pairs", "compare every pair of models"),
                       ("chance", "order changes expected if counts were assigned to regions at random")):
        s = sub.add_parser(name, help=text, description=text)
        s.add_argument("input", help="CSV file")
        s.add_argument("--models", required=True, type=_names, help="comma-separated columns, optionally column=Label")
        s.add_argument("--region", default="region", help="region column (default: region)")
        s.add_argument("--by", type=_columns, default=[], help="comma-separated columns that separate comparisons")
        if name == "scores":
            s.add_argument("--observed", required=True, help="observation column")
        else:
            s.add_argument("--count", default="n", help="record-count column (default: n)")
        if name in ("pairs", "chance"):
            s.add_argument("--draws", type=int, default=20000)
            s.add_argument("--seed", type=int, default=42)
        if name == "pairs":
            s.add_argument("--blocks", help="column whose values are resampled as whole blocks")
            s.add_argument("--interval", choices=("percentile", "bca"), default="percentile")
        s.add_argument("-o", "--output", help="output file (default: standard output)")
    return p


def main(argv=None):
    a = parser().parse_args(argv)
    # Region codes such as US state "06" must stay text.
    try:
        table = pd.read_csv(a.input, dtype={c: str for c in [a.region, *a.by]})
        if a.command == "scores":
            out = regional_scores(table, a.observed, a.models, a.region, a.by)
        elif a.command == "rank":
            out = rank_models(table, a.models, a.count, a.region, a.by)
        elif a.command == "pairs":
            out = compare_pairs(table, a.models, a.count, a.region, a.by, draws=a.draws, seed=a.seed,
                                blocks=a.blocks, interval=a.interval)
        else:
            out = chance_of_changes(table, a.models, a.count, a.region, a.by, draws=a.draws, seed=a.seed)
    except (KeyError, ValueError, OSError) as error:
        print(f"geoweightcheck: {error}", file=sys.stderr)
        return 2
    text = json.dumps(out, indent=2) + "\n" if isinstance(out, dict) else out.to_csv(index=False, lineterminator="\n")
    if a.output:
        with open(a.output, "w", encoding="utf-8", newline="") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    if a.command == "pairs":
        print(f"{len(out)} pairs, {int(out.changes_order.sum())} change order", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
