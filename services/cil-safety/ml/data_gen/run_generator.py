#!/usr/bin/env python3
"""CLI runner for the RZ-SIM-001 synthetic clinical data generator."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow execution directly from repo root or data_gen/ without PYTHONPATH set
_CIL_SAFETY_DIR = Path(__file__).resolve().parents[2]
if str(_CIL_SAFETY_DIR) not in sys.path:
    sys.path.insert(0, str(_CIL_SAFETY_DIR))

from ml.config import DEFAULT_SEED  # noqa: E402
from ml.data_gen.generator import ClinicalDataGenerator  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RZ-SIM-001 synthetic clinical data")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--output-dir",
        default="data/synthetic",
        help="Output directory for synthetic CSV files (default: data/synthetic)",
    )
    parser.add_argument(
        "--ground-truth-dir",
        default=None,
        help="Optional directory for ground_truth_metadata.json (defaults to sibling ground_truth/)",
    )
    parser.add_argument(
        "--fixtures-dir",
        default=None,
        help="Optional directory to write 8-row sample_*.csv reference fixtures",
    )
    args = parser.parse_args()

    gen = ClinicalDataGenerator(seed=args.seed)
    datasets = gen.generate_all(
        output_dir=args.output_dir,
        ground_truth_dir=args.ground_truth_dir,
    )

    if args.fixtures_dir:
        gen.write_sample_fixtures(datasets, fixtures_dir=args.fixtures_dir, n_rows=8)

    print(
        f"Generated RZ-SIM-001 datasets (seed={args.seed}) -> {args.output_dir}: "
        f"DM={len(datasets['dm'])}, EX={len(datasets['ex'])}, "
        f"AE={len(datasets['ae'])}, LB={len(datasets['lb'])}"
    )


if __name__ == "__main__":
    main()
