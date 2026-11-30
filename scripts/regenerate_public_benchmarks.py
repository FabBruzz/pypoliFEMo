"""Regenerate public structural benchmark evidence from committed references."""

from __future__ import annotations

import argparse
from pathlib import Path

from pypolifemo.validation import (
    write_public_benchmark_markdown_table,
    write_public_benchmark_summary,
    write_structural_markdown_table,
    write_structural_summary,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Regenerate public pypoliFEMo structural benchmark evidence."
    )
    parser.add_argument("--test-library", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_public_benchmark_summary(
        args.test_library, args.output_dir / "public-benchmark-summary.json"
    )
    write_public_benchmark_markdown_table(
        args.test_library, args.output_dir / "public-benchmark-table.md"
    )
    write_structural_summary(
        args.test_library, args.output_dir / "all-structural-summary.json"
    )
    write_structural_markdown_table(
        args.test_library, args.output_dir / "all-structural-table.md"
    )


if __name__ == "__main__":
    main()
