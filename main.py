"""Run the reproducible AtomicAds CSV-to-reports pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.data_exploration import generate_data_summary
from src.evaluation import evaluate_scores
from src.output_generator import generate_outputs


def main() -> None:
    """Rebuild deterministic outputs offline, or validate existing outputs only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="directory containing the three assignment CSV files")
    parser.add_argument("--output-dir", default="outputs", help="directory for generated reports and CSV files")
    parser.add_argument(
        "--validate-only", action="store_true",
        help="validate existing score/recommendation files without rebuilding them",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    args = parser.parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(name)s: %(message)s")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    generate_data_summary(args.data_dir, output_dir / "data_summary.txt")
    output_summary = generate_outputs(
        data_dir=args.data_dir,
        output_dir=output_dir,
        rebuild_offline=not args.validate_only,
    )
    evaluation_summary = evaluate_scores(output_dir)
    final_summary = {
        "pipeline_mode": "validate_only" if args.validate_only else "offline_rebuild",
        "output_checks": output_summary,
        "evaluation": {
            "match_url_count": evaluation_summary["matches"]["url_count"],
            "miss_url_count": evaluation_summary["misses"]["url_count"],
            "match_relevant_percent": evaluation_summary["matches"]["relevant_percent"],
            "miss_relevant_percent": evaluation_summary["misses"]["relevant_percent"],
            "crawl_comparison_count": evaluation_summary["crawl_comparison_count"],
        },
    }
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
