"""
Merge multiple JSON batch reports (e.g. from parallel shards) into a single summary.

Usage:
    python src/merge_batch_reports.py logs/shard0.json logs/shard1.json ... \
        --output logs/merged_report.json

    # Glob pattern shorthand:
    python src/merge_batch_reports.py --glob "logs/shard*.json" \
        --output logs/merged_report.json
"""

import argparse
import json
import sys
from pathlib import Path


def merge_reports(report_paths: list[Path]) -> dict:
    if not report_paths:
        raise ValueError("No report files provided.")

    merged_succeeded: list[dict] = []
    merged_failed: list[dict] = []
    merged_skipped: list[int] = []
    merged_would_process: list[int] = []
    total_rows_upserted = 0
    total_runtime = 0.0
    total_processed = 0
    any_dry_run = False

    start_dates: set[str] = set()
    end_dates: set[str] = set()

    for path in report_paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        start_dates.add(data.get("start_date", ""))
        end_dates.add(data.get("end_date", ""))

        summary = data.get("summary", {})
        merged_succeeded.extend(summary.get("succeeded", []))
        merged_failed.extend(summary.get("failed", []))
        merged_skipped.extend(summary.get("skipped", []))
        merged_would_process.extend(summary.get("would_process", []))
        total_rows_upserted += summary.get("total_rows_upserted", 0)
        total_runtime += summary.get("total_runtime_seconds", 0.0)
        total_processed += summary.get("processed", 0)
        if summary.get("dry_run"):
            any_dry_run = True

    # Deduplicate skipped/would_process (a station in multiple shards is unusual but safe)
    merged_skipped = sorted(set(merged_skipped))
    merged_would_process = sorted(set(merged_would_process))

    merged_summary: dict = {
        "processed": total_processed,
        "succeeded": merged_succeeded,
        "failed": merged_failed,
        "skipped": merged_skipped,
        "total_rows_upserted": total_rows_upserted,
        "total_runtime_seconds": total_runtime,
    }
    if any_dry_run:
        merged_summary["dry_run"] = True
        merged_summary["would_process"] = merged_would_process

    return {
        "merged_from": [str(p) for p in report_paths],
        "shard_count": len(report_paths),
        "start_date": "/".join(sorted(start_dates)) if len(start_dates) > 1 else next(iter(start_dates), ""),
        "end_date": "/".join(sorted(end_dates)) if len(end_dates) > 1 else next(iter(end_dates), ""),
        "summary": merged_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge multiple batch_train_predict JSON reports into one summary."
    )
    parser.add_argument(
        "reports",
        nargs="*",
        help="Paths to JSON report files to merge.",
    )
    parser.add_argument(
        "--glob",
        default="",
        help="Glob pattern to collect report files (e.g. 'logs/shard*.json').",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Output path for the merged JSON report. Prints to stdout if omitted.",
    )

    args = parser.parse_args()

    paths: list[Path] = []
    if args.glob:
        # Glob is relative to cwd
        paths.extend(sorted(Path(".").glob(args.glob)))
    for r in args.reports:
        paths.append(Path(r))

    if not paths:
        print("ERROR: no report files found. Provide paths or --glob pattern.", file=sys.stderr)
        return 1

    missing = [p for p in paths if not p.exists()]
    if missing:
        for m in missing:
            print(f"ERROR: file not found: {m}", file=sys.stderr)
        return 1

    merged = merge_reports(paths)
    out = json.dumps(merged, indent=2)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(out, encoding="utf-8")
        summary = merged["summary"]
        print(
            f"Merged {len(paths)} reports -> {args.output}\n"
            f"  Succeeded : {len(summary['succeeded'])} stations "
            f"({summary['total_rows_upserted']} rows)\n"
            f"  Failed    : {len(summary['failed'])} stations\n"
            f"  Skipped   : {len(summary['skipped'])} stations\n"
            f"  Runtime   : {summary['total_runtime_seconds']:.1f}s total across all shards"
        )
    else:
        print(out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
