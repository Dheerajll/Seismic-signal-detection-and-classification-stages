"""Run the canonical Stage 0 joint-coverage exports from a CSV batch."""
import argparse
import csv
import glob
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=Path("inputs/joint_batch.csv"))
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("outputs/joint_checks/current"),
        help="New directory for this batch; it must not already exist.",
    )
    args = parser.parse_args()

    with args.batch.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 18:
        raise SystemExit(f"FAIL: Expected 18 canonical blocks, found {len(rows)}")
    counts = {name: sum(r["partition"] == name for r in rows)
              for name in ("calibration", "report_only")}
    if counts != {"calibration": 9, "report_only": 9}:
        raise SystemExit(f"FAIL: Expected 9 blocks per partition, got {counts}")
    if args.output_root.exists():
        raise SystemExit(f"FAIL: Output root already exists: {args.output_root}")

    jobs = []
    seen = set()
    for row in rows:
        partition = row["partition"]
        start = date.fromisoformat(row["start"])
        if partition not in counts or (partition, start) in seen:
            raise SystemExit(f"FAIL: Invalid or duplicate batch entry: {row}")
        seen.add((partition, start))
        pattern = row["pattern"].strip()
        if not pattern or not glob.glob(pattern, recursive=True):
            raise SystemExit(f"FAIL: No inputs match {pattern!r}")
        files = sorted(Path(p) for p in glob.glob(pattern, recursive=True))
        if len(files) != 14:
            raise SystemExit(f"FAIL: {pattern} matched {len(files)} files, expected 14")
        output = args.output_root / f"{partition}_{start:%Y%m%d}"
        jobs.append((partition, start, start + timedelta(days=14), pattern, output))

    for partition, start, end, pattern, output in jobs:
        print(f"Processing {partition} {start}", flush=True)
        subprocess.run([
            sys.executable,
            str(Path(__file__).with_name("export_joint_block.py")),
            pattern, "--start", str(start), "--end", str(end),
            "--partition", partition, "--output", str(output),
        ], check=True)
    print(f"PASS: completed {len(jobs)} exports under {args.output_root}")


if __name__ == "__main__":
    main()
