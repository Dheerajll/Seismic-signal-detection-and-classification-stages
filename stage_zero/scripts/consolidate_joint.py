import argparse
import csv
import json
from collections import defaultdict
from datetime import date, timedelta
from math import isclose
from pathlib import Path

parser = argparse.ArgumentParser(description="Consolidate Stage 0 joint coverage exports")
parser.add_argument("--root", type=Path, default=Path("outputs/joint_checks/current"))
parser.add_argument("--output", type=Path, default=Path("outputs/joint_checks/current/consolidated"))
args = parser.parse_args()
root = args.root
out = args.output
blocks = []
totals = defaultdict(lambda: [0.0, 0.0, 0.0, 0])

for partition in ("calibration", "report_only"):
    folders = sorted(root.glob(f"{partition}_*"))
    assert len(folders) == 9, (partition, len(folders))

    for folder in folders:
        summary = json.loads(
            (folder / "block_summary.json").read_text()
        )

        with (folder / "joint_coverage.csv").open() as f:
            days = list(csv.DictReader(f))

        with (folder / "joint_gaps.csv").open() as f:
            gaps = list(csv.DictReader(f))

        start = date.fromisoformat(summary["start_utc"])
        end = date.fromisoformat(summary["end_utc_exclusive"])
        assert end - start == timedelta(days=14)
        assert summary["partition"] == partition
        assert len(days) == 14

        expected_dates = {
            str(start + timedelta(days=i)) for i in range(14)
        }
        assert {r["date_utc"] for r in days} == expected_dates

        available = sum(float(r["joint_available_s"]) for r in days)
        missing = sum(float(r["joint_missing_s"]) for r in days)
        gap_total = sum(float(r["duration_s"]) for r in gaps)
        nominal = summary["nominal_s"]

        for actual, expected in (
            (available, summary["joint_available_s"]),
            (missing, summary["joint_missing_s"]),
            (missing, gap_total),
            (available + missing, nominal),
        ):
            assert isclose(
                actual, expected, rel_tol=0, abs_tol=0.000001
            ), folder

        blocks.append({
            "partition": partition,
            "start_utc": str(start),
            "end_utc_exclusive": str(end),
            "nominal_s": nominal,
            "joint_available_s": round(available, 2),
            "joint_missing_s": round(missing, 2),
            "availability_percent": summary["availability_percent"],
        })

        t = totals[partition]
        t[0] += nominal
        t[1] += available
        t[2] += missing
        t[3] += 1

out.mkdir(parents=True, exist_ok=False)

with (out / "blocks_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=blocks[0].keys())
    writer.writeheader()
    writer.writerows(blocks)

with (out / "partition_summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "partition", "blocks", "nominal_s",
        "joint_available_s", "joint_missing_s", "availability_percent"
    ])

    for partition, (nominal, available, missing, count) in totals.items():
        percent = 100 * available / nominal
        writer.writerow([
            partition, count, nominal, round(available, 2),
            round(missing, 2), round(percent, 6)
        ])
        print(partition, round(available, 2),
              round(missing, 2), f"{percent:.6f}%")

print("PASS: 18 block exports validated and consolidated.")