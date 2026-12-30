import csv
import glob
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

with open("joint_batch.csv") as f:
    rows = list(csv.DictReader(f))

if len(rows) != 16:
    raise SystemExit("FAIL: Expected 16 remaining blocks.")

jobs = []

for row in rows:
    partition = row["partition"]
    start = date.fromisoformat(row["start"])
    end = start + timedelta(days=14)
    pattern = row["pattern"].strip()

    if partition not in ("calibration", "report_only"):
        raise SystemExit("FAIL: Invalid partition.")

    if not pattern or not glob.glob(pattern, recursive=True):
        raise SystemExit(f"FAIL: Check input pattern for {start}")

    output = Path(
        f"outputs/joint_checks/{partition}_{start:%Y%m%d}"
    )

    if output.exists():
        raise SystemExit(f"FAIL: Output already exists: {output}")

    jobs.append((partition, start, end, pattern, output))

for partition, start, end, pattern, output in jobs:
    print(f"\nProcessing {partition} {start}", flush=True)

    subprocess.run([
        sys.executable, "export_joint_block.py",
        pattern,
        "--start", str(start),
        "--end", str(end),
        "--partition", partition,
        "--output", str(output),
    ], check=True)

print("\nPASS: All 16 exports completed.")