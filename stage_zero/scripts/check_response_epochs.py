import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

responses = json.loads(
    Path("outputs/responses.json").read_text()
)

with Path(
    "outputs/joint_checks/consolidated/blocks_summary.csv"
).open() as f:
    blocks = list(csv.DictReader(f))

channels = [f"NK.KKN..{ch}" for ch in ("BHE", "BHN", "BHZ")]


def utc(text):
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Check the saved StationXML hashes once per source.
for row in responses:
    path = Path(row["source_path"])

    if not path.is_file():
        raise SystemExit(f"FAIL: Missing XML: {path}")

    if sha256(path) != row["source_sha256"]:
        raise SystemExit(f"FAIL: Hash mismatch: {path}")

results = []

for block in blocks:
    start = utc(block["start_utc"])
    end = utc(block["end_utc_exclusive"])

    for channel in channels:
        candidates = [
            r for r in responses
            if r["channel"] == channel
            and utc(r["epoch_start_utc"]) < end
            and (
                r["epoch_end_utc"] is None
                or utc(r["epoch_end_utc"]) > start
            )
        ]

        # Split the block at any response epoch boundaries.
        boundaries = {start, end}

        for r in candidates:
            a = utc(r["epoch_start_utc"])
            if start < a < end:
                boundaries.add(a)

            if r["epoch_end_utc"] is not None:
                b = utc(r["epoch_end_utc"])
                if start < b < end:
                    boundaries.add(b)

        boundaries = sorted(boundaries)

        covered = 0.0
        conflicting = 0.0

        for a, b in zip(boundaries, boundaries[1:]):
            active = [
                r for r in candidates
                if utc(r["epoch_start_utc"]) <= a
                and (
                    r["epoch_end_utc"] is None
                    or utc(r["epoch_end_utc"]) >= b
                )
            ]

            seconds = (b - a).total_seconds()

            if active:
                covered += seconds

            signatures = {
                (
                    r["sample_rate_hz"],
                    r["input_units"],
                    r["output_units"],
                    r["sensitivity"],
                    r["reference_frequency_hz"],
                    r["response_stages"],
                )
                for r in active
            }

            if len(signatures) > 1:
                conflicting += seconds

        nominal = (end - start).total_seconds()
        missing = nominal - covered

        status = (
            "PASS" if missing == 0 and conflicting == 0
            else "CHECK"
        )

        results.append({
            "partition": block["partition"],
            "block_start_utc": block["start_utc"],
            "channel": channel,
            "epoch_covered_s": covered,
            "epoch_missing_s": missing,
            "conflicting_summary_s": conflicting,
            "status": status,
        })

out = Path("outputs/response_epoch_checks.csv")

with out.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

passed = sum(r["status"] == "PASS" for r in results)
print(f"Channel-block checks passed: {passed}/{len(results)}")
print(f"Saved: {out}")