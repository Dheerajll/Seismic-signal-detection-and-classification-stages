import argparse
import csv
import glob
import hashlib
import json
from datetime import date
from pathlib import Path

from obspy import read, UTCDateTime

parser = argparse.ArgumentParser()
parser.add_argument("pattern")
parser.add_argument("--start", required=True)
parser.add_argument("--end", required=True)
parser.add_argument("--partition", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

start_date = date.fromisoformat(args.start)
end_date = date.fromisoformat(args.end)
days = (end_date - start_date).days
if days <= 0:
    raise SystemExit("FAIL: End must follow start.")

start = UTCDateTime(args.start)
end = UTCDateTime(args.end)
step_ns = 20_000_000
samples_per_day = 4_320_000
total = days * samples_per_day
channels = ("BHE", "BHN", "BHZ")
ranges = {ch: [] for ch in channels}
locations = set()
sources = []


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def merge(items):
    result = []
    for a, b in sorted(items):
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def intersect(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a = max(left[i][0], right[j][0])
        b = min(left[i][1], right[j][1])
        if a < b:
            result.append((a, b))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return merge(result)


def timestamp(index):
    return str(UTCDateTime(ns=start.ns + index * step_ns))


files = sorted(glob.glob(args.pattern, recursive=True))
if not files:
    raise SystemExit("FAIL: No source files matched.")

for path in files:
    used = False
    for trace in read(path, headonly=True):
        h = trace.stats
        if (h.network != "NK" or h.station != "KKN"
                or h.channel not in channels):
            continue
        if h.endtime < start or h.starttime >= end:
            continue
        if abs(h.sampling_rate - 50.0) > 1e-6:
            raise SystemExit(f"FAIL: Unexpected sample rate in {path}")

        offset = h.starttime.ns - start.ns
        first = round(offset / step_ns)
        residual = offset - first * step_ns

        if abs(residual) > 1_000:
            raise SystemExit(f"CHECK: Off-grid header in {path}")

        a = max(0, first)
        b = min(total, first + h.npts)
        if a < b:
            ranges[h.channel].append((a, b))
            locations.add(h.location)
            used = True

    if used:
        sources.append({
            "path": str(Path(path).resolve()),
            "sha256": sha256(path),
        })

if len(locations) != 1:
    raise SystemExit("CHECK: Missing data or multiple locations.")

for ch in channels:
    ranges[ch] = merge(ranges[ch])
    if not ranges[ch]:
        raise SystemExit(f"CHECK: No coverage for {ch}")

joint = intersect(
    intersect(ranges["BHE"], ranges["BHN"]),
    ranges["BHZ"],
)

gaps = []
cursor = 0
for a, b in joint:
    if a > cursor:
        gaps.append((cursor, a))
    cursor = b
if cursor < total:
    gaps.append((cursor, total))

daily = []
for d in range(days):
    a = d * samples_per_day
    b = a + samples_per_day
    available = sum(
        max(0, min(y, b) - max(x, a)) for x, y in joint
    )
    daily.append({
        "partition": args.partition,
        "date_utc": timestamp(a)[:10],
        "nominal_s": 86400,
        "joint_available_s": available / 50,
        "joint_missing_s": (samples_per_day - available) / 50,
    })

available_samples = sum(b - a for a, b in joint)
missing_samples = sum(b - a for a, b in gaps)
assert available_samples + missing_samples == total

summary = {
    "partition": args.partition,
    "start_utc": args.start,
    "end_utc_exclusive": args.end,
    "nominal_s": total / 50,
    "joint_available_s": available_samples / 50,
    "joint_missing_s": missing_samples / 50,
    "availability_percent": 100 * available_samples / total,
    "evidence": "header-based",
}

out = Path(args.output)
out.mkdir(parents=True, exist_ok=False)

with (out / "joint_coverage.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=daily[0].keys())
    writer.writeheader()
    writer.writerows(daily)

with (out / "joint_gaps.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["start_utc", "end_utc_exclusive", "duration_s"])
    for a, b in gaps:
        writer.writerow([timestamp(a), timestamp(b), (b - a) / 50])

(out / "block_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)

provenance = {
    "script_sha256": sha256(__file__),
    "sample_rate_hz": 50,
    "timestamp_tolerance_ns": 1000,
    "input_pattern": args.pattern,
    "sources": sources,
    "limitations": [
        "Header-based coverage only.",
        "Waveform quality and overlapping values unverified.",
        "Missing coverage may include unsaved source files.",
    ],
}
(out / "provenance.json").write_text(
    json.dumps(provenance, indent=2) + "\n"
)

print(json.dumps(summary, indent=2))
print(f"Saved to {out}")