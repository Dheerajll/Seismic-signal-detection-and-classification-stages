from pathlib import Path
import csv
import hashlib
from obspy import read, UTCDateTime

manifest = Path("outputs/manifest.tsv")
coverage_file = Path("outputs/coverage.csv")
gaps_file = Path("outputs/gaps.csv")

if coverage_file.exists() or gaps_file.exists():
    raise SystemExit("Output exists. Preserve it before rebuilding.")

with manifest.open(newline="", encoding="utf-8") as f:
    requests = [
        r for r in csv.DictReader(f, delimiter="\t")
        if "/dataselect/" in r["source_url"]
    ]

if not requests:
    raise SystemExit("No waveform requests found.")

coverage, gaps = [], []
STEP_NS = 20_000_000
NS = 1_000_000_000

def timestamp(ns):
    return str(UTCDateTime(ns=int(ns), precision=9))

def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def merge(spans):
    merged, overlaps = [], []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            left, right = merged[-1]
            if a < right:
                overlaps.append((a, min(b, right)))
            merged[-1] = (left, max(right, b))
        else:
            merged.append((a, b))
    return merged, overlaps

def missing(spans, start, end):
    result, cursor = [], start
    for a, b in spans:
        if a > cursor:
            result.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < end:
        result.append((cursor, end))
    return result

def intersect(first, second):
    return merge([
        (max(a, c), min(b, d))
        for a, b in first
        for c, d in second
        if max(a, c) < min(b, d)
    ])[0]

def ceil_div(a, b):
    return -(-a // b)

for request in requests:
    start = UTCDateTime(request["start_utc"]).ns
    end = UTCDateTime(request["end_utc"]).ns
    rid = request["id"]
    status = request["http_status"]

    if end <= start:
        raise SystemExit(f"Invalid interval: {rid}")

    stream = None
    if status == "200":
        path = Path(request["local_path"])
        if not path.is_file() or file_hash(path) != request["sha256"]:
            raise SystemExit(f"Missing or changed file: {path}")
        stream = read(str(path))
    elif status != "204":
        raise SystemExit(f"Unexpected status: {rid} {status}")

    channel_spans = []

    def record(channel, spans, overlaps, sample_count):
        present_ns = sum(b - a for a, b in spans)
        state = (
            "no_data_returned" if status == "204"
            else "complete" if present_ns == end - start
            else "partial"
        )

        coverage.append({
            "request_id": rid,
            "channel": channel,
            "start_utc": timestamp(start),
            "end_utc": timestamp(end),
            "status": state,
            "nominal_rate_hz": 50,
            "returned_samples": sample_count,
            "present_seconds": present_ns / NS,
            "missing_seconds": (end - start - present_ns) / NS,
            "overlap_seconds": (
                sum(b - a for a, b in overlaps) / NS
                if channel != "BHE+BHN+BHZ" else ""
            ),
        })

        if status == "200":
            for kind, intervals in [
                ("gap", missing(spans, start, end)),
                ("overlap", overlaps),
            ]:
                for a, b in intervals:
                    gaps.append({
                        "request_id": rid,
                        "channel": channel,
                        "kind": kind,
                        "start_utc": timestamp(a),
                        "end_utc": timestamp(b),
                        "seconds": (b - a) / NS,
                    })

    for channel in ("BHE", "BHN", "BHZ"):
        spans, sample_count = [], 0

        if stream is not None:
            for trace in stream.select(id=f"NK.KKN..{channel}"):
                if trace.stats.sampling_rate != 50:
                    raise SystemExit(f"Unexpected sample rate: {rid}")

                first = trace.stats.starttime.ns
                n = trace.stats.npts

                # Count samples whose timestamps lie inside the window.
                i0 = max(0, ceil_div(start - first, STEP_NS))
                i1 = min(n, ceil_div(end - first, STEP_NS))
                sample_count += max(0, i1 - i0)

                # Each sample represents one 20 ms interval.
                a = max(start, first)
                b = min(end, first + n * STEP_NS)
                if a < b:
                    spans.append((a, b))

        merged, overlaps = merge(spans)
        channel_spans.append(merged)
        record(channel, merged, overlaps, sample_count)

    joint = intersect(
        intersect(channel_spans[0], channel_spans[1]),
        channel_spans[2],
    )
    record("BHE+BHN+BHZ", joint, [], "")

def write_csv(path, rows, fields):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

write_csv(coverage_file, coverage, list(coverage[0]))
write_csv(gaps_file, gaps, [
    "request_id", "channel", "kind",
    "start_utc", "end_utc", "seconds",
])

print("Requests processed:", len(requests))
print("Coverage rows:", len(coverage))
print("Gap/overlap rows:", len(gaps))