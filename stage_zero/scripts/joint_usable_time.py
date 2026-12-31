import argparse
import glob
from obspy import read, UTCDateTime

parser = argparse.ArgumentParser()
parser.add_argument("--day", required=True)
parser.add_argument("pattern", help="Glob matching saved MiniSEED files")
args = parser.parse_args()

day = UTCDateTime(args.day)
day_ns = day.ns
step_ns = 20_000_000
day_samples = 4_320_000
channels = ("BHE", "BHN", "BHZ")

intervals = {channel: [] for channel in channels}
locations = set()

files = sorted(glob.glob(args.pattern, recursive=True))
if not files:
    raise SystemExit("FAIL: No files matched.")

for path in files:
    for trace in read(path, headonly=True):
        h = trace.stats
        if h.network != "NK" or h.station != "KKN":
            continue
        if h.channel not in channels:
            continue
        if abs(h.sampling_rate - 50.0) > 1e-6:
            raise SystemExit(f"FAIL: Unexpected rate in {path}")

        offset = h.starttime.ns - day_ns
        first = round(offset / step_ns)
        residual = offset - first * step_ns

        # Allow up to 1 microsecond of timestamp rounding.
        if abs(residual) > 1_000:
            raise SystemExit(
                f"CHECK: Off-grid timestamp {trace.id}, "
                f"{residual} ns residual, {path}"
            )

        start = max(0, first)
        end = min(day_samples, first + h.npts)

        if end > start:
            locations.add(h.location)
            intervals[h.channel].append((start, end))

if len(locations) != 1:
    raise SystemExit("CHECK: Missing data or multiple location codes.")

def merge(ranges):
    result = []
    for start, end in sorted(ranges):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result

def intersect(left, right):
    return merge([
        (max(a, c), min(b, d))
        for a, b in left
        for c, d in right
        if max(a, c) < min(b, d)
    ])

for channel in channels:
    intervals[channel] = merge(intervals[channel])
    if not intervals[channel]:
        raise SystemExit(f"CHECK: No coverage for {channel}")

    count = sum(b - a for a, b in intervals[channel])
    print(f"{channel}: usable={count / 50:.2f} s, "
          f"missing={(day_samples - count) / 50:.2f} s")

joint = intervals["BHE"]
for channel in ("BHN", "BHZ"):
    joint = intersect(joint, intervals[channel])

count = sum(b - a for a, b in joint)
print(f"JOINT usable: {count / 50:.2f} s")
print(f"JOINT missing: {(day_samples - count) / 50:.2f} s")

cursor = 0
for start, end in joint + [(day_samples, day_samples)]:
    if start > cursor:
        t0 = day + cursor / 50
        t1 = day + start / 50
        print(f"Joint gap: {t0} -> {t1} "
              f"({(start - cursor) / 50:.2f} s)")
    cursor = max(cursor, end)