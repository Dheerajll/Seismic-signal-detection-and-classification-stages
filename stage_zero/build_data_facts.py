from pathlib import Path
from collections import Counter
import csv
import json
import hashlib

out = Path("outputs")
target = out / "data_facts.md"

if target.exists():
    raise SystemExit("Output already exists.")

def read_csv(name, delimiter=","):
    with (out / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=delimiter))

manifest = read_csv("manifest.tsv", "\t")
coverage = read_csv("coverage.csv")
sources = read_csv("sources.tsv", "\t")
epochs = json.loads((out / "responses.json").read_text())

requests = [
    r for r in manifest if "/dataselect/" in r["source_url"]
]
statuses = Counter(r["http_status"] for r in requests)

days = {}
for day in ("2024-02-15", "2026-08-26"):
    matches = [
        r for r in coverage
        if r["channel"] == "BHE+BHN+BHZ"
        and r["start_utc"].startswith(day + "T00:00:00")
        and abs(
            float(r["present_seconds"])
            + float(r["missing_seconds"]) - 86400
        ) < 0.001
    ]
    if len(matches) != 1:
        raise SystemExit(f"Expected one full-day result for {day}")
    days[day] = matches[0]

lines = [
    "# Stage 0 — Data facts",
    "",
    "## Station",
    "- Station: NK.KKN, BHE/BHN/BHZ.",
    "- Reported metadata: 50 Hz, 15 response stages, m/s to counts.",
    "- Reported sensitivity: 636,672,000 at 0.05 Hz.",
    "- Both XML files report epochs starting 2016-05-22 with no end date.",
    "- Long-term response stability remains unverified.",
    "",
    "## Target event",
    "- USGS us7000tbwb reports M5.2 landslide.",
    "- USGS origin: 2026-08-26 02:52:10 UTC.",
    "- Adhikari et al. (2026) report relocation origin 02:52:16 UTC.",
    "- These estimates also use different source coordinates.",
    "- USGS-based station distance reported by owner: 57.12 km.",
    "- Scientific source: https://doi.org/10.26443/seismica.v5i2.3433",
    "- Reference time for detection delay remains undecided.",
    "",
    "## Retrieved waveform evidence",
    f"- Requests: {len(requests)}.",
    f"- HTTP statuses: {dict(statuses)}.",
    "- These requests overlap in time. Do not sum them as independent exposure.",
]

for day, row in days.items():
    present = float(row["present_seconds"])
    missing = float(row["missing_seconds"])
    lines.append(
        f"- {day}: {present:.2f} s present, "
        f"{missing:.2f} s missing, "
        f"{100 * present / 86400:.3f}% simultaneous coverage."
    )

lines += [
    "",
    "## Limits",
    "- Coverage describes recorded timestamps using 20 ms sample intervals.",
    "- Three leading-edge intervals of 19.999 ms also appear in joint coverage.",
    "- Unprobed periods remain unknown.",
    "- Signal quality and classification performance remain untested.",
    "- Previously inspected dates include 2024-02-15 and 2026-08-26.",
    "",
    "## Sources and constraints",
    f"- Source register entries: {len(sources)}.",
    f"- Response epoch records: {len(epochs)} including repeated XML descriptions.",
    "- Dataset candidates require provenance, licence and SC suitability checks.",
    "- Project budget: approximately 8 weeks, 15–20 hours per week.",
    "- Final evaluation dates and methods await owner approval.",
    "",
    "## Evidence fingerprints",
]

for name in (
    "manifest.tsv", "coverage.csv", "gaps.csv",
    "responses.json", "sources.tsv"
):
    digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
    lines.append(f"- `{name}` SHA-256 `{digest}`")

with target.open("x", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("Output:", target)
print("Waveform requests:", len(requests))
print("Full-day summaries:", len(days))