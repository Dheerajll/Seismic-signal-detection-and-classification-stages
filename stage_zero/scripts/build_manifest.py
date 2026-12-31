from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlencode
import csv
import hashlib

response = Path("response")
output = Path("outputs/manifest.tsv")

if output.exists():
    raise SystemExit("Manifest already exists. Preserve it before rebuilding.")

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

rows = []

for summary in sorted(response.glob("coverage_probe_*/coverage_summary.csv")):
    folder = summary.parent
    stamp = folder.name.removeprefix("coverage_probe_")
    run_time = datetime.strptime(
        stamp, "%Y%m%dT%H%M%SZ"
    ).replace(tzinfo=timezone.utc).isoformat()

    with summary.open(newline="", encoding="utf-8") as f:
        for number, item in enumerate(csv.DictReader(f), 1):
            filename = item.get("saved_file", "")
            path = folder / filename if filename else None

            if path and not path.is_file():
                raise SystemExit(f"Missing saved file: {path}")

            query = urlencode({
                "net": "NK",
                "sta": "KKN",
                "loc": "",
                "cha": "BH?",
                "starttime": item["start_utc"].removesuffix("Z"),
                "endtime": item["end_utc"].removesuffix("Z"),
                "format": "miniseed",
            })

            rows.append({
                "id": f"{folder.name}:{number}",
                "start_utc": item["start_utc"],
                "end_utc": item["end_utc"],
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channels": "BH?",
                "source_url": "https://service.earthscope.org/fdsnws/dataselect/1/query",
                "query": query,
                "query_basis": "reconstructed from probe script",
                "retrieved_utc": "unknown",
                "run_started_utc": run_time,
                "http_status": item["http_status"],
                "bytes": item["bytes"],
                "local_path": str(path) if path else "",
                "sha256": sha256(path) if path else "",
                "error": item.get("error", ""),
            })

if not rows:
    raise SystemExit("No coverage summaries found.")

output.parent.mkdir(exist_ok=True)

with output.open("x", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)

print("Manifest:", output)
print("Request rows:", len(rows))
print("Saved waveform references:", sum(bool(r["local_path"]) for r in rows))