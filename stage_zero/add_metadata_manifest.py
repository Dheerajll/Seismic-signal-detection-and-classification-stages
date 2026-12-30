from pathlib import Path
import csv
import hashlib

manifest = Path("outputs/manifest.tsv")

with manifest.open(newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    fields = reader.fieldnames
    existing = list(reader)

sources = [
    ("response/kkn_stage0_response.xml", "station"),
    ("response/kkn_all_response_epochs.xml", "station"),
    ("response/usgs_event_20261224T055105Z.json", "usgs"),
]

new_rows = []

for filename, kind in sources:
    path = Path(filename)
    if not path.is_file():
        raise SystemExit(f"Missing file: {path}")

    if any(row["local_path"] == filename for row in existing):
        continue

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)

    row = dict.fromkeys(fields, "")
    row.update({
        "id": f"source:{path.name}",
        "source_url": (
            "https://service.earthscope.org/fdsnws/station/1/query"
            if kind == "station"
            else "https://earthquake.usgs.gov/fdsnws/event/1/query"
        ),
        "query": (
            "unknown" if kind == "station"
            else "eventid=us7000tbwb&format=geojson"
        ),
        "query_basis": "saved source and reported request",
        "retrieved_utc": "unknown",
        "http_status": "200",
        "bytes": str(path.stat().st_size),
        "local_path": filename,
        "sha256": digest.hexdigest(),
    })
    new_rows.append(row)

with manifest.open("a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
    writer.writerows(new_rows)

print("Metadata rows added:", len(new_rows))
print("Total manifest rows:", len(existing) + len(new_rows))