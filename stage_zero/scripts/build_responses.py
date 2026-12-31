from pathlib import Path
import csv
import hashlib
import json
from obspy import read_inventory

output = Path("outputs/responses.json")

if output.exists():
    raise SystemExit("Output already exists. Preserve it before rebuilding.")

with Path("outputs/manifest.tsv").open(newline="", encoding="utf-8") as f:
    sources = [
        row for row in csv.DictReader(f, delimiter="\t")
        if "/station/" in row["source_url"]
    ]

if not sources:
    raise SystemExit("No StationXML sources found in manifest.")

epochs = []

for source in sources:
    path = Path(source["local_path"])
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    if digest != source["sha256"]:
        raise SystemExit(f"Hash mismatch: {path}")

    inventory = read_inventory(str(path))

    for network in inventory:
        if network.code != "NK":
            continue

        for station in network:
            if station.code != "KKN":
                continue

            for channel in station:
                if channel.code not in ("BHE", "BHN", "BHZ"):
                    continue

                response = channel.response
                sensitivity = (
                    response.instrument_sensitivity if response else None
                )

                epochs.append({
                    "channel": f"NK.KKN.{channel.location_code}.{channel.code}",
                    "epoch_start_utc": str(channel.start_date)
                        if channel.start_date else None,
                    "epoch_end_utc": str(channel.end_date)
                        if channel.end_date else None,
                    "sample_rate_hz": channel.sample_rate,
                    "input_units": sensitivity.input_units
                        if sensitivity else None,
                    "output_units": sensitivity.output_units
                        if sensitivity else None,
                    "sensitivity": sensitivity.value
                        if sensitivity else None,
                    "reference_frequency_hz": sensitivity.frequency
                        if sensitivity else None,
                    "response_stages": len(response.response_stages or [])
                        if response else 0,
                    "source_path": str(path),
                    "source_sha256": digest,
                })

if not epochs:
    raise SystemExit("No matching KKN channel epochs found.")

with output.open("x", encoding="utf-8") as f:
    json.dump(epochs, f, indent=2)

print("StationXML files:", len(sources))
print("Channel epoch records:", len(epochs))
print("Output:", output)