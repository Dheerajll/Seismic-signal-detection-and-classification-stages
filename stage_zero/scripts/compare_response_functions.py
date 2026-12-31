import csv
import json
from pathlib import Path

import numpy as np
from obspy import read_inventory

rows = json.loads(Path("outputs/responses.json").read_text())
paths = sorted({r["source_path"] for r in rows})

channels = {"BHE", "BHN", "BHZ"}
frequencies = np.geomspace(0.5, 15.0, 200)
references = {}
results = []

for path in paths:
    inventory = read_inventory(path, format="STATIONXML")
    found = set()

    for network in inventory:
        for station in network:
            for channel in station:
                if (network.code != "NK" or station.code != "KKN"
                        or channel.location_code != ""
                        or channel.code not in channels):
                    continue

                found.add(channel.code)
                key = channel.code

                if channel.response is None:
                    raise SystemExit(f"FAIL: No response for {key}")

                response = (
                    channel.response.get_evalresp_response_for_frequencies(
                        frequencies, output="VEL"
                    )
                )

                if not np.all(np.isfinite(response)):
                    raise SystemExit(f"FAIL: Nonfinite response for {key}")

                if key not in references:
                    references[key] = response.copy()

                reference = references[key]

                if np.any(np.abs(reference) == 0):
                    raise SystemExit(f"FAIL: Zero reference for {key}")

                ratio = response / reference
                relative_error = float(np.max(np.abs(ratio - 1)))
                phase_error = float(
                    np.max(np.abs(np.angle(ratio, deg=True)))
                )

                results.append({
                    "channel": key,
                    "source": path,
                    "epoch_start": str(channel.start_date),
                    "epoch_end": str(channel.end_date),
                    "max_relative_complex_difference": relative_error,
                    "max_phase_difference_deg": phase_error,
                })

                print(
                    key, path,
                    f"relative_diff={relative_error:.3e}",
                    f"phase_diff_deg={phase_error:.3e}",
                )

    if found != channels:
        raise SystemExit(f"CHECK: Missing channels in {path}")

out = Path("outputs/response_function_comparison.csv")

with out.open("x", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print(f"Saved: {out}")