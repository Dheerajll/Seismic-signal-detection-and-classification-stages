#!/usr/bin/env python3
"""Build a metadata-only USGS regional earthquake inventory. No waveform reads."""

import csv
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

UTC = timezone.utc
STATION_LAT = 27.800
STATION_LON = 85.279
BASE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"


def utc_date(text):
    return datetime.strptime(text, "%Y-%m-%d").replace(tzinfo=UTC)


# Proposed archive interval, end exclusive. All of 2026 is excluded.
START = utc_date("2020-02-20")
END = utc_date("2025-06-11")
# Provisional report-only blocks, UTC start inclusive / end exclusive (E-009).
PROTECTED = [
    (utc_date(a), utc_date(b))
    for a, b in [
        ("2020-08-10", "2020-08-24"),
        ("2021-07-12", "2021-07-26"),
        ("2022-08-08", "2022-08-22"),
        ("2024-09-09", "2024-09-23"),
        ("2021-12-06", "2021-12-20"),
        ("2022-01-10", "2022-01-24"),
        ("2023-02-06", "2023-02-20"),
        ("2024-12-02", "2024-12-16"),
        ("2023-03-13", "2023-03-27"),
    ]
]


def eligible_intervals():
    cursor = START
    for start, end in sorted(PROTECTED):
        if end <= cursor or start >= END:
            continue
        if start > cursor:
            yield cursor, start
        cursor = max(cursor, end)
    if cursor < END:
        yield cursor, END


def query_chunks():
    for start, end in eligible_intervals():
        while start < end:
            stop = min(start + timedelta(days=30), end)
            yield start, stop
            start = stop


def distance_km(lat, lon):
    p1, p2 = map(math.radians, (STATION_LAT, lat))
    dp = p2 - p1
    dl = math.radians(lon - STATION_LON)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, h)))


def fetch_chunk(start, end):
    # USGS can include endtime. Subtract 1 ms and also check returned origins.
    params = {
        "format": "geojson",
        "starttime": start.isoformat(timespec="milliseconds"),
        "endtime": (end - timedelta(milliseconds=1)).isoformat(timespec="milliseconds"),
        "latitude": STATION_LAT,
        "longitude": STATION_LON,
        "minradiuskm": 30,
        "maxradiuskm": 150,
        "minmagnitude": 2.5,
        "eventtype": "earthquake",
    }
    url = BASE_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": "KKN-research-catalogue/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status == 204:
                    return []
                features = json.load(response)["features"]
            if len(features) >= 20000:
                raise RuntimeError("Possible USGS result limit reached. Reduce chunk size.")
            return features
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = exc.headers.get("Retry-After", "")
            time.sleep(max(2 ** (attempt + 1), int(delay) if delay.isdigit() else 0))
        except urllib.error.URLError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


FIELDS = [
    "event_id", "origin_utc", "origin_ms_utc", "magnitude", "magnitude_type",
    "latitude", "longitude", "depth_km", "distance_km", "url",
    "group_c_precheck", "stage5_earthquake_control_precheck",
    "kkn_waveform_coverage", "assignment",
]


def main():
    chunks = list(query_chunks())
    rows = {}
    skipped = 0
    for index, (start, end) in enumerate(chunks, 1):
        features = fetch_chunk(start, end)
        print(f"{index}/{len(chunks)} {start.date()} to {end.date()}: {len(features)} returned", flush=True) #type:ignore
        for feature in features: #type:ignore
            p = feature["properties"]
            coords = (feature.get("geometry") or {}).get("coordinates")
            if not coords or len(coords) < 2 or p.get("time") is None or p.get("mag") is None:
                skipped += 1
                continue
            origin = datetime.fromtimestamp(p["time"] / 1000, UTC)
            lat, lon = coords[1], coords[0]
            distance = distance_km(lat, lon)
            if not (start <= origin < end and 30 <= distance <= 150 and p["mag"] >= 2.5):
                skipped += 1
                continue
            if p.get("type") != "earthquake":
                skipped += 1
                continue
            event_id = feature["id"]
            rows[event_id] = {
                "event_id": event_id,
                "origin_utc": origin.isoformat(timespec="milliseconds"),
                "origin_ms_utc": p["time"],
                "magnitude": p["mag"],
                "magnitude_type": p.get("magType"),
                "latitude": lat,
                "longitude": lon,
                "depth_km": coords[2] if len(coords) > 2 else None,
                "distance_km": round(distance, 3),
                "url": p.get("url"),
                "group_c_precheck": (
                    p["mag"] >= 2.5 and 30 <= distance <= 150
                ),
                "stage5_earthquake_control_precheck": (
                    p["mag"] >= 4.0 and 50 <= distance <= 150
                ),
                "kkn_waveform_coverage": "unverified",
                "assignment": "unassigned",
            }
        if index < len(chunks):
            time.sleep(1.1)

    root = Path(__file__).resolve().parent.parent / "outputs" / "regional_catalogue"
    run = root / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True, exist_ok=False)
    ordered = sorted(rows.values(), key=lambda row: (row["origin_ms_utc"], row["event_id"]))
    with (run / "regional_catalogue.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(ordered)
    manifest = {
        "source": BASE_URL,
        "retrieved_utc": datetime.now(UTC).isoformat(),
        "station_lat_lon": [STATION_LAT, STATION_LON],
        "magnitude_min": 2.5,
        "distance_km": [30, 150],
        "start_inclusive": START.isoformat(),
        "end_exclusive": END.isoformat(),
        "protected_intervals": [[a.isoformat(), b.isoformat()] for a, b in PROTECTED],
        "queried_intervals": [[a.isoformat(), b.isoformat()] for a, b in chunks],
        "unique_usgs_ids": len(ordered),
        "skipped_rows": skipped,
        "deduplication": "USGS event ID only",
        "limitations": [
            "Metadata only; KKN recording and arrival coverage unverified.",
            "No NEMRC cross-check or final split assignment performed.",
            "Group C and Stage 5 flags indicate eligibility only; reserve distinct events before tuning.",
        ],
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Unique events: {len(ordered)}")
    print(f"Group C candidates: {sum(r['group_c_precheck'] for r in ordered)}")
    print(f"Stage 5 earthquake-control candidates: {sum(r['stage5_earthquake_control_precheck'] for r in ordered)}")
    print(f"Output: {run}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"Inventory failed: {exc}") from exc
