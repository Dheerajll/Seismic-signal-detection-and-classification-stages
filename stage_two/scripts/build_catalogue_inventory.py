import csv
import json
import math
import urllib.parse
import urllib.request

blocks = [
    ("2020-07-06", "2020-07-20", "monsoon"),
    ("2021-08-09", "2021-08-23", "monsoon"),
    ("2022-06-13", "2022-06-27", "monsoon"),
    ("2024-07-08", "2024-07-22", "monsoon"),
    ("2020-12-07", "2020-12-21", "dry"),
    ("2021-01-11", "2021-01-25", "dry"),
    ("2022-02-07", "2022-02-21", "dry"),
    ("2022-12-05", "2022-12-19", "dry"),
    ("2022-10-10", "2022-10-24", "transition"),
]

rows = {}
base = "https://earthquake.usgs.gov/fdsnws/event/1/query"

for start, end, season in blocks:
    params = {
        "format": "geojson",
        "starttime": start,
        "endtime": end,
        "latitude": 27.800,
        "longitude": 85.279,
        "minradiuskm": 30,
        "maxradiuskm": 150,
        "minmagnitude": 4.0,
        "eventtype": "earthquake",
    }
    url = base + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=60) as response:
        data = json.load(response)

    for event in data["features"]:
        p = event["properties"]
        rows[event["id"]] = {
            "event_id": event["id"],
            "origin_ms_utc": p["time"],
            "magnitude": p["mag"],
            "magnitude_type": p.get("magType"),
            "latitude": event["geometry"]["coordinates"][1],
            "longitude": event["geometry"]["coordinates"][0],
            "season": season,
            "block_start": start,
            "url": p.get("url"),
        }
    print(start, len(data["features"]), "catalogue events")

if rows:
    with open("stage2_catalogue_inventory.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
        writer.writeheader()
        writer.writerows(rows.values())

print("Unique events:", len(rows))