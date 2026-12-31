from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import csv
import time

BASE_URL = "https://service.earthscope.org/fdsnws/dataselect/1/query"
PROBES = ["2024-02-15T00:00:00"]

run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
out_dir = Path("response") / f"coverage_probe_{run_id}"
out_dir.mkdir(parents=True)
csv_path = out_dir / "coverage_summary.csv"

rows = []
for start_text in PROBES:
    start = datetime.fromisoformat(start_text).replace(tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    params = {
        "net": "NK",
        "sta": "KKN",
        "loc": "",
        "cha": "BH?",
        "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "format": "miniseed",
    }
    url = f"{BASE_URL}?{urlencode(params)}"
    request = Request(url, headers={"User-Agent": "SlopeCollapseStageZeroCoverageProbe/1.0"})

    status, payload, error = "ERROR", b"", ""
    try:
        with urlopen(request, timeout=45) as response:
            status = str(response.status)
            payload = response.read()
    except HTTPError as exc:
        status = str(exc.code)
        error = str(exc.reason)
    except (URLError, TimeoutError) as exc:
        error = str(exc)

    saved_file = ""
    if status == "200" and payload:
        saved_file = f"kkn_probe_{start.strftime('%Y%m%dT%H%M%S')}.mseed"
        (out_dir / saved_file).write_bytes(payload)

    rows.append({
        "start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "end_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "http_status": status,
        "bytes": len(payload),
        "data_returned": bool(payload),
        "saved_file": saved_file,
        "error": error,
    })
    print(f"{start_text} | HTTP {status} | {len(payload)} bytes | data={bool(payload)}")
    time.sleep(1)

with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

hits = sum(row["data_returned"] for row in rows)
print(f"Probe points with data: {hits}/{len(rows)}")
print(f"Summary: {csv_path}")
print(f"Waveforms and summary folder: {out_dir}")