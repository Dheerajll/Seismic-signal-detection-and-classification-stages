from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
from io import BytesIO
from obspy import read, UTCDateTime
import hashlib
import json
import tempfile

out = Path(tempfile.mkdtemp(prefix="report_only_block_", dir="response"))
base = datetime(2023, 3, 13, tzinfo=timezone.utc)

for i in range(14):
    day = base + timedelta(days=i)
    end = day + timedelta(days=1)
    query = urlencode({
        "net": "NK", "sta": "KKN", "loc": "--", "cha": "BH?",
        "starttime": day.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "format": "miniseed"
    })
    url = "https://service.earthscope.org/fdsnws/dataselect/1/query?" + query
    row = {"date": day.date().isoformat(), "url": url}

    try:
        with urlopen(url, timeout=90) as response:
            row["http_status"] = response.status
            data = response.read()

        row["bytes"] = len(data)
        if not data:
            raise ValueError("No waveform data returned")

        path = out / f"kkn_{day:%Y%m%d}.mseed"
        path.write_bytes(data)
        row["file"] = str(path)
        row["sha256"] = hashlib.sha256(data).hexdigest()

        stream = read(BytesIO(data))
        start = UTCDateTime(day)
        stop = UTCDateTime(end)
        checks = {}

        for channel in ("BHE", "BHN", "BHZ"):
            traces = stream.select(
                network="NK", station="KKN", location="", channel=channel
            ).copy().trim(start, stop - 0.02, nearest_sample=False)

            rates = sorted({t.stats.sampling_rate for t in traces})
            n = sum(t.stats.npts for t in traces)
            gaps = len(traces.get_gaps())
            aligned = bool(traces) and (
                abs(traces[0].stats.starttime - start) < 0.0001
                and abs(max(t.stats.endtime for t in traces) - (stop - 0.02)) < 0.0001
            )
            checks[channel] = {
                "rates": rates, "samples": n,
                "gaps": gaps, "aligned": aligned,
                "pass": rates == [50.0] and n == 4320000
                        and gaps == 0 and aligned
            }

        row["channels"] = checks
        passed = all(c["pass"] for c in checks.values())
        row["pass"] = passed

    except Exception as exc:
        row["pass"] = False
        row["error"] = str(exc)

    with (out / "checks.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(row) + "\n")

    print(day.date(), "PASS" if row["pass"] else "CHECK",
          row.get("error", ""))

print("Results:", out)
