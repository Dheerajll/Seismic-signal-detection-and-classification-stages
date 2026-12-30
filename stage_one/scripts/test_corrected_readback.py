import hashlib
import json
import platform
from datetime import timedelta
from pathlib import Path

import numpy as np
import obspy
from obspy import read, read_inventory, UTCDateTime

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

source = Path("../stage_zero/response/cal_block_7/kkn_20201207.mseed")
response_file = Path(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

out_dir = Path("outputs/pilot_readback")
out = out_dir / "kkn_20201207_bhz_filter_c.mseed"
sidecar = out_dir / "kkn_20201207_bhz_filter_c.json"

if out.exists() or sidecar.exists():
    raise FileExistsError("Pilot output already exists; inspect it first")

start = utc("2020-12-07T00:00:00Z")
end = start + timedelta(minutes=30)
blocks = load_blocks()
inv = read_inventory(response_file)

raw = load_calibration_window(
    filepath=source,
    channel_id="NK.KKN..BHZ",
    start=start,
    end=end,
    blocks=blocks,
)

corrected = raw.copy().remove_response(
    inventory=inv,
    output="VEL",
    pre_filt=[0.005, 0.02, 15, 20],
    water_level=None,
    zero_mean=True,
    taper=True,
    taper_fraction=0.05,
)

if not np.isfinite(corrected.data).all():
    raise ValueError("Corrected data contain non-finite values")

out_dir.mkdir(parents=True, exist_ok=True)

# Exclusive creation prevents overwriting an existing file.
with out.open("xb") as f:
    corrected.write(f, format="MSEED", encoding="FLOAT64")

restored = read(str(out), format="MSEED")

if len(restored) != 1:
    raise ValueError("Expected exactly one trace on read-back")

trace = restored[0]

checks = {
    "channel": trace.id == corrected.id,
    "start": trace.stats.starttime.ns == corrected.stats.starttime.ns,
    "end": trace.stats.endtime.ns == corrected.stats.endtime.ns,
    "rate": trace.stats.sampling_rate == corrected.stats.sampling_rate,
    "samples": trace.stats.npts == corrected.stats.npts,
    "float64": trace.data.dtype == np.dtype("float64"),
    "exact_values": bool(np.array_equal(trace.data, corrected.data)),
}

manifest = {
    "status": "pilot",
    "decision": "D-015",
    "source": str(source),
    "channel": corrected.id,
    "start_utc": str(UTCDateTime(start)),
    "end_utc_exclusive": str(UTCDateTime(end)),
    "units": "m/s",
    "response_file": str(response_file),
    "response_sha256": hashlib.sha256(
        response_file.read_bytes()
    ).hexdigest(),
    "filter": "C",
    "pre_filt_hz": [0.005, 0.02, 15, 20],
    "water_level": None,
    "zero_mean": True,
    "taper": True,
    "taper_fraction": 0.05,
    "encoding": "FLOAT64",
    "sample_rate_hz": corrected.stats.sampling_rate,
    "npts": corrected.stats.npts,
    "obspy_version": obspy.__version__,
    "numpy_version": np.__version__,
    "python_version": platform.python_version(),
    "readback_checks": checks,
}

with sidecar.open("x") as f:
    json.dump(manifest, f, indent=2)

print("MiniSEED:", out)
print("Provenance:", sidecar)
print("Samples:", trace.stats.npts)
print("Sample rate:", trace.stats.sampling_rate)
print("Read-back checks:", checks)

if not all(checks.values()):
    raise ValueError("Read-back verification failed")