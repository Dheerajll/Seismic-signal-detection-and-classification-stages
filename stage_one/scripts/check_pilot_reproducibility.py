import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
from obspy import read, read_inventory

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

base = Path("outputs/pilot_readback")
stem = "kkn_20201207_bhz_filter_c"

manifest = json.loads((base / f"{stem}.json").read_text())
response_file = Path(manifest["response_file"])

response_hash = hashlib.sha256(
    response_file.read_bytes()
).hexdigest()

if response_hash != manifest["response_sha256"]:
    raise ValueError("Response XML has changed")

if manifest["pre_filt_hz"] != [0.005, 0.02, 15, 20]:
    raise ValueError("Unexpected filter settings")

blocks = load_blocks()
start = utc("2020-12-07T00:00:00Z")

raw = load_calibration_window(
    filepath=Path(
        "../stage_zero/response/cal_block_7/kkn_20201207.mseed"
    ),
    channel_id="NK.KKN..BHZ",
    start=start,
    end=start + timedelta(minutes=30),
    blocks=blocks,
)

regenerated = raw.copy().remove_response(
    inventory=read_inventory(response_file),
    output="VEL",
    pre_filt=[0.005, 0.02, 15, 20],
    water_level=None,
    zero_mean=True,
    taper=True,
    taper_fraction=0.05,
)

stream = read(str(base / f"{stem}.mseed"))

if len(stream) != 1:
    raise ValueError("Expected one saved trace")

saved = stream[0]

same_timing = (
    saved.stats.starttime.ns == regenerated.stats.starttime.ns
    and saved.stats.endtime.ns == regenerated.stats.endtime.ns
    and saved.stats.sampling_rate == regenerated.stats.sampling_rate
    and saved.stats.npts == regenerated.stats.npts
)

exact_values = np.array_equal(saved.data, regenerated.data)

print("Response hash matches:", True)
print("Timing and sample count match:", same_timing)
print("Exact sample values match:", exact_values)

if same_timing:
    print(
        "Maximum absolute difference:",
        f"{np.max(np.abs(saved.data - regenerated.data)):.3e}",
        "m/s",
    )