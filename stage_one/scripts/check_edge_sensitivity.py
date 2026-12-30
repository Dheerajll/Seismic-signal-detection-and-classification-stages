from datetime import timedelta

import numpy as np
from obspy import read_inventory

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

blocks = load_blocks()

inv = read_inventory(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

windows = [
    (
        "2020-07-06T00:00:00Z",
        "../stage_zero/response/cal_block_5/kkn_20200706.mseed",
    ),
    (
        "2020-12-07T00:00:00Z",
        "../stage_zero/response/cal_block_7/kkn_20201207.mseed",
    ),
]

for timestamp, filepath in windows:
    start = utc(timestamp)

    long_raw = load_calibration_window(
        filepath=filepath,
        channel_id="NK.KKN..BHZ",
        start=start,
        end=start + timedelta(hours=2),
        blocks=blocks,
    )

    fs = long_raw.stats.sampling_rate

    short_raw = long_raw.copy()
    short_raw.data = long_raw.data[:int(1800 * fs)].copy()

    settings = {
        "inventory": inv,
        "output": "VEL",
        "pre_filt": [0.005, 0.02, 15, 20],
        "water_level": None,
        "zero_mean": True,
        "taper": True,
        "taper_fraction": 0.05,
    }

    long_corrected = long_raw.copy().remove_response(**settings)
    short_corrected = short_raw.copy().remove_response(**settings)

    # Compare identical samples, 480–1320 seconds into the window.
    a = int(480 * fs)
    b = int(1320 * fs)

    reference = long_corrected.data[a:b]
    comparison = short_corrected.data[a:b]

    difference = comparison - reference

    reference_rms = np.sqrt(np.mean(reference**2))
    difference_rms = np.sqrt(np.mean(difference**2))

    relative_difference = (
        100 * difference_rms / reference_rms
        if reference_rms > 0 else np.nan
    )

    print(
        f"{timestamp} | "
        f"reference RMS={reference_rms:.3e} m/s | "
        f"difference RMS={difference_rms:.3e} m/s | "
        f"relative difference={relative_difference:.2f}%"
    )