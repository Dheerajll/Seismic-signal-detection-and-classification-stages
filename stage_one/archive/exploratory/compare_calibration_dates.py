from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy.signal import welch
from obspy import read_inventory, UTCDateTime

from test_time_protection import load_blocks
from guarded_waveform_loader import load_calibration_window

blocks = load_blocks()
root = Path("../stage_zero/response")

inv = read_inventory(root / "kkn_all_response_epochs.xml")

dates = sorted(
    start for role, start, end in blocks
    if role == "calibration"
)

for day in dates:
    matches = sorted(
        root.glob(f"cal_block_*/kkn_{day:%Y%m%d}.mseed")
    )

    if len(matches) != 1:
        print(day.date(), "SKIP: missing or ambiguous file")
        continue

    for hour in [0, 1]:
        start = day + timedelta(hours=hour)
        end = start + timedelta(minutes=30)

        # Check response coverage for the entire window.
        selected = inv.select(
            network="NK", station="KKN",
            location="", channel="BHZ",
            time=UTCDateTime(start),
        )

        channels = [
            ch for net in selected
            for sta in net
            for ch in sta
            if ch.end_date is None or ch.end_date >= UTCDateTime(end)
        ]

        if (len(channels) != 1
                or channels[0].response is None
                or channels[0].sample_rate != 50.0):
            print(start, "SKIP: response metadata")
            continue

        try:
            trace = load_calibration_window(
                filepath=matches[0],
                channel_id="NK.KKN..BHZ",
                start=start,
                end=end,
                blocks=blocks,
                expected_rate=50.0,
            )
        except (ValueError, OSError) as exc:
            print(start, "SKIP:", exc)
            continue

        f, psd = welch(
            trace.data.astype(float),
            fs=50,
            nperseg=20000,
            noverlap=10000,
        )

        df = f[1] - f[0]
        p1 = np.sum(psd[(f >= 10) & (f < 15)]) * df
        p2 = np.sum(psd[(f >= 15) & (f < 20)]) * df

        print(
            f"{start:%Y-%m-%d %H:%M} | "
            f"10–15={p1:.3f} | 15–20={p2:.3f} counts²"
        )