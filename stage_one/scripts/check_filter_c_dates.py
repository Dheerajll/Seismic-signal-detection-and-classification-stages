from datetime import timedelta

import numpy as np
from scipy.signal import welch
from obspy import read_inventory, UTCDateTime

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

blocks = load_blocks()

inv = read_inventory(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

windows = [
    ("2021-01-11T00:00:00Z",
     "../stage_zero/response/cal_block_1/kkn_20210111.mseed"),
    ("2021-08-09T00:00:00Z",
     "../stage_zero/response/cal_block_2/kkn_20210809.mseed"),
    ("2022-06-13T01:00:00Z",
     "../stage_zero/response/cal_block_8/kkn_20220613.mseed"),
    ("2024-07-08T00:00:00Z",
     "../stage_zero/response/cal_block_6/kkn_20240708.mseed"),
]

corners = [0.005, 0.02, 15, 20]

for timestamp, filepath in windows:
    start = utc(timestamp)
    end = start + timedelta(minutes=30)

    for channel in ["BHZ", "BHN", "BHE"]:
        channel_id = f"NK.KKN..{channel}"

        # Check response metadata for the full window.
        selected = inv.select(
            network="NK",
            station="KKN",
            location="",
            channel=channel,
            time=UTCDateTime(start),
        )

        matches = [
            ch for net in selected
            for sta in net
            for ch in sta
            if ch.end_date is None
            or ch.end_date >= UTCDateTime(end)
        ]

        if (
            len(matches) != 1
            or matches[0].response is None
            or matches[0].sample_rate != 50.0
        ):
            print(timestamp, channel, "CHECK: response metadata")
            continue

        raw = load_calibration_window(
            filepath=filepath,
            channel_id=channel_id,
            start=start,
            end=end,
            blocks=blocks,
            expected_rate=50.0,
        )

        corrected = raw.copy().remove_response(
            inventory=inv,
            output="VEL",
            pre_filt=corners,
            water_level=None,
            zero_mean=True,
            taper=True,
            taper_fraction=0.05,
        )

        finite = bool(np.isfinite(corrected.data).all())

        timing = (
            corrected.stats.npts == raw.stats.npts
            and corrected.stats.starttime == raw.stats.starttime
            and corrected.stats.endtime == raw.stats.endtime
            and corrected.stats.sampling_rate == raw.stats.sampling_rate
        )

        if not finite or not timing:
            raise ValueError(f"Correction check failed: {channel_id}")

        fs = raw.stats.sampling_rate
        edge = int(120 * fs)

        f, raw_psd = welch(
            raw.data[edge:-edge].astype(float),
            fs=fs,
            nperseg=20000,
            noverlap=10000,
        )

        _, corrected_psd = welch(
            corrected.data[edge:-edge],
            fs=fs,
            nperseg=20000,
            noverlap=10000,
        )

        response = inv.get_response(
            channel_id, raw.stats.starttime
        )

        def power_ratio(low, high, taper=False):
            mask = (f >= low) & (f < high)
            freq = f[mask]

            h = response.get_evalresp_response_for_frequencies(
                freq, output="VEL"
            )

            weight = np.ones_like(freq)

            if taper:
                weight = 0.5 * (
                    1 + np.cos(np.pi * (freq - low) / (high - low))
                )

            expected = np.sum(
                raw_psd[mask] / np.abs(h)**2 * weight**2
            )

            measured = np.sum(corrected_psd[mask])

            return measured / expected if expected > 0 else np.nan

        common_ratio = power_ratio(0.05, 4)
        upper_ratio = power_ratio(15, 20, taper=True)

        print(
            f"{timestamp} | {channel} | "
            f"samples={corrected.stats.npts} | "
            f"finite={finite} | timing={timing} | "
            f"common={common_ratio:.4f} | "
            f"upper={upper_ratio:.4f}"
        )