from datetime import timedelta

import numpy as np
from scipy.signal import welch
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

filters = {
    "A": [0.005, 0.02, 5, 10],
    "B": [0.005, 0.02, 10, 15],
    "C": [0.005, 0.02, 15, 20],
}

for timestamp, filepath in windows:
    start = utc(timestamp)
    end = start + timedelta(hours=2)

    raw = load_calibration_window(
        filepath=filepath,
        channel_id="NK.KKN..BHZ",
        start=start,
        end=end,
        blocks=blocks,
        expected_rate=50.0,
    )

    inv.get_response(raw.id, raw.stats.endtime)
    response = inv.get_response(raw.id, raw.stats.starttime)

    fs = raw.stats.sampling_rate

    # Exclude 480 seconds from each edge for PSD analysis.
    edge = int(480 * fs)

    for name, corners in filters.items():
        corrected = raw.copy().remove_response(
            inventory=inv,
            output="VEL",
            pre_filt=corners,
            water_level=None,
            zero_mean=True,
            taper=True,
            taper_fraction=0.05,
        )

        if not np.isfinite(corrected.data).all():
            raise ValueError("Non-finite corrected values")

        if (
            corrected.stats.npts != raw.stats.npts
            or corrected.stats.starttime != raw.stats.starttime
            or corrected.stats.sampling_rate != fs
        ):
            raise ValueError("Timing or sample count changed")

        for seconds in [800, 1600]:
            nseg = int(seconds * fs)

            f, raw_psd = welch(
                raw.data[edge:-edge].astype(float),
                fs=fs,
                nperseg=nseg,
                noverlap=nseg // 2,
            )

            _, corrected_psd = welch(
                corrected.data[edge:-edge],
                fs=fs,
                nperseg=nseg,
                noverlap=nseg // 2,
            )

            band = (f >= 0.01) & (f < 0.02)
            freq = f[band]

            weight = 0.5 * (
                1 - np.cos(np.pi * (freq - 0.005) / 0.015)
            )

            h = response.get_evalresp_response_for_frequencies(
                freq, output="VEL"
            )

            predicted = raw_psd[band] / np.abs(h)**2 * weight**2

            ratio = (
                np.sum(corrected_psd[band])
                / np.sum(predicted)
            )
            if name == "A" and seconds == 1600:
                low_band = (f >= 0.00625) & (f < 0.01)
                low_freq = f[low_band]

                low_weight = 0.5 * (
                    1 - np.cos(
                        np.pi * (low_freq - 0.005) / 0.015
                    )
                )

                low_h = response.get_evalresp_response_for_frequencies(
                    low_freq, output="VEL"
                )

                expected = np.sum(
                    raw_psd[low_band]
                    / np.abs(low_h)**2
                    * low_weight**2
                )

                if expected > 0:
                    low_ratio = np.sum(
                        corrected_psd[low_band]
                    ) / expected

                    print(
                        f"{timestamp} | lower taper "
                        f"ratio={low_ratio:.4f}"
                    )

            print(
                f"{timestamp} | {name} | "
                f"{seconds}s | ratio={ratio:.4f}"
            )
