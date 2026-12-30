import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
from obspy import read_inventory, UTCDateTime

# Reuse Stage 1 protection and correction inputs.
sys.path.insert(0, str(Path("../stage_one/scripts").resolve()))

from stage_one.scripts.test_time_protection import utc, load_blocks, check_window
from stage_one.scripts.guarded_waveform_loader import load_calibration_window

# Reuse the Stage 2 detector calculations.
from stage_two.archive.benchmark_synthetic_detectors import (
    FS, NSTA, NLTA, bandpass, detector_ratios
)

WINDOWS = [
    ("dry", "2021-01-11T00:00:00Z",
     "../stage_zero/response/cal_block_1/kkn_20210111.mseed"),

    ("monsoon", "2021-08-09T00:00:00Z",
     "../stage_zero/response/cal_block_2/kkn_20210809.mseed"),
]

CHANNELS = ("BHZ", "BHN", "BHE")
CORNERS = [0.005, 0.02, 15, 20]

EDGE_SECONDS = 480
WARMUP_SECONDS = 40
REFERENCE_SECONDS = 120

# Synthetic thresholds for initial diagnostics only.
THRESHOLDS = {"A": 2.20, "B": 2.60, "C": 3.10}


def load_corrected(filepath, start, end, blocks, inv):
    # Check the requested interval before calling the loader.
    check_window(start, end, "calibrate", blocks)

    components = []

    for channel in CHANNELS:
        channel_id = f"NK.KKN..{channel}"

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
            or matches[0].sample_rate != FS
        ):
            raise ValueError(f"Response metadata failed: {channel_id}")

        raw = load_calibration_window(
            filepath=filepath,
            channel_id=channel_id,
            start=start,
            end=end,
            blocks=blocks,
            expected_rate=FS,
        )

        expected_n = int((end - start).total_seconds() * FS)

        if (
            raw.stats.npts != expected_n
            or raw.stats.starttime != UTCDateTime(start)
            or raw.stats.sampling_rate != FS
            or np.ma.is_masked(raw.data)
        ):
            raise ValueError(f"Raw timing or gap check failed: {channel_id}")

        corrected = raw.copy().remove_response(
            inventory=inv,
            output="VEL",
            pre_filt=CORNERS,
            water_level=None,
            zero_mean=True,
            taper=True,
            taper_fraction=0.05,
        )

        if (
            not np.isfinite(corrected.data).all()
            or corrected.stats.npts != raw.stats.npts
            or corrected.stats.starttime != raw.stats.starttime
            or corrected.stats.endtime != raw.stats.endtime
        ):
            raise ValueError(f"Correction check failed: {channel_id}")

        components.append(corrected.data.astype(float))

    return np.column_stack(components)


def summarize_triggers(ratio, on):
    off = 1 + 0.35 * (on - 1)
    score_start = (WARMUP_SECONDS + REFERENCE_SECONDS) * FS

    active = False
    starts = 0
    active_samples = 0

    for i, value in enumerate(ratio):
        if not np.isfinite(value):
            active = False
            continue

        if not active and value >= on:
            active = True
            if i >= score_start:
                starts += 1

        elif active and value < off:
            active = False

        if i >= score_start and active:
            active_samples += 1

    usable_seconds = (len(ratio) - score_start) / FS
    active_seconds = active_samples / FS

    return {
        "starts": starts,
        "per_min": starts / (usable_seconds / 60),
        "active_pct": 100 * active_seconds / usable_seconds,
        "usable_s": usable_seconds,
    }


def main():
    blocks = load_blocks()
    inv = read_inventory(
        "../stage_zero/response/kkn_all_response_epochs.xml"
    )

    noise_power = None

    for season, timestamp, filepath in WINDOWS:
        start = utc(timestamp)
        end = start + timedelta(minutes=30)

        corrected = load_corrected(
            filepath, start, end, blocks, inv
        )

        edge = EDGE_SECONDS * FS
        interior = corrected[edge:-edge]

        if not np.isfinite(interior).all():
            raise ValueError("Invalid interior samples")

        # Use the first dry-window reference segment for B.
        # The scoring interval starts after this segment.
        if noise_power is None:
            x = bandpass(interior, 1, 8)
            a = WARMUP_SECONDS * FS
            b = a + REFERENCE_SECONDS * FS
            noise_power = np.mean(x[a:b] ** 2, axis=0) #type:ignore

            if np.any(noise_power <= 0):
                raise ValueError("Invalid reference power")

            print("B reference power:", noise_power)

        ratios = detector_ratios(interior, noise_power)

        score_start = (
            EDGE_SECONDS + WARMUP_SECONDS + REFERENCE_SECONDS
        )
        score_end = 1800 - EDGE_SECONDS

        print(f"\n{season.upper()} | {timestamp}")
        print(
            f"Scoring interval: +{score_start} to "
            f"+{score_end} s from window start"
        )

        for method in ("A", "B", "C"):
            stats = summarize_triggers(
                ratios[method], THRESHOLDS[method]
            )

            print(
                f"{method}: "
                f"starts={stats['starts']} "
                f"rate={stats['per_min']:.3f}/min "
                f"active={stats['active_pct']:.1f}% "
                f"usable={stats['usable_s']:.0f}s"
            )


if __name__ == "__main__":
    main()