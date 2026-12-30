import argparse
import csv
from collections import defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from obspy import UTCDateTime, read

from candidate_detector import (
    DetectorConfig,
    THRESHOLDS,
    calculate_ratios,
    estimate_noise_power,
    merge_triggers,
)


METHODS = ("A", "B", "C")
STA_VALUES = (0.5, 1.0, 2.0)
LTA_VALUES = (10.0, 20.0, 30.0, 60.0)
THRESHOLD_SHIFTS = (-0.8, -0.4, 0.0, 0.4, 0.8)
MERGE_GAPS = (0.0, 2.0, 5.0)

BANDS = {
    (0.5, 4): ((0.5, 1.5), (1.5, 2.5), (2.5, 4)),
    (0.5, 8): ((0.5, 2), (2, 4), (4, 8)),
    (1, 5): ((1, 2), (2, 3.5), (3.5, 5)),
    (1, 8): ((1, 3), (3, 5), (5, 8)),
    (2, 8): ((2, 4), (4, 6), (6, 8)),
    (2, 12): ((2, 5), (5, 8), (8, 12)),
}

# Use the same scoring interval for every setting.
SCORE_START = 120.0
MATCH_LIMIT = 60.0
CHANNELS = ("BHZ", "BHN", "BHE")


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def read_recording(root, record):
    # Read the three channels in a fixed order.
    stream = read(str(root / record["waveform_path"]))
    start = UTCDateTime(record["start_time_utc"])

    components = []

    for channel in CHANNELS:
        traces = stream.select(channel=channel)

        if len(traces) != 1:
            raise ValueError(f"Invalid channel: {channel}")

        trace = traces[0]

        if (
            trace.stats.network != "XX"
            or trace.stats.station != "SKKN"
            or trace.stats.sampling_rate != 50
            or trace.stats.npts != 30000
            or abs(trace.stats.starttime - start) > 1e-6
            or np.ma.is_masked(trace.data)
            or not np.isfinite(trace.data).all()
        ):
            raise ValueError(f"Invalid recording: {record['recording_id']}")

        components.append(trace.data.astype(float))

    return np.column_stack(components)


def find_intervals(ratio, on, off):
    # Find trigger starts and ends using the ON/OFF rules.
    index = np.arange(len(ratio))
    valid = np.isfinite(ratio)

    last_on = np.maximum.accumulate(
        np.where(valid & (ratio >= on), index, -1)
    )

    last_off = np.maximum.accumulate(
        np.where(~valid | (ratio < off), index, -1)
    )

    active = last_on > last_off
    changes = np.diff(
        np.concatenate(([0], active.astype(int), [0]))
    )

    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)

    return list(zip(starts, ends))


def score_event(intervals, event, fs):
    # Match one candidate to the labelled event.
    arrival = float(event["arrival_s"])
    end = float(event["end_s"])
    uncertainty = float(event["arrival_unc_s"])

    earliest = max(SCORE_START, arrival - uncertainty)
    latest = min(end + uncertainty, arrival + MATCH_LIMIT)

    delays = [
        start / fs - arrival
        for start, _ in intervals
        if earliest <= start / fs <= latest
    ]

    return delays[0] if delays else None


def new_summary():
    return {
        "eq_n": 0,
        "eq_hits": 0,
        "sc_n": 0,
        "sc_hits": 0,
        "gradual_n": 0,
        "gradual_hits": 0,
        "weak_sc_n": 0,
        "weak_sc_hits": 0,
        "noise_starts": 0,
        "noise_hours": 0.0,
        "delays": [],
    }


def update_summary(summary, record, event, intervals, fs, npts):
    # Count noise triggers separately from event matches.
    if record["cls"] == "noise":
        summary["noise_starts"] += sum(
            start / fs >= SCORE_START
            for start, _ in intervals
        )
        summary["noise_hours"] += (
            npts / fs - SCORE_START
        ) / 3600
        return

    delay = score_event(intervals, event, fs)
    hit = delay is not None

    if record["cls"] == "earthquake":
        summary["eq_n"] += 1
        summary["eq_hits"] += int(hit)

    elif record["cls"] == "slope_collapse":
        summary["sc_n"] += 1
        summary["sc_hits"] += int(hit)

        if event["onset_style"] == "gradual":
            summary["gradual_n"] += 1
            summary["gradual_hits"] += int(hit)

        if float(event["achieved_snr_db"]) <= -5:
            summary["weak_sc_n"] += 1
            summary["weak_sc_hits"] += int(hit)

    if hit:
        summary["delays"].append(delay)


def run_screening(root):
    records = read_csv(root / "metadata" / "recordings.csv")

    events = {
        row["recording_id"]: row
        for row in read_csv(root / "metadata" / "events.csv")
    }

    results = defaultdict(new_summary)

    for record in records:
        data = read_recording(root, record)
        event = events.get(record["recording_id"])

        if record["cls"] != "noise" and event is None:
            raise ValueError("Missing event label")

        for sta, lta, freq in product(
            STA_VALUES, LTA_VALUES, BANDS
        ):
            low, high = freq

            config = DetectorConfig(
                fs=50,
                sta_s=sta,
                lta_s=lta,
                low_hz=low,
                high_hz=high,
                bands=BANDS[freq],
            )

            # Estimate B's background before any event arrives.
            reference = data[20 * 50:120 * 50]
            power = estimate_noise_power(reference, config)

            _, ratios = calculate_ratios(data, power, config)

            for method in METHODS:
                base_on, _ = THRESHOLDS[method]

                for shift in THRESHOLD_SHIFTS:
                    on = base_on + shift
                    off = 1 + 0.35 * (on - 1)

                    triggers = find_intervals(
                        ratios[method], on, off
                    )

                    for gap in MERGE_GAPS:
                        settings = replace(
                            config, merge_gap_s=gap
                        )

                        merged = merge_triggers(
                            triggers, settings
                        )

                        key = (
                            method, sta, lta, low, high,
                            round(on, 3), round(off, 3), gap
                        )

                        update_summary(
                            results[key], record, event,
                            merged, config.fs, len(data)
                        )

        print(f"Processed {record['recording_id']}")

    return results


def save_results(results, output):
    # Save one row per detector configuration.
    output.mkdir(parents=True, exist_ok=False)
    path = output / "screening_summary.csv"

    fields = [
        "method", "sta_s", "lta_s", "low_hz", "high_hz",
        "on", "off", "merge_gap_s",
        "eq_n", "eq_hits", "eq_recall",
        "sc_n", "sc_hits", "sc_recall",
        "gradual_n", "gradual_hits", "gradual_recall",
        "weak_sc_n", "weak_sc_hits", "weak_sc_recall",
        "noise_starts", "noise_hours", "noise_per_hour",
        "median_delay_s",
    ]

    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for key, summary in sorted(results.items()):
            method, sta, lta, low, high, on, off, gap = key

            delays = summary.pop("delays")

            row = dict(
                method=method, sta_s=sta, lta_s=lta,
                low_hz=low, high_hz=high,
                on=on, off=off, merge_gap_s=gap,
                **summary,
            )

            for group in ("eq", "sc", "gradual", "weak_sc"):
                count = row[f"{group}_n"]
                hits = row[f"{group}_hits"]
                row[f"{group}_recall"] = (
                    hits / count if count else ""
                )

            hours = row["noise_hours"]
            row["noise_per_hour"] = (
                row["noise_starts"] / hours if hours else ""
            )

            row["median_delay_s"] = (
                float(np.median(delays)) if delays else ""
            )

            writer.writerow(row)

    print(f"\nSaved {len(results)} configurations to {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    results = run_screening(args.data)
    save_results(results, args.out)


if __name__ == "__main__":
    main()
