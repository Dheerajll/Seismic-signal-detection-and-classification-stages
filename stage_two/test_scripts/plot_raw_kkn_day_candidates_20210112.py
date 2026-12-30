"""Plot current detector candidates over the real KKN day waveform.

Run from the stage_two directory:
    python3 test_scripts/plot_raw_kkn_day_candidates_20210112.py

The script reads the original day files through recording_preparation.py,
which applies the project’s instrument correction and day trimming. It does
not add synthetic signals.
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import candidate_detector as detector


DAY_START_UTC = "2021-01-12T00:00:00Z"

METHODS = {
    "A": {
        "sta_s": 3.5,
        "lta_s": 65.0,
        "on": 2.990,
        "off": 0.48859,
        "color": "#e68632",
    },
    "B": {
        "sta_s": 4.5,
        "lta_s": 50.0,
        "on": 2.530,
        "off": 0.66334,
        "color": "#9271b5",
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 50.0,
        "on": 4.485,
        "off": 0.63929,
        "color": "#4aa84f",
    },
}

LOW_HZ = 0.5
HIGH_HZ = 4.0
C_BANDS = ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0))
MERGE_GAP_S = 60.0
SCORE_START_S = 120.0
PLOT_BIN_SECONDS = 10.0

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "20210112_raw_day_candidate_review"
)


def write_candidate_csv(path, rows):
    fields = [
        "method",
        "candidate_number",
        "start_utc",
        "end_utc",
        "duration_s",
        "start_hour_utc",
        "end_hour_utc",
        "peak_amplitude_m_s",
        "snr_db",
        "ends_at_boundary",
    ]

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_config(method, fs):
    values = METHODS[method]
    return detector.DetectorConfig(
        fs=fs,
        sta_s=values["sta_s"],
        lta_s=values["lta_s"],
        low_hz=LOW_HZ,
        high_hz=HIGH_HZ,
        merge_gap_s=MERGE_GAP_S,
        # calculate_ratios() evaluates all methods, so always provide C bands.
        bands=C_BANDS,
    )


def min_max_envelope(values, fs, bin_seconds):
    """Keep each plot bin's minimum and maximum waveform value."""
    samples_per_bin = max(1, round(fs * bin_seconds))
    count = len(values) // samples_per_bin

    if count == 0:
        return np.array([]), np.array([]), np.array([])

    binned = values[:count * samples_per_bin].reshape(
        count, samples_per_bin
    )
    centers_s = (
        np.arange(count) * samples_per_bin + samples_per_bin / 2
    ) / fs

    return centers_s, binned.min(axis=1), binned.max(axis=1)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    blocks = prep.load_blocks()

    prepared = prep.prepare_recording(
        day_start_utc=DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=prep.PADDING_S,
    )

    data = prepared.data
    fs = prepared.sampling_rate_hz
    day_seconds = len(data) / fs
    scored_start_sample = round(SCORE_START_S * fs)
    scored_seconds = day_seconds - SCORE_START_S

    # Match the reference interval used in the injection tests.
    noise_reference = data[round(20 * fs):round(120 * fs)]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    intervals_by_method = {}
    summary_by_method = {}
    candidate_rows = []

    for method, values in METHODS.items():
        config = make_config(method, fs)
        noise_power = detector.estimate_noise_power(
            noise_reference, config
        )

        # This shared function computes ratios for A, B, and C.
        filtered, ratios = detector.calculate_ratios(
            data, noise_power, config
        )
        ratio = ratios[method]

        raw_intervals = detector.find_triggers(
            ratio,
            values["on"],
            values["off"],
        )
        merged_intervals = detector.merge_triggers(
            raw_intervals,
            config,
        )

        # Match recent tuning runs by excluding candidates that start in the
        # first two minutes of the day.
        merged_intervals = [
            (start, end)
            for start, end in merged_intervals
            if start >= scored_start_sample
        ]
        intervals_by_method[method] = merged_intervals

        catalogue = detector.make_catalogue(
            merged_intervals,
            filtered,
            prepared.start_utc.datetime,
            method,
            config,
        )

        total_candidate_seconds = sum(
            (end - start) / fs for start, end in merged_intervals
        )
        summary_by_method[method] = {
            "count": len(merged_intervals),
            "duration_s": total_candidate_seconds,
            "active_pct": (
                100.0 * total_candidate_seconds / scored_seconds
                if scored_seconds > 0 else 0.0
            ),
        }

        for candidate_number, row in enumerate(catalogue, start=1):
            start_sample, end_sample = merged_intervals[candidate_number - 1]

            candidate_rows.append({
                "method": method,
                "candidate_number": candidate_number,
                "start_utc": row["start_utc"],
                "end_utc": row["end_utc"],
                "duration_s": row["duration_s"],
                "start_hour_utc": start_sample / fs / 3600.0,
                "end_hour_utc": end_sample / fs / 3600.0,
                "peak_amplitude_m_s": row["peak_amplitude_m_s"],
                "snr_db": row["snr_db"],
                "ends_at_boundary": row["ends_at_boundary"],
            })

        del filtered, ratios, ratio, noise_power

    # Filter the real waveform with the same 0.5-4 Hz band used by the
    # detector, then make a compact min/max envelope for full-day plotting.
    filtered_waveform = detector.filter_recording(
        data,
        LOW_HZ,
        HIGH_HZ,
        fs,
    )

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(16, 11),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 0.65]},
    )

    for channel_index, channel in enumerate(prepared.channels):
        ax = axes[channel_index]
        centers_s, lows, highs = min_max_envelope(
            filtered_waveform[:, channel_index],
            fs,
            PLOT_BIN_SECONDS,
        )

        ax.fill_between(
            centers_s / 3600.0,
            lows,
            highs,
            color="black",
            linewidth=0,
            alpha=0.55,
        )
        ax.set_ylabel(f"{channel}\nvelocity")
        ax.grid(axis="x", alpha=0.2)

        # Show each method's candidate intervals over the waveform.
        for method in ("A", "B", "C"):
            color = METHODS[method]["color"]

            for start, end in intervals_by_method[method]:
                ax.axvspan(
                    start / fs / 3600.0,
                    end / fs / 3600.0,
                    color=color,
                    alpha=0.07,
                    linewidth=0,
                )

    # Bottom panel: candidate intervals in separate method lanes.
    candidate_ax = axes[3]

    for lane, method in enumerate(("A", "B", "C")):
        color = METHODS[method]["color"]

        for start, end in intervals_by_method[method]:
            candidate_ax.broken_barh(
                [
                    (
                        start / fs / 3600.0,
                        (end - start) / fs / 3600.0,
                    )
                ],
                (lane - 0.3, 0.6),
                facecolors=color,
                alpha=0.85,
            )

    candidate_ax.set_yticks([0, 1, 2], ["A", "B", "C"])
    candidate_ax.set_ylabel("Candidates")
    candidate_ax.grid(axis="x", alpha=0.2)

    axes[-1].set_xlim(0, 24)
    axes[-1].set_xticks(np.arange(0, 25, 1))
    axes[-1].set_xlabel("Hours from 2021-01-12 00:00 UTC")

    legend_handles = [
        plt.Line2D(
            [0], [0],
            color=METHODS[method]["color"],
            linewidth=7,
            label=f"Method {method}",
        )
        for method in ("A", "B", "C")
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        ncol=3,
        title="Candidate intervals",
    )

    fig.suptitle(
        "Real KKN recording, no synthetic injections\n"
        "0.5–4 Hz filtered waveform; candidates use a 60 s merge gap",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    plot_path = output_dir / "raw_kkn_day_candidates_with_waveform.png"
    fig.savefig(plot_path, dpi=160)
    plt.show()

    candidate_csv = output_dir / "raw_kkn_day_candidates.csv"
    write_candidate_csv(candidate_csv, candidate_rows)

    print(f"output_dir={output_dir}")
    print(f"candidate_plot={plot_path}")
    print(f"candidate_csv={candidate_csv}")

    for method in ("A", "B", "C"):
        summary = summary_by_method[method]
        print(
            f"{method}: candidates={summary['count']}, "
            f"sum_duration_h={summary['duration_s'] / 3600:.2f}, "
            f"active_pct={summary['active_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()