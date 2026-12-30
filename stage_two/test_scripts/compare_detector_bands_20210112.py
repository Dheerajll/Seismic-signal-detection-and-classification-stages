"""Compare 0.5–4 Hz and 0.5–8 Hz detector bands on 2021-01-12 injections.

Run from the stage_two directory:
    python3 test_scripts/compare_detector_bands_20210112.py

The current ON/OFF thresholds are held fixed. This diagnoses band effects;
it does not retune thresholds or select a winner.
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import gc
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


DAY_START_UTC = "2021-01-12T00:00:00Z"
SNR_VALUES_DB = (0.0, 6.0)
METHODS = ("A", "B", "C")
MERGE_GAP_S = 60.0
SCORE_START_S = 120.0
SNR_BIN_S = 20.0

SETTINGS = {
    "A": {
        "sta_s": 3.5, "lta_s": 65.0, "on": 2.990, "off": 0.48859,
    },
    "B": {
        "sta_s": 4.5, "lta_s": 50.0, "on": 2.530, "off": 0.66334,
    },
    "C": {
        "sta_s": 2.5, "lta_s": 50.0, "on": 4.485, "off": 0.63929,
    },
}

BAND_TESTS = {
    "0.5-4_Hz": {
        "low_hz": 0.5,
        "high_hz": 4.0,
        "C_bands": ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0)),
    },
    "0.5-8_Hz": {
        "low_hz": 0.5,
        "high_hz": 8.0,
        "C_bands": ((0.5, 1.5), (1.5, 4.0), (4.0, 8.0)),
    },
}

OUTPUT_ROOT = (
    STAGE_TWO / "outputs" / "detector_tests" / "injection_recovery"
    / "20210112_detector_band_comparison"
)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_config(method, band_name, fs):
    band = BAND_TESTS[band_name]
    values = SETTINGS[method]
    return injection.detector.DetectorConfig(
        fs=fs,
        sta_s=values["sta_s"],
        lta_s=values["lta_s"],
        low_hz=band["low_hz"],
        high_hz=band["high_hz"],
        merge_gap_s=MERGE_GAP_S,
        bands=band["C_bands"] if method == "C" else (),
    )


def ratio_for(data, method, config, noise_power):
    detector = injection.detector

    if method in ("A", "B"):
        filtered = detector.filter_recording(
            data, config.low_hz, config.high_hz, config.fs
        )
        if method == "A":
            energy = detector.calculate_energy(filtered)
        else:
            energy = np.mean(
                filtered ** 2 / np.asarray(noise_power),
                axis=1,
            )
        ratio = detector.calculate_sta_lta(energy, config)

    elif method == "C":
        band_ratios = []
        for low, high in config.bands:
            filtered_band = detector.filter_recording(
                data, low, high, config.fs
            )
            energy = detector.calculate_energy(filtered_band)
            band_ratios.append(
                detector.calculate_sta_lta(energy, config)
            )
        ratio = np.max(np.stack(band_ratios), axis=0)

    else:
        raise ValueError(method)

    raw = detector.find_triggers(
        ratio, SETTINGS[method]["on"], SETTINGS[method]["off"]
    )
    merged = detector.merge_triggers(raw, config)

    first_scored_sample = round(SCORE_START_S * config.fs)
    merged = [
        (start, end)
        for start, end in merged
        if start >= first_scored_sample
    ]
    return ratio, raw, merged


def union_covered_seconds(intervals, start, end, fs):
    clipped = []
    for first, last in intervals:
        left, right = max(first, start), min(last, end)
        if right > left:
            clipped.append((left, right))

    clipped.sort()
    total = 0
    current_start = current_end = None

    for first, last in clipped:
        if current_start is None:
            current_start, current_end = first, last
        elif first <= current_end:
            current_end = max(current_end, last)
        else:
            total += current_end - current_start
            current_start, current_end = first, last

    if current_start is not None:
        total += current_end - current_start
    return total / fs


def candidate_activity(intervals, score_start, score_end, fs):
    clipped = [
        (max(a, score_start), min(b, score_end))
        for a, b in intervals
        if b > score_start and a < score_end
    ]
    seconds = union_covered_seconds(clipped, score_start, score_end, fs)
    return seconds, 100.0 * seconds / ((score_end - score_start) / fs)


def rms_three_component(values):
    return float(np.sqrt(np.mean(np.sum(values ** 2, axis=1))))


def local_snr_db(signal, background):
    signal_rms = rms_three_component(signal)
    background_rms = rms_three_component(background)
    if signal_rms <= 0 or background_rms <= 0:
        return ""
    return 20.0 * np.log10(signal_rms / background_rms)


def event_plot_page(pdf, trial, snr_db, fs, plot_data):
    event_start = round(float(trial["arrival_s"]) * fs)
    event_end = event_start + round(float(trial["event_duration_s"]) * fs)
    left = max(0, event_start - round(30 * fs))
    right = event_end + round(40 * fs)

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    fig.suptitle(
        f"{trial['recording_id']} | {trial['event_type']} | "
        f"target SNR {snr_db:g} dB | "
        f"label duration {trial['event_duration_s']:.1f} s",
        fontsize=13,
    )

    x = (np.arange(left, right) - event_start) / fs

    for ax, method in zip(axes, METHODS):
        for band_name, color in (
            ("0.5-4_Hz", "#2455a4"),
            ("0.5-8_Hz", "#d97900"),
        ):
            item = plot_data[(method, band_name)]
            ratio = item["ratio"][left:right]
            ax.plot(
                x, ratio, color=color, linewidth=0.7,
                label=f"{band_name} ratio",
            )

            for first, last in item["merged"]:
                if last <= left or first >= right:
                    continue
                ax.axvspan(
                    (max(first, left) - event_start) / fs,
                    (min(last, right) - event_start) / fs,
                    color=color, alpha=0.10,
                )

        values = SETTINGS[method]
        ax.axhline(values["on"], color="red", linestyle="--",
                   linewidth=0.8, label="fixed ON")
        ax.axhline(values["off"], color="black", linestyle=":",
                   linewidth=0.9, label="fixed OFF")
        ax.axvline(0, color="green", linestyle="--", linewidth=0.9)
        ax.axvline(
            float(trial["event_duration_s"]),
            color="green", linestyle="--", linewidth=0.9,
        )
        ax.axvspan(
            0, float(trial["event_duration_s"]),
            color="green", alpha=0.05,
        )
        ax.set_ylabel(f"Method {method}\nSTA/LTA")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", ncol=4, fontsize=7)

    axes[-1].set_xlabel("Seconds from labeled event start")
    axes[0].set_title(
        "Blue = 0.5–4 Hz; orange = 0.5–8 Hz; "
        "shading = merged candidates; green = labeled event"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    templates = injection.load_templates()
    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    blocks = prep.load_blocks()
    prepared = prep.prepare_recording(
        day_start_utc=DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=injection.PADDING_S,
    )
    fs = prepared.sampling_rate_hz
    schedule = injection.build_schedule(templates, len(prepared.data), fs)

    noise_reference = prepared.data[round(20 * fs):round(120 * fs)]
    score_start = round(SCORE_START_S * fs)
    score_end = len(prepared.data)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    event_rows = []
    snr_bin_rows = []
    pdf_path = output_dir / "band_comparison_event_plots.pdf"

    with PdfPages(pdf_path) as pdf:
        for snr_db in SNR_VALUES_DB:
            injected, trials = injection.make_injected_day(
                prepared.data, schedule, snr_db, fs
            )

            for trial in trials:
                event_start = round(float(trial["arrival_s"]) * fs)
                event_end = event_start + round(
                    float(trial["event_duration_s"]) * fs
                )
                plot_data = {}

                for method in METHODS:
                    for band_name in BAND_TESTS:
                        config = make_config(method, band_name, fs)

                        noise_power = injection.detector.estimate_noise_power(
                            noise_reference, config
                        )
                        baseline_ratio, _, baseline_merged = ratio_for(
                            prepared.data, method, config, noise_power
                        )
                        injected_ratio, _, injected_merged = ratio_for(
                            injected, method, config, noise_power
                        )

                        base_seconds, base_active_pct = candidate_activity(
                            baseline_merged, score_start, score_end, fs
                        )
                        inj_seconds, inj_active_pct = candidate_activity(
                            injected_merged, score_start, score_end, fs
                        )
                        covered_s = union_covered_seconds(
                            injected_merged, event_start, event_end, fs
                        )
                        raw_intervals = injection.detector.find_triggers(
                            injected_ratio,
                            SETTINGS[method]["on"],
                            SETTINGS[method]["off"],
                        )
                        raw_s = union_covered_seconds(
                            raw_intervals, event_start, event_end, fs
                        )
                        duration_s = float(trial["event_duration_s"])

                        overlaps = [
                            (a, b) for a, b in injected_merged
                            if a < event_end and b > event_start
                        ]
                        first_error = ""
                        last_error = ""
                        if overlaps:
                            first_error = (
                                (min(a for a, _ in overlaps) - event_start) / fs
                            )
                            last_error = (
                                (max(b for _, b in overlaps) - event_end) / fs
                            )

                        event_rows.append({
                            "target_snr_db": snr_db,
                            "recording_id": trial["recording_id"],
                            "event_type": trial["event_type"],
                            "method": method,
                            "band_test": band_name,
                            "sta_s": SETTINGS[method]["sta_s"],
                            "lta_s": SETTINGS[method]["lta_s"],
                            "on": SETTINGS[method]["on"],
                            "off": SETTINGS[method]["off"],
                            "merge_gap_s": MERGE_GAP_S,
                            "label_duration_s": duration_s,
                            "premerge_coverage_pct":
                                100.0 * raw_s / duration_s,
                            "merged_coverage_pct":
                                100.0 * covered_s / duration_s,
                            "first_candidate_start_error_s": first_error,
                            "last_candidate_end_error_s": last_error,
                            "baseline_candidate_count":
                                len(baseline_merged),
                            "baseline_candidates_per_hour":
                                len(baseline_merged) /
                                ((score_end - score_start) / fs / 3600.0),
                            "baseline_candidate_active_pct": base_active_pct,
                            "injected_candidate_count":
                                len(injected_merged),
                            "injected_candidate_active_pct": inj_active_pct,
                        })

                        plot_data[(method, band_name)] = {
                            "ratio": injected_ratio,
                            "merged": injected_merged,
                        }

                        # Compute added-signal SNR against the matching
                        # baseline time bin, so the tail is visible separately.
                        band = BAND_TESTS[band_name]
                        added = injected - prepared.data
                        added_filtered = injection.detector.filter_recording(
                            added, band["low_hz"], band["high_hz"], fs
                        )
                        base_filtered = injection.detector.filter_recording(
                            prepared.data, band["low_hz"], band["high_hz"], fs
                        )

                        bin_samples = round(SNR_BIN_S * fs)
                        for first in range(event_start, event_end, bin_samples):
                            last = min(event_end, first + bin_samples)
                            snr_value = local_snr_db(
                                added_filtered[first:last],
                                base_filtered[first:last],
                            )
                            snr_bin_rows.append({
                                "target_snr_db": snr_db,
                                "recording_id": trial["recording_id"],
                                "event_type": trial["event_type"],
                                "method": method,
                                "band_test": band_name,
                                "bin_start_s_from_event": (first-event_start)/fs,
                                "bin_end_s_from_event": (last-event_start)/fs,
                                "signal_vs_background_snr_db": snr_value,
                            })

                        del baseline_ratio, injected_ratio
                        del added, added_filtered, base_filtered
                        gc.collect()

                event_plot_page(pdf, trial, snr_db, fs, plot_data)
                del plot_data
                gc.collect()

            del injected
            gc.collect()

    event_csv = output_dir / "band_comparison_event_metrics.csv"
    snr_csv = output_dir / "band_comparison_snr_by_time_bin.csv"
    write_csv(event_csv, event_rows)
    write_csv(snr_csv, snr_bin_rows)

    print(f"output_dir={output_dir}")
    print(f"event_metrics_csv={event_csv}")
    print(f"tail_snr_bins_csv={snr_csv}")
    print(f"event_plots_pdf={pdf_path}")
    print(f"event_rows={len(event_rows)}")
    print(f"snr_bin_rows={len(snr_bin_rows)}")
    print(
        "Reminder: thresholds are fixed from the 0.5-4 Hz settings. "
        "Compare baseline candidate activity before drawing conclusions."
    )


if __name__ == "__main__":
    main()