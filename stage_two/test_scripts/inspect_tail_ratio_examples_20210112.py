"""Inspect representative event tails against current 0.5-4 Hz ratios.

Run from the stage_two directory:
    python3 test_scripts/inspect_tail_ratio_examples_20210112.py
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
MERGE_GAP_S = 60.0
SCORE_START_S = 120.0
SNR_BIN_S = 20.0
TAIL_REVIEW_S = 30.0
PLOT_BEFORE_S = 20.0
PLOT_AFTER_S = 40.0

# Used to choose low, median, and high coverage examples.
SOURCE_METRICS_CSV = (
    STAGE_TWO / "outputs" / "detector_tests" / "injection_recovery"
    / "20210112_detector_band_comparison" / "20261230T140224Z"
    / "band_comparison_event_metrics.csv"
)

SETTINGS = {
    "A": {
        "sta_s": 3.5, "lta_s": 65.0,
        "on": 2.990, "off": 0.48859,
    },
    "B": {
        "sta_s": 4.5, "lta_s": 50.0,
        "on": 2.530, "off": 0.66334,
    },
    "C": {
        "sta_s": 2.5, "lta_s": 50.0,
        "on": 4.485, "off": 0.63929,
    },
}

OUTPUT_ROOT = (
    STAGE_TWO / "outputs" / "detector_tests" / "injection_recovery"
    / "20210112_tail_ratio_review"
)


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def choose_examples():
    rows = read_rows(SOURCE_METRICS_CSV)
    narrow = [
        row for row in rows
        if row["band_test"] == "0.5-4_Hz"
    ]

    by_event = {}
    for row in narrow:
        by_event.setdefault(row["recording_id"], []).append(row)

    scores = []
    for recording_id, group in by_event.items():
        coverage = np.mean([
            float(row["merged_coverage_pct"]) for row in group
        ])
        scores.append((coverage, recording_id, group[0]["event_type"]))

    scores.sort()
    if len(scores) < 3:
        raise ValueError("Need at least three events to choose examples")

    targets = (
        ("low_coverage", 0),
        ("median_coverage", len(scores) // 2),
        ("high_coverage", len(scores) - 1),
    )

    selected = []
    used = set()
    for label, target_index in targets:
        candidates = sorted(
            range(len(scores)), key=lambda i: abs(i - target_index)
        )
        index = next(i for i in candidates if scores[i][1] not in used)
        used.add(scores[index][1])
        coverage, recording_id, event_type = scores[index]
        selected.append({
            "selection": label,
            "recording_id": recording_id,
            "event_type": event_type,
            "mean_narrow_band_coverage_pct": coverage,
        })

    return selected


def make_config(method, fs):
    value = SETTINGS[method]
    return injection.detector.DetectorConfig(
        fs=fs,
        sta_s=value["sta_s"],
        lta_s=value["lta_s"],
        low_hz=0.5,
        high_hz=4.0,
        merge_gap_s=MERGE_GAP_S,
        bands=injection.C_BANDS if method == "C" else (),
    )


def calculate_ratio(data, method, config, noise_power):
    detector = injection.detector

    if method in ("A", "B"):
        filtered = detector.filter_recording(
            data, 0.5, 4.0, config.fs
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
        for low, high in injection.C_BANDS:
            band_data = detector.filter_recording(
                data, low, high, config.fs
            )
            energy = detector.calculate_energy(band_data)
            band_ratios.append(
                detector.calculate_sta_lta(energy, config)
            )
        ratio = np.max(np.stack(band_ratios), axis=0)

    else:
        raise ValueError(method)

    value = SETTINGS[method]
    raw = detector.find_triggers(ratio, value["on"], value["off"])
    merged = detector.merge_triggers(raw, config)

    first_scored = round(SCORE_START_S * config.fs)
    merged = [(a, b) for a, b in merged if a >= first_scored]
    return ratio, raw, merged


def union_seconds(intervals, event_start, event_end, fs):
    clipped = []
    for first, last in intervals:
        left, right = max(first, event_start), min(last, event_end)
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


def make_tail_snr_bins(injected, baseline, event_start, event_end, fs):
    detector = injection.detector
    added = injected - baseline
    added_filtered = detector.filter_recording(added, 0.5, 4.0, fs)
    background_filtered = detector.filter_recording(
        baseline, 0.5, 4.0, fs
    )

    bin_samples = round(SNR_BIN_S * fs)
    bins = []
    for first in range(event_start, event_end, bin_samples):
        last = min(event_end, first + bin_samples)
        signal_rms = injection.rms_three_component(
            added_filtered[first:last]
        )
        background_rms = injection.rms_three_component(
            background_filtered[first:last]
        )
        snr = (
            20 * np.log10(signal_rms / background_rms)
            if signal_rms > 0 and background_rms > 0 else np.nan
        )
        bins.append({
            "start_s": (first - event_start) / fs,
            "end_s": (last - event_start) / fs,
            "snr_db": snr,
        })

    del added, added_filtered, background_filtered
    return bins


def safe_nanmedian(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else ""


def plot_page(pdf, trial, selection_name, snr_db, fs, plot_data, snr_bins):
    event_start = round(float(trial["arrival_s"]) * fs)
    event_end = event_start + round(
        float(trial["event_duration_s"]) * fs
    )
    plot_start = max(0, event_start - round(PLOT_BEFORE_S * fs))
    plot_end = min(
        len(next(iter(plot_data.values()))["ratio"]),
        event_end + round(PLOT_AFTER_S * fs),
    )
    x = (np.arange(plot_start, plot_end) - event_start) / fs

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    fig.suptitle(
        f"{selection_name} | {trial['recording_id']} | "
        f"{trial['event_type']} | target {snr_db:g} dB | "
        f"label duration {trial['event_duration_s']:.1f} s",
        fontsize=13,
    )

    duration_s = float(trial["event_duration_s"])
    for ax, method in zip(axes[:3], ("A", "B", "C")):
        item = plot_data[method]
        value = SETTINGS[method]
        ratio = item["ratio"][plot_start:plot_end]
        ax.plot(x, ratio, color="#2455a4", linewidth=0.7)

        for first, last in item["raw"]:
            if last > plot_start and first < plot_end:
                ax.axvspan(
                    (max(first, plot_start) - event_start) / fs,
                    (min(last, plot_end) - event_start) / fs,
                    color="orange", alpha=0.12,
                )

        for first, last in item["merged"]:
            if last > plot_start and first < plot_end:
                ax.axvspan(
                    (max(first, plot_start) - event_start) / fs,
                    (min(last, plot_end) - event_start) / fs,
                    color="purple", alpha=0.12,
                )

        ax.axhline(value["on"], color="red", linestyle="--",
                   linewidth=0.8, label="ON")
        ax.axhline(value["off"], color="darkorange", linestyle=":",
                   linewidth=0.9, label="OFF")
        ax.set_ylabel(f"{method} ratio")
        ax.set_title(
            f"STA={value['sta_s']:g}s, LTA={value['lta_s']:g}s, "
            f"ON={value['on']:.3f}, OFF={value['off']:.5f}",
            fontsize=9,
        )
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", fontsize=7, ncol=2)

    tail_ax = axes[3]
    centers = [(row["start_s"] + row["end_s"]) / 2 for row in snr_bins]
    snrs = [row["snr_db"] for row in snr_bins]
    tail_ax.plot(centers, snrs, marker="o", linewidth=1.0, color="#16835d")
    tail_ax.axhline(0, color="black", linestyle="--", linewidth=0.8,
                    label="signal RMS = background RMS")
    tail_ax.axvspan(
        max(0, duration_s - TAIL_REVIEW_S), duration_s,
        color="gold", alpha=0.18, label="final 30 s",
    )
    tail_ax.set_ylabel("Added signal /\nbackground (dB)")
    tail_ax.grid(alpha=0.2)
    tail_ax.legend(loc="best", fontsize=8)

    for ax in axes:
        ax.axvline(0, color="green", linestyle="--", linewidth=0.9)
        ax.axvline(duration_s, color="green", linestyle="--", linewidth=0.9)
        ax.axvspan(0, duration_s, color="green", alpha=0.035)

    axes[-1].set_xlabel("Seconds from labeled event start")
    axes[0].set_title(
        "Orange shading = raw trigger; purple = merged candidate; "
        "green lines = labeled start/end",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    selected = choose_examples()
    selected_ids = {row["recording_id"] for row in selected}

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

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    metrics_rows = []
    pdf_path = output_dir / "selected_tail_ratio_review.pdf"

    with PdfPages(pdf_path) as pdf:
        for snr_db in SNR_VALUES_DB:
            injected, trials = injection.make_injected_day(
                prepared.data, schedule, snr_db, fs
            )
            selected_trials = [
                trial for trial in trials
                if trial["recording_id"] in selected_ids
            ]

            for trial in selected_trials:
                event_start = round(float(trial["arrival_s"]) * fs)
                event_end = event_start + round(
                    float(trial["event_duration_s"]) * fs
                )
                tail_start = max(
                    event_start, event_end - round(TAIL_REVIEW_S * fs)
                )
                snr_bins = make_tail_snr_bins(
                    injected, prepared.data, event_start, event_end, fs
                )
                tail_bins = [
                    row for row in snr_bins
                    if row["end_s"] * fs + event_start > tail_start
                ]
                tail_snr = safe_nanmedian(
                    [row["snr_db"] for row in tail_bins]
                )

                plot_data = {}
                for method in ("A", "B", "C"):
                    config = make_config(method, fs)
                    noise_power = injection.detector.estimate_noise_power(
                        noise_reference, config
                    )
                    ratio, raw, merged = calculate_ratio(
                        injected, method, config, noise_power
                    )
                    plot_data[method] = {
                        "ratio": ratio,
                        "raw": raw,
                        "merged": merged,
                    }

                    tail_ratio = ratio[tail_start:event_end]
                    finite = tail_ratio[np.isfinite(tail_ratio)]
                    value = SETTINGS[method]
                    overlaps = [
                        (a, b) for a, b in merged
                        if a < event_end and b > event_start
                    ]
                    end_error = ""
                    if overlaps:
                        end_error = (
                            (max(b for _, b in overlaps) - event_end) / fs
                        )

                    metrics_rows.append({
                        "selection": next(
                            item["selection"] for item in selected
                            if item["recording_id"]
                            == trial["recording_id"]
                        ),
                        "recording_id": trial["recording_id"],
                        "event_type": trial["event_type"],
                        "target_snr_db": snr_db,
                        "method": method,
                        "sta_s": value["sta_s"],
                        "lta_s": value["lta_s"],
                        "on": value["on"],
                        "off": value["off"],
                        "label_duration_s": trial["event_duration_s"],
                        "merged_coverage_pct": (
                            100 * union_seconds(
                                merged, event_start, event_end, fs
                            ) / float(trial["event_duration_s"])
                        ),
                        "median_ratio_final_30s": safe_nanmedian(finite),
                        "fraction_final_30s_ratio_at_or_above_OFF": (
                            float(np.mean(finite >= value["off"]))
                            if len(finite) else ""
                        ),
                        "fraction_final_30s_ratio_at_or_above_ON": (
                            float(np.mean(finite >= value["on"]))
                            if len(finite) else ""
                        ),
                        "median_signal_vs_background_snr_final_bins_db":
                            tail_snr,
                        "candidate_end_error_s": end_error,
                    })

                selection_name = next(
                    item["selection"] for item in selected
                    if item["recording_id"] == trial["recording_id"]
                )
                plot_page(
                    pdf, trial, selection_name, snr_db, fs,
                    plot_data, snr_bins,
                )
                del plot_data
                gc.collect()

            del injected
            gc.collect()

    metrics_csv = output_dir / "selected_tail_ratio_metrics.csv"
    selection_csv = output_dir / "selected_events.csv"
    write_csv(metrics_csv, metrics_rows)
    write_csv(selection_csv, selected)

    print(f"output_dir={output_dir}")
    print(f"selected_events_csv={selection_csv}")
    print(f"tail_metrics_csv={metrics_csv}")
    print(f"tail_ratio_pdf={pdf_path}")
    print("Selected examples:")
    for row in selected:
        print(
            f"  {row['selection']}: {row['recording_id']} "
            f"({row['event_type']}), "
            f"mean narrow-band coverage="
            f"{row['mean_narrow_band_coverage_pct']:.1f}%"
        )


if __name__ == "__main__":
    main()