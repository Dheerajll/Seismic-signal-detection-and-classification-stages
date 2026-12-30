"""Compare baseline and injected STA/LTA ratios in selected event tails.

Run from the stage_two directory:
    python3 test_scripts/compare_baseline_injected_tail_ratios_20210112.py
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

SELECTED_EVENTS_CSV = (
    STAGE_TWO / "outputs" / "detector_tests" / "injection_recovery"
    / "20210112_tail_ratio_review" / "20261230T143913Z"
    / "selected_events.csv"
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
    / "20210112_baseline_injected_tail_comparison"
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


def ratio_and_candidates(data, method, config, noise_power):
    detector = injection.detector

    if method in ("A", "B"):
        filtered = detector.filter_recording(data, 0.5, 4.0, config.fs)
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
            filtered = detector.filter_recording(data, low, high, config.fs)
            energy = detector.calculate_energy(filtered)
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


def safe_median(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else ""


def make_snr_bins(added_filtered, baseline_filtered, event_start, event_end, fs):
    bin_samples = round(SNR_BIN_S * fs)
    rows = []

    for first in range(event_start, event_end, bin_samples):
        last = min(event_end, first + bin_samples)
        signal_rms = injection.rms_three_component(
            added_filtered[first:last]
        )
        background_rms = injection.rms_three_component(
            baseline_filtered[first:last]
        )
        snr = (
            20 * np.log10(signal_rms / background_rms)
            if signal_rms > 0 and background_rms > 0 else np.nan
        )
        rows.append({
            "start_s": (first - event_start) / fs,
            "end_s": (last - event_start) / fs,
            "snr_db": snr,
        })

    return rows


def intervals_for_window(intervals, left, right, event_start, fs):
    clipped = []
    for first, last in intervals:
        if last <= left or first >= right:
            continue
        clipped.append((
            (max(first, left) - event_start) / fs,
            (min(last, right) - event_start) / fs,
        ))
    return clipped


def plot_page(pdf, trial, selection, snr_db, fs, event_data, snr_bins):
    event_start = round(float(trial["arrival_s"]) * fs)
    event_end = event_start + round(
        float(trial["event_duration_s"]) * fs
    )
    left = max(0, event_start - round(PLOT_BEFORE_S * fs))
    right = event_end + round(PLOT_AFTER_S * fs)
    duration_s = float(trial["event_duration_s"])

    fig, axes = plt.subplots(4, 1, figsize=(13, 11), sharex=True)
    fig.suptitle(
        f"{selection} | {trial['recording_id']} | {trial['event_type']} | "
        f"target SNR {snr_db:g} dB | label duration {duration_s:.1f} s",
        fontsize=13,
    )

    x = (np.arange(left, right) - event_start) / fs
    for ax, method in zip(axes[:3], ("A", "B", "C")):
        item = event_data[method]
        ratio_base = item["baseline_ratio"][left:right]
        ratio_inj = item["injected_ratio"][left:right]

        ax.plot(x, ratio_base, color="gray", linestyle="--",
                linewidth=0.7, label="baseline")
        ax.plot(x, ratio_inj, color="#2455a4",
                linewidth=0.8, label="injected")
        value = SETTINGS[method]
        ax.axhline(value["on"], color="red", linestyle="--",
                   linewidth=0.8, label="ON")
        ax.axhline(value["off"], color="darkorange", linestyle=":",
                   linewidth=0.9, label="OFF")

        for a, b in intervals_for_window(
            item["baseline_merged"], left, right, event_start, fs
        ):
            ax.axvspan(a, b, color="gray", alpha=0.08)

        for a, b in intervals_for_window(
            item["injected_merged"], left, right, event_start, fs
        ):
            ax.axvspan(a, b, color="#2455a4", alpha=0.10)

        ax.set_ylabel(f"{method} ratio")
        ax.set_title(
            f"STA={value['sta_s']:g}s, LTA={value['lta_s']:g}s, "
            f"ON={value['on']:.3f}, OFF={value['off']:.5f}",
            fontsize=9,
        )
        ax.grid(alpha=0.2)
        ax.legend(loc="upper right", ncol=4, fontsize=7)

    snr_ax = axes[3]
    centers = [(r["start_s"] + r["end_s"]) / 2 for r in snr_bins]
    snr_values = [r["snr_db"] for r in snr_bins]
    snr_ax.plot(
        centers, snr_values, marker="o", linewidth=1.0, color="#16835d"
    )
    snr_ax.axhline(
        0, color="black", linestyle="--", linewidth=0.8,
        label="signal RMS = background RMS",
    )
    snr_ax.axvspan(
        max(0, duration_s - TAIL_REVIEW_S), duration_s,
        color="gold", alpha=0.18, label="final 30 s",
    )
    snr_ax.set_ylabel("Injected signal /\nbackground (dB)")
    snr_ax.grid(alpha=0.2)
    snr_ax.legend(loc="best", fontsize=8)

    for ax in axes:
        ax.axvline(0, color="green", linestyle="--", linewidth=0.9)
        ax.axvline(duration_s, color="green", linestyle="--", linewidth=0.9)
        ax.axvspan(0, duration_s, color="green", alpha=0.03)

    axes[-1].set_xlabel("Seconds from labeled event start")
    axes[0].set_title(
        "Dashed gray = baseline ratio; blue = injected ratio; "
        "shading = merged candidates; green = labeled event",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    selected = read_rows(SELECTED_EVENTS_CSV)
    selected_by_id = {row["recording_id"]: row for row in selected}
    selected_ids = set(selected_by_id)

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

    baseline_band = injection.detector.filter_recording(
        prepared.data, 0.5, 4.0, fs
    )

    baseline_results = {}
    for method in ("A", "B", "C"):
        config = make_config(method, fs)
        noise_power = injection.detector.estimate_noise_power(
            noise_reference, config
        )
        ratio, raw, merged = ratio_and_candidates(
            prepared.data, method, config, noise_power
        )
        baseline_results[method] = {
            "ratio": ratio,
            "raw": raw,
            "merged": merged,
            "noise_power": noise_power,
        }

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    metrics = []
    pdf_path = output_dir / "baseline_injected_tail_comparison.pdf"

    with PdfPages(pdf_path) as pdf:
        for snr_db in SNR_VALUES_DB:
            injected, trials = injection.make_injected_day(
                prepared.data, schedule, snr_db, fs
            )
            added_filtered = injection.detector.filter_recording(
                injected - prepared.data, 0.5, 4.0, fs
            )
            plot_data_by_event = {}

            selected_trials = [
                trial for trial in trials
                if trial["recording_id"] in selected_ids
            ]

            for trial in selected_trials:
                event_id = trial["recording_id"]
                event_start = round(float(trial["arrival_s"]) * fs)
                event_end = event_start + round(
                    float(trial["event_duration_s"]) * fs
                )
                tail_start = max(
                    event_start, event_end - round(TAIL_REVIEW_S * fs)
                )

                snr_bins = make_snr_bins(
                    added_filtered, baseline_band,
                    event_start, event_end, fs,
                )
                tail_bins = [
                    row for row in snr_bins
                    if row["end_s"] * fs + event_start > tail_start
                ]
                tail_snr = safe_median(
                    [row["snr_db"] for row in tail_bins]
                )

                plot_data_by_event[event_id] = {"snr_bins": snr_bins}

                for method in ("A", "B", "C"):
                    base = baseline_results[method]
                    config = make_config(method, fs)
                    ratio_inj, raw_inj, merged_inj = ratio_and_candidates(
                        injected,
                        method,
                        config,
                        base["noise_power"],
                    )

                    ratio_base = base["ratio"]
                    base_tail = ratio_base[tail_start:event_end]
                    inj_tail = ratio_inj[tail_start:event_end]
                    finite_pair = (
                        np.isfinite(base_tail) & np.isfinite(inj_tail)
                    )
                    delta = inj_tail[finite_pair] - base_tail[finite_pair]
                    base_finite = base_tail[np.isfinite(base_tail)]
                    inj_finite = inj_tail[np.isfinite(inj_tail)]
                    value = SETTINGS[method]

                    base_overlaps = [
                        (a, b) for a, b in base["merged"]
                        if a < event_end and b > event_start
                    ]
                    inj_overlaps = [
                        (a, b) for a, b in merged_inj
                        if a < event_end and b > event_start
                    ]

                    def end_error(overlaps):
                        if not overlaps:
                            return ""
                        return (
                            (max(b for _, b in overlaps) - event_end) / fs
                        )

                    metrics.append({
                        "selection": selected_by_id[event_id]["selection"],
                        "recording_id": event_id,
                        "event_type": trial["event_type"],
                        "target_snr_db": snr_db,
                        "method": method,
                        "label_duration_s": trial["event_duration_s"],
                        "baseline_coverage_pct": (
                            100 * union_seconds(
                                base["merged"], event_start, event_end, fs
                            ) / float(trial["event_duration_s"])
                        ),
                        "injected_coverage_pct": (
                            100 * union_seconds(
                                merged_inj, event_start, event_end, fs
                            ) / float(trial["event_duration_s"])
                        ),
                        "baseline_candidate_end_error_s":
                            end_error(base_overlaps),
                        "injected_candidate_end_error_s":
                            end_error(inj_overlaps),
                        "baseline_tail_median_ratio":
                            safe_median(base_finite),
                        "injected_tail_median_ratio":
                            safe_median(inj_finite),
                        "median_injected_minus_baseline_tail_ratio":
                            safe_median(delta),
                        "fraction_tail_samples_injected_ratio_gt_baseline":
                            float(np.mean(delta > 0)) if len(delta) else "",
                        "baseline_fraction_tail_ratio_ge_OFF": (
                            float(np.mean(base_finite >= value["off"]))
                            if len(base_finite) else ""
                        ),
                        "injected_fraction_tail_ratio_ge_OFF": (
                            float(np.mean(inj_finite >= value["off"]))
                            if len(inj_finite) else ""
                        ),
                        "injected_fraction_tail_ratio_ge_ON": (
                            float(np.mean(inj_finite >= value["on"]))
                            if len(inj_finite) else ""
                        ),
                        "median_signal_vs_background_snr_tail_bins_db":
                            tail_snr,
                    })

                    plot_data_by_event[event_id][method] = {
                        "baseline_ratio": ratio_base,
                        "injected_ratio": ratio_inj,
                        "baseline_merged": base["merged"],
                        "injected_merged": merged_inj,
                    }

                for trial in selected_trials:
                    if trial["recording_id"] != event_id:
                        continue
                    plot_page(
                        pdf,
                        trial,
                        selected_by_id[event_id]["selection"],
                        snr_db,
                        fs,
                        plot_data_by_event[event_id],
                        plot_data_by_event[event_id]["snr_bins"],
                    )

                # Keep only a single event's arrays while plotting it.
                del plot_data_by_event[event_id]
                gc.collect()

            del injected, added_filtered
            gc.collect()

    metrics_csv = output_dir / "baseline_injected_tail_metrics.csv"
    write_csv(metrics_csv, metrics)

    print(f"output_dir={output_dir}")
    print(f"tail_metrics_csv={metrics_csv}")
    print(f"comparison_pdf={pdf_path}")
    print(f"rows={len(metrics)}")
    print("Rows are selected event x SNR x method.")


if __name__ == "__main__":
    main()