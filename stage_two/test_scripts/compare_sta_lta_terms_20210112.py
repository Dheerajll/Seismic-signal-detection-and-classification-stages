"""Compare baseline and injected STA/LTA terms for selected events.

Run from the stage_two directory:
    python3 test_scripts/compare_sta_lta_terms_20210112.py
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
TAIL_REVIEW_S = 30.0
SNR_BIN_S = 20.0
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
    / "20210112_sta_lta_term_review"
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


def moving_sta_lta(energy, config):
    """Return the same trailing STA/LTA means used by the detector."""
    nsta = round(config.sta_s * config.fs)
    nlta = round(config.lta_s * config.fs)

    sta = np.full(len(energy), np.nan)
    lta = np.full(len(energy), np.nan)
    if len(energy) < nlta:
        return sta, lta

    total = np.concatenate(([0.0], np.cumsum(energy)))
    i = np.arange(nlta - 1, len(energy))
    sta[i] = (
        total[i + 1] - total[i + 1 - nsta]
    ) / nsta
    lta[i] = (
        total[i + 1] - total[i + 1 - nlta]
    ) / nlta
    return sta, lta


def terms_for(data, method, config, noise_power):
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
        sta, lta = moving_sta_lta(energy, config)
        ratio = sta / lta
        return sta, lta, ratio, None

    # Method C takes the maximum STA/LTA ratio across three sub-bands.
    # Keep the STA and LTA terms from the winning band at each sample.
    best_ratio = np.full(len(data), -np.inf)
    best_sta = np.full(len(data), np.nan)
    best_lta = np.full(len(data), np.nan)
    winner = np.full(len(data), -1, dtype=np.int8)

    for band_index, (low, high) in enumerate(injection.C_BANDS):
        filtered = detector.filter_recording(data, low, high, config.fs)
        energy = detector.calculate_energy(filtered)
        sta, lta = moving_sta_lta(energy, config)
        ratio = sta / lta

        better = np.isfinite(ratio) & (ratio > best_ratio)
        best_ratio[better] = ratio[better]
        best_sta[better] = sta[better]
        best_lta[better] = lta[better]
        winner[better] = band_index

    best_ratio[~np.isfinite(best_ratio)] = np.nan
    return best_sta, best_lta, best_ratio, winner


def find_merged_candidates(ratio, method, config):
    value = SETTINGS[method]
    raw = injection.detector.find_triggers(
        ratio, value["on"], value["off"]
    )
    merged = injection.detector.merge_triggers(raw, config)
    first_scored = round(SCORE_START_S * config.fs)
    merged = [(a, b) for a, b in merged if a >= first_scored]
    return merged


def median_finite(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else ""


def fraction_at_or_above(values, threshold):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values >= threshold)) if len(values) else ""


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


def analyze_run(data, selected_trials, fs, method, config, noise_power,
                baseline_scales=None):
    sta, lta, ratio, winner = terms_for(
        data, method, config, noise_power
    )
    merged = find_merged_candidates(ratio, method, config)

    results = {}
    for trial in selected_trials:
        event_id = trial["recording_id"]
        event_start = round(float(trial["arrival_s"]) * fs)
        event_end = event_start + round(
            float(trial["event_duration_s"]) * fs
        )
        tail_start = max(
            event_start, event_end - round(TAIL_REVIEW_S * fs)
        )

        ref_start = max(0, event_start - round(60 * fs))
        ref_lta = median_finite(lta[ref_start:event_start])
        if baseline_scales is not None:
            ref_lta = baseline_scales[event_id]
        if not ref_lta or not np.isfinite(ref_lta) or ref_lta <= 0:
            ref_lta = 1.0

        sta_norm = sta / ref_lta
        lta_norm = lta / ref_lta

        plot_left = max(0, event_start - round(PLOT_BEFORE_S * fs))
        plot_right = min(
            len(data), event_end + round(PLOT_AFTER_S * fs)
        )

        tail_ratio = ratio[tail_start:event_end]
        tail_sta = sta_norm[tail_start:event_end]
        tail_lta = lta_norm[tail_start:event_end]

        winning_band_pct = ""
        if winner is not None:
            tail_winner = winner[tail_start:event_end]
            valid = tail_winner >= 0
            if np.any(valid):
                winning_band_pct = [
                    float(np.mean(tail_winner[valid] == i))
                    for i in range(len(injection.C_BANDS))
                ]

        results[event_id] = {
            "ratio_tail_median": median_finite(tail_ratio),
            "sta_tail_median_norm": median_finite(tail_sta),
            "lta_tail_median_norm": median_finite(tail_lta),
            "ratio_fraction_ge_off": fraction_at_or_above(
                tail_ratio, SETTINGS[method]["off"]
            ),
            "ratio_fraction_ge_on": fraction_at_or_above(
                tail_ratio, SETTINGS[method]["on"]
            ),
            "winner_band_pct": winning_band_pct,
            "scale": ref_lta,
            "merged": merged,
            "plot_left": plot_left,
            "plot_right": plot_right,
            "ratio_plot": ratio[plot_left:plot_right].copy(),
            "sta_plot_norm": sta_norm[plot_left:plot_right].copy(),
            "lta_plot_norm": lta_norm[plot_left:plot_right].copy(),
        }

    del sta, lta, ratio, winner
    gc.collect()
    return results


def make_snr_bins(added_filtered, baseline_filtered, trial, fs):
    event_start = round(float(trial["arrival_s"]) * fs)
    event_end = event_start + round(
        float(trial["event_duration_s"]) * fs
    )
    bin_samples = round(SNR_BIN_S * fs)
    bins = []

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
        bins.append({
            "start_s": (first - event_start) / fs,
            "end_s": (last - event_start) / fs,
            "snr_db": snr,
        })
    return bins


def plot_page(pdf, trial, snr_db, fs, baseline, injected, snr_bins):
    event_start = round(float(trial["arrival_s"]) * fs)
    event_end = event_start + round(
        float(trial["event_duration_s"]) * fs
    )
    duration_s = float(trial["event_duration_s"])
    plot_left = baseline["A"]["plot_left"]
    plot_right = baseline["A"]["plot_right"]
    x = (np.arange(plot_left, plot_right) - event_start) / fs

    fig, axes = plt.subplots(7, 1, figsize=(13, 15), sharex=True)
    fig.suptitle(
        f"{trial['recording_id']} | {trial['event_type']} | "
        f"target SNR {snr_db:g} dB | label duration {duration_s:.1f} s",
        fontsize=13,
    )

    for row, method in enumerate(("A", "B", "C")):
        base = baseline[method]
        inj = injected[method]
        value = SETTINGS[method]
        ratio_ax = axes[row * 2]
        terms_ax = axes[row * 2 + 1]

        ratio_ax.plot(
            x, base["ratio_plot"], color="gray", linestyle="--",
            linewidth=0.7, label="baseline ratio",
        )
        ratio_ax.plot(
            x, inj["ratio_plot"], color="#2455a4",
            linewidth=0.8, label="injected ratio",
        )
        ratio_ax.axhline(value["on"], color="red", linestyle="--",
                         linewidth=0.8, label="ON")
        ratio_ax.axhline(value["off"], color="darkorange", linestyle=":",
                         linewidth=0.9, label="OFF")
        ratio_ax.set_ylabel(f"{method} ratio")
        ratio_ax.set_title("STA/LTA ratio", fontsize=9)
        ratio_ax.grid(alpha=0.2)
        ratio_ax.legend(loc="upper right", ncol=4, fontsize=7)

        terms_ax.plot(
            x, base["sta_plot_norm"], color="gray", linestyle="-",
            linewidth=0.7, label="baseline STA",
        )
        terms_ax.plot(
            x, base["lta_plot_norm"], color="gray", linestyle=":",
            linewidth=0.9, label="baseline LTA",
        )
        terms_ax.plot(
            x, inj["sta_plot_norm"], color="#2455a4", linestyle="-",
            linewidth=0.8, label="injected STA",
        )
        terms_ax.plot(
            x, inj["lta_plot_norm"], color="#2455a4", linestyle=":",
            linewidth=0.9, label="injected LTA",
        )
        terms_ax.axhline(1.0, color="black", linewidth=0.6, alpha=0.5)
        terms_ax.set_ylabel(f"{method} terms\nrelative to baseline")
        terms_ax.set_title(
            "STA solid; LTA dotted; normalized by pre-event baseline LTA",
            fontsize=9,
        )
        terms_ax.grid(alpha=0.2)
        terms_ax.legend(loc="upper right", ncol=4, fontsize=7)

    snr_ax = axes[6]
    centers = [(r["start_s"] + r["end_s"]) / 2 for r in snr_bins]
    snr_values = [r["snr_db"] for r in snr_bins]
    snr_ax.plot(centers, snr_values, marker="o", linewidth=1.0,
                color="#16835d")
    snr_ax.axhline(
        0, color="black", linestyle="--", linewidth=0.8,
        label="signal RMS = background RMS",
    )
    snr_ax.axvspan(
        max(0, duration_s - TAIL_REVIEW_S), duration_s,
        color="gold", alpha=0.18, label="final 30 s",
    )
    snr_ax.set_ylabel("Added signal /\nbackground (dB)")
    snr_ax.grid(alpha=0.2)
    snr_ax.legend(loc="best", fontsize=8)

    for ax in axes:
        ax.axvline(0, color="green", linestyle="--", linewidth=0.8)
        ax.axvline(duration_s, color="green", linestyle="--", linewidth=0.8)
        ax.axvspan(0, duration_s, color="green", alpha=0.025)

    axes[-1].set_xlabel("Seconds from labeled event start")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    selected = read_rows(SELECTED_EVENTS_CSV)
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

    baseline_band = injection.detector.filter_recording(
        prepared.data, 0.5, 4.0, fs
    )

    selected_trials = None
    baseline_results = {}
    baseline_scales = {}

    # Build the selected trial timing from the deterministic injection run.
    _, trial_template_rows = injection.make_injected_day(
        prepared.data, schedule, SNR_VALUES_DB[0], fs
    )
    selected_trials = [
        row for row in trial_template_rows
        if row["recording_id"] in selected_ids
    ]

    for method in ("A", "B", "C"):
        config = make_config(method, fs)
        noise_power = injection.detector.estimate_noise_power(
            noise_reference, config
        )
        baseline_results[method] = analyze_run(
            prepared.data, selected_trials, fs, method, config,
            noise_power,
        )
        for trial in selected_trials:
            event_id = trial["recording_id"]
            baseline_scales[(method, event_id)] = (
                baseline_results[method][event_id]["scale"]
            )
        baseline_results[method]["noise_power"] = noise_power

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=False)
    metrics_rows = []
    pdf_path = output_dir / "sta_lta_term_comparison.pdf"

    with PdfPages(pdf_path) as pdf:
        for snr_db in SNR_VALUES_DB:
            injected_day, _ = injection.make_injected_day(
                prepared.data, schedule, snr_db, fs
            )
            added_filtered = injection.detector.filter_recording(
                injected_day - prepared.data, 0.5, 4.0, fs
            )
            injected_results = {}

            for method in ("A", "B", "C"):
                config = make_config(method, fs)
                scales = {
                    trial["recording_id"]: baseline_scales[
                        (method, trial["recording_id"])
                    ]
                    for trial in selected_trials
                }
                injected_results[method] = analyze_run(
                    injected_day, selected_trials, fs, method, config,
                    baseline_results[method]["noise_power"],
                    baseline_scales=scales,
                )

            for trial in selected_trials:
                event_id = trial["recording_id"]
                event_start = round(float(trial["arrival_s"]) * fs)
                event_end = event_start + round(
                    float(trial["event_duration_s"]) * fs
                )
                first_bins = make_snr_bins(
                    added_filtered, baseline_band, trial, fs
                )
                tail_start_s = max(
                    0.0,
                    float(trial["event_duration_s"]) - TAIL_REVIEW_S,
                )
                tail_snr = median_finite([
                    row["snr_db"] for row in first_bins
                    if row["end_s"] > tail_start_s
                ])

                base_for_plot = {}
                inj_for_plot = {}

                for method in ("A", "B", "C"):
                    base = baseline_results[method][event_id]
                    inj = injected_results[method][event_id]
                    value = SETTINGS[method]

                    metrics_rows.append({
                        "recording_id": event_id,
                        "event_type": trial["event_type"],
                        "target_snr_db": snr_db,
                        "method": method,
                        "label_duration_s": trial["event_duration_s"],
                        "baseline_tail_median_sta_norm":
                            base["sta_tail_median_norm"],
                        "injected_tail_median_sta_norm":
                            inj["sta_tail_median_norm"],
                        "baseline_tail_median_lta_norm":
                            base["lta_tail_median_norm"],
                        "injected_tail_median_lta_norm":
                            inj["lta_tail_median_norm"],
                        "baseline_tail_median_ratio":
                            base["ratio_tail_median"],
                        "injected_tail_median_ratio":
                            inj["ratio_tail_median"],
                        "injected_minus_baseline_tail_ratio":
                            (
                                float(inj["ratio_tail_median"])
                                - float(base["ratio_tail_median"])
                                if base["ratio_tail_median"] != ""
                                and inj["ratio_tail_median"] != ""
                                else ""
                            ),
                        "baseline_ratio_fraction_ge_OFF":
                            base["ratio_fraction_ge_off"],
                        "injected_ratio_fraction_ge_OFF":
                            inj["ratio_fraction_ge_off"],
                        "injected_ratio_fraction_ge_ON":
                            inj["ratio_fraction_ge_on"],
                        "median_tail_signal_vs_background_snr_db": tail_snr,
                        "C_winning_band_tail_fraction":
                            (
                                inj["winner_band_pct"]
                                if method == "C" else ""
                            ),
                    })

                    base_for_plot[method] = base
                    inj_for_plot[method] = inj

                plot_page(
                    pdf, trial, snr_db, fs,
                    base_for_plot, inj_for_plot, first_bins,
                )

            del injected_day, added_filtered, injected_results
            gc.collect()

    metrics_csv = output_dir / "sta_lta_term_metrics.csv"
    write_csv(metrics_csv, metrics_rows)

    print(f"output_dir={output_dir}")
    print(f"metrics_csv={metrics_csv}")
    print(f"comparison_pdf={pdf_path}")
    print(f"rows={len(metrics_rows)}")
    print("Rows are selected event x SNR x method.")


if __name__ == "__main__":
    main()