"""Diagnose why injected-event duration coverage is low on 2021-01-12.

Run from the stage_two directory:
    python3 test_scripts/diagnose_injection_coverage_20210112.py

This is a one-day synthetic injection diagnostic. It does not modify detector
settings or select a new setting.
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
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


DAY_START_UTC = "2021-01-12T00:00:00Z"
SNR_VALUES_DB = (0.0, 6.0)

# Current working settings. Merge gap is held at the 60 s value used in
# the recent STA-duration results.
SETTINGS = {
    "A": {
        "sta_s": 3.5, "lta_s": 65.0,
        "low_hz": 0.5, "high_hz": 4.0,
        "on": 2.990, "off": 0.48859,
    },
    "B": {
        "sta_s": 4.5, "lta_s": 50.0,
        "low_hz": 0.5, "high_hz": 4.0,
        "on": 2.530, "off": 0.66334,
    },
    "C": {
        "sta_s": 2.5, "lta_s": 50.0,
        "low_hz": 0.5, "high_hz": 4.0,
        "on": 4.485, "off": 0.63929,
    },
}
MERGE_GAP_S = 60.0

# Reported label-end uncertainty from the current synthetic event metadata
# review: EQ 15 s; SC 20 s. This is a sensitivity check, not a relabeling.
LABEL_END_UNCERTAINTY_S = {
    "earthquake": 15.0,
    "slope_collapse": 20.0,
}

# Draw the complete labeled event plus this context on each PDF page.
PLOT_CONTEXT_BEFORE_S = 30.0
PLOT_CONTEXT_AFTER_S = 40.0

OUTPUT_ROOT = (
    STAGE_TWO / "outputs" / "detector_tests" / "injection_recovery"
    / "20210112_coverage_diagnostics"
)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_config(method, fs):
    setting = SETTINGS[method]
    return injection.detector.DetectorConfig(
        fs=fs,
        sta_s=setting["sta_s"],
        lta_s=setting["lta_s"],
        low_hz=setting["low_hz"],
        high_hz=setting["high_hz"],
        merge_gap_s=MERGE_GAP_S,
        bands=injection.C_BANDS if method == "C" else (),
    )


def calculate_method_ratio(data, method, noise_power, config):
    detector = injection.detector
    filtered = detector.filter_recording(
        data, config.low_hz, config.high_hz, config.fs
    )

    if method == "A":
        energy = detector.calculate_energy(filtered)
        ratio = detector.calculate_sta_lta(energy, config)

    elif method == "B":
        energy = np.mean(
            filtered ** 2 / np.asarray(noise_power),
            axis=1,
        )
        ratio = detector.calculate_sta_lta(energy, config)

    elif method == "C":
        band_ratios = []
        for low, high in injection.C_BANDS:
            band_data = detector.filter_recording(data, low, high, config.fs)
            energy = detector.calculate_energy(band_data)
            band_ratios.append(detector.calculate_sta_lta(energy, config))
        ratio = np.max(np.stack(band_ratios), axis=0)

    else:
        raise ValueError(f"Unknown method: {method}")

    raw = detector.find_triggers(
        ratio, SETTINGS[method]["on"], SETTINGS[method]["off"]
    )
    merged = detector.merge_triggers(raw, config)
    return filtered, ratio, raw, merged


def union_covered_seconds(intervals, start_sample, end_sample, fs):
    """Union candidate overlap with one event interval, in seconds."""
    clipped = []
    for first, last in intervals:
        left = max(first, start_sample)
        right = min(last, end_sample)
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


def matching_intervals(intervals, start_sample, end_sample):
    return [
        (first, last)
        for first, last in intervals
        if first < end_sample and last > start_sample
    ]


def realized_detector_band_snr_db(injected, baseline, start, end, fs, low, high):
    """RMS of added signal divided by local background RMS, in detector band."""
    detector = injection.detector
    added = injected - baseline

    # The signal difference is filtered separately, so this is the realized
    # contribution from the injection rather than total waveform energy.
    added_filtered = detector.filter_recording(added, low, high, fs)
    background_filtered = detector.filter_recording(baseline, low, high, fs)

    signal_rms = injection.rms_three_component(added_filtered[start:end])
    noise_first = max(0, start - round(60.0 * fs))
    noise = background_filtered[noise_first:start]
    noise_rms = injection.rms_three_component(noise)

    if signal_rms <= 0 or noise_rms <= 0:
        return "", signal_rms, noise_rms

    return 20.0 * np.log10(signal_rms / noise_rms), signal_rms, noise_rms


def plot_event_page(
    pdf, method_results, method_snr, trial, snr_db, fs, event_start, event_end
):
    fig, axes = plt.subplots(
        3, 2, figsize=(14, 10), sharex="col",
        gridspec_kw={"width_ratios": [1.5, 1.0]},
    )
    fig.suptitle(
        f"{trial['recording_id']} | {trial['event_type']} | "
        f"target SNR {snr_db:g} dB | "
        f"duration {trial['event_duration_s']:.1f} s",
        fontsize=13,
    )

    plot_start = max(
        0, event_start - round(PLOT_CONTEXT_BEFORE_S * fs)
    )
    plot_end = min(
        len(next(iter(method_results.values()))["ratio"]),
        event_end + round(PLOT_CONTEXT_AFTER_S * fs),
    )
    x = (np.arange(plot_start, plot_end) - event_start) / fs

    for row, method in enumerate(("A", "B", "C")):
        result = method_results[method]
        setting = SETTINGS[method]
        waveform_ax, ratio_ax = axes[row]

        # Three-component filtered amplitude envelope: RMS of the selected
        # 0.5-4 Hz band over each sample.
        filtered = result["filtered"][plot_start:plot_end]
        amplitude = np.sqrt(np.sum(filtered ** 2, axis=1))
        waveform_ax.plot(x, amplitude, color="black", linewidth=0.55)
        waveform_ax.set_ylabel(f"{method}\n0.5–4 Hz\namplitude")
        waveform_ax.grid(alpha=0.2)

        ratio = result["ratio"][plot_start:plot_end]
        ratio_ax.plot(x, ratio, color="#2455a4", linewidth=0.65)
        ratio_ax.axhline(setting["on"], color="red", linestyle="--",
                         linewidth=0.9, label="ON")
        ratio_ax.axhline(setting["off"], color="darkorange", linestyle=":",
                         linewidth=1.0, label="OFF")

        # Labelled interval is x=0 through duration. Shading outside the
        # nominal event shows the displayed context.
        duration_s = float(trial["event_duration_s"])
        for ax in (waveform_ax, ratio_ax):
            ax.axvline(0, color="green", linestyle="--", linewidth=0.9)
            ax.axvline(duration_s, color="green", linestyle="--",
                       linewidth=0.9)
            ax.axvspan(0, duration_s, color="green", alpha=0.08)

        for first, last in result["raw"]:
            left = (first - event_start) / fs
            right = (last - event_start) / fs
            if right >= x[0] and left <= x[-1]:
                ratio_ax.axvspan(left, right, color="orange", alpha=0.18)

        for first, last in result["merged"]:
            left = (first - event_start) / fs
            right = (last - event_start) / fs
            if right >= x[0] and left <= x[-1]:
                waveform_ax.axvspan(left, right, color="purple", alpha=0.12)

        ratio_ax.set_ylabel("STA/LTA")
        ratio_ax.grid(alpha=0.2)
        ratio_ax.legend(loc="upper right", fontsize=7, ncol=2)

        snr = method_snr[method]
        ratio_ax.set_title(
            f"STA={setting['sta_s']:g}s LTA={setting['lta_s']:g}s "
            f"ON/OFF={setting['on']:.3f}/{setting['off']:.5f}; "
            f"detector-band realized SNR={snr['snr_db']:.1f} dB"
            if snr["snr_db"] != "" else
            f"STA={setting['sta_s']:g}s LTA={setting['lta_s']:g}s "
            f"ON/OFF={setting['on']:.3f}/{setting['off']:.5f}; "
            "detector-band realized SNR unavailable",
            fontsize=9,
        )

    axes[-1, 0].set_xlabel("Seconds from labeled event start")
    axes[-1, 1].set_xlabel("Seconds from labeled event start")
    axes[0, 0].set_title(
        "Filtered waveform; purple shading = merged candidate"
    )
    axes[0, 1].set_title(
        "Raw ratio; orange shading = pre-merge trigger; green = label"
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    templates = injection.load_templates()
    schedule = injection.build_schedule(
        templates,
        round(24 * 3600 * injection.SAMPLE_RATE_HZ),
        injection.SAMPLE_RATE_HZ,
    )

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

    noise_reference = prepared.data[
        round(20 * fs):round(120 * fs)
    ]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=False)
    detail_rows = []
    pdf_path = output_dir / "event_diagnostics.pdf"

    with PdfPages(pdf_path) as pdf:
        for snr_db in SNR_VALUES_DB:
            injected, trials = injection.make_injected_day(
                prepared.data, schedule, snr_db, fs
            )

            for trial in trials:
                event_start = round(float(trial["arrival_s"]) * fs)
                duration_s = float(trial["event_duration_s"])
                event_end = event_start + round(duration_s * fs)
                uncertainty_s = LABEL_END_UNCERTAINTY_S.get(
                    str(trial["event_type"]).lower(), 0.0
                )

                method_results = {}
                method_snr = {}

                for method in ("A", "B", "C"):
                    config = make_config(method, fs)
                    noise_power = injection.detector.estimate_noise_power(
                        noise_reference, config
                    )
                    filtered, ratio, raw, merged = calculate_method_ratio(
                        injected, method, noise_power, config
                    )
                    method_results[method] = {
                        "filtered": filtered,
                        "ratio": ratio,
                        "raw": raw,
                        "merged": merged,
                    }

                    snr_value, signal_rms, noise_rms = (
                        realized_detector_band_snr_db(
                            injected,
                            prepared.data,
                            event_start,
                            event_end,
                            fs,
                            SETTINGS[method]["low_hz"],
                            SETTINGS[method]["high_hz"],
                        )
                    )
                    method_snr[method] = {
                        "snr_db": snr_value,
                        "signal_rms": signal_rms,
                        "noise_rms": noise_rms,
                    }

                    nominal_raw_s = union_covered_seconds(
                        raw, event_start, event_end, fs
                    )
                    nominal_merged_s = union_covered_seconds(
                        merged, event_start, event_end, fs
                    )

                    early_end = max(event_start + 1, event_end -
                                    round(uncertainty_s * fs))
                    late_end = event_end + round(uncertainty_s * fs)
                    early_duration = (early_end - event_start) / fs
                    late_duration = (late_end - event_start) / fs
                    early_covered = union_covered_seconds(
                        merged, event_start, early_end, fs
                    )
                    late_covered = union_covered_seconds(
                        merged, event_start, late_end, fs
                    )

                    overlaps = matching_intervals(
                        merged, event_start, event_end
                    )
                    first_start_error = ""
                    last_end_error = ""
                    if overlaps:
                        first_start_error = (
                            (min(first for first, _ in overlaps) - event_start)
                            / fs
                        )
                        last_end_error = (
                            (max(last for _, last in overlaps) - event_end)
                            / fs
                        )

                    detail_rows.append({
                        "target_snr_db": snr_db,
                        "method": method,
                        "recording_id": trial["recording_id"],
                        "event_type": trial["event_type"],
                        "event_start_s_from_day": trial["arrival_s"],
                        "label_duration_s": duration_s,
                        "label_end_uncertainty_s": uncertainty_s,
                        "sta_s": SETTINGS[method]["sta_s"],
                        "lta_s": SETTINGS[method]["lta_s"],
                        "low_hz": SETTINGS[method]["low_hz"],
                        "high_hz": SETTINGS[method]["high_hz"],
                        "on": SETTINGS[method]["on"],
                        "off": SETTINGS[method]["off"],
                        "merge_gap_s": MERGE_GAP_S,
                        "realized_detector_band_snr_db": snr_value,
                        "detector_band_signal_rms": signal_rms,
                        "detector_band_local_background_rms": noise_rms,
                        "premerge_trigger_count_overlapping_event":
                            len(matching_intervals(raw, event_start, event_end)),
                        "merged_candidate_count_overlapping_event": len(overlaps),
                        "premerge_covered_seconds": nominal_raw_s,
                        "merged_covered_seconds": nominal_merged_s,
                        "premerge_coverage_pct":
                            100.0 * nominal_raw_s / duration_s,
                        "merged_coverage_pct":
                            100.0 * nominal_merged_s / duration_s,
                        "coverage_pct_if_label_end_earlier":
                            100.0 * early_covered / early_duration,
                        "coverage_pct_if_label_end_later":
                            100.0 * late_covered / late_duration,
                        "first_candidate_start_error_s": first_start_error,
                        "last_candidate_end_error_s": last_end_error,
                        "raw_trigger_intervals_s_from_event_start":
                            ";".join(
                                f"{(a-event_start)/fs:.2f}:"
                                f"{(b-event_start)/fs:.2f}"
                                for a, b in matching_intervals(
                                    raw, event_start, event_end
                                )
                            ),
                        "merged_candidate_intervals_s_from_event_start":
                            ";".join(
                                f"{(a-event_start)/fs:.2f}:"
                                f"{(b-event_start)/fs:.2f}"
                                for a, b in overlaps
                            ),
                    })

                plot_event_page(
                    pdf,
                    method_results,
                    method_snr,
                    trial,
                    snr_db,
                    fs,
                    event_start,
                    event_end,
                )

                # Release the large full-day ratio and filtered arrays before
                # processing the next event page.
                del method_results
                gc.collect()

            del injected
            gc.collect()

    csv_path = output_dir / "event_diagnostic_metrics.csv"
    write_csv(csv_path, detail_rows)

    print(f"output_dir={output_dir}")
    print(f"event_diagnostic_csv={csv_path}")
    print(f"event_diagnostics_pdf={pdf_path}")
    print(f"rows={len(detail_rows)}")
    print("Each CSV row is one event x SNR x method.")
    print(
        "Coverage columns compare raw triggers, merged candidates, and "
        "earlier/later label-end sensitivity."
    )


if __name__ == "__main__":
    main()