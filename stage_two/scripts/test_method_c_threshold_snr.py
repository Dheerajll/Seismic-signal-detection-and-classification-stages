from pathlib import Path
import csv
import itertools
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from obspy import UTCDateTime


# ---------- Editable settings ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STAGE_TWO / "scripts"))

import test_paired_local_injection_grid as grid
import candidate_detector as detector


# Change this for each separate run: -6.0, 0.0, 6.0, or 12.0 dB.
TARGET_SNR_DB = 6.0

# Method C starting setting from the previous grid.
STA_S = 2.5
LTA_S = 45.0
LOW_HZ = 0.5
HIGH_HZ = 4.0
MERGE_GAP_S = 5.0
BASE_ON = 4.485
BASE_OFF = 2.21975

# Test the current thresholds, 10% lower, and 20% lower.
# ON and OFF are varied independently, producing 9 pairs.
THRESHOLD_SCALES = (1.0, 0.9, 0.8)

PLOT_BIN_SECONDS = 10.0

OUTPUT_DIR = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "method_C"
)

# ---------- End editable settings ----------


C_BANDS = ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0))


def detect_c(data, prepared, on, off):
    fs = prepared.sampling_rate_hz
    config = detector.DetectorConfig(
        fs=fs,
        sta_s=STA_S,
        lta_s=LTA_S,
        low_hz=LOW_HZ,
        high_hz=HIGH_HZ,
        merge_gap_s=MERGE_GAP_S,
        bands=C_BANDS,
    )

    filtered = detector.filter_recording(data, LOW_HZ, HIGH_HZ, fs)
    ratios = []

    for low, high in C_BANDS:
        band_data = detector.filter_recording(data, low, high, fs)
        energy = detector.calculate_energy(band_data)
        ratios.append(detector.calculate_sta_lta(energy, config))

    ratio = np.max(np.stack(ratios), axis=0)
    intervals = detector.find_triggers(ratio, on, off)
    intervals = detector.merge_triggers(intervals, config)

    first_scored_sample = round(grid.SCORE_START_S * fs)
    intervals = [
        (start, end)
        for start, end in intervals
        if start >= first_scored_sample
    ]

    return detector.make_catalogue(
        intervals,
        filtered,
        prepared.start_utc.datetime,
        "C",
        config,
    )


def interval_hit(candidates, event_start, event_end):
    # Same generous window used by the previous injection-hit check.
    search_start = event_start - 5.0
    search_end = event_end + 20.0

    for candidate in candidates:
        start = UTCDateTime(candidate["start_utc"])
        end = UTCDateTime(candidate["end_utc"])
        if start <= search_end and end >= search_start:
            return True

    return False


def duration_coverage_pct(candidates, event_start, event_end):
    overlaps = []

    for candidate in candidates:
        start = max(
            event_start,
            UTCDateTime(candidate["start_utc"]),
        )
        end = min(
            event_end,
            UTCDateTime(candidate["end_utc"]),
        )
        if end > start:
            overlaps.append((start, end))

    if not overlaps:
        return 0.0

    overlaps.sort(key=lambda pair: pair[0])
    covered = 0.0
    current_start, current_end = overlaps[0]

    for start, end in overlaps[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            covered += current_end - current_start
            current_start, current_end = start, end

    covered += current_end - current_start
    return 100.0 * covered / (event_end - event_start)


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(prepared, injected, trials, plotted_candidates):
    fs = prepared.sampling_rate_hz
    bin_samples = round(PLOT_BIN_SECONDS * fs)
    n_bins = len(injected) // bin_samples

    envelope = injected[:n_bins * bin_samples].reshape(
        n_bins, bin_samples, 3
    )
    low = np.min(envelope, axis=1)
    high = np.max(envelope, axis=1)
    hours = (
        np.arange(n_bins) * PLOT_BIN_SECONDS
        + PLOT_BIN_SECONDS / 2
    ) / 3600.0

    fig, axes = plt.subplots(
        4, 1,
        figsize=(15, 12),
        gridspec_kw={"height_ratios": [1, 1, 1, 1.5]},
    )

    event_colors = {
        "earthquake": "tab:purple",
        "slope_collapse": "tab:red",
    }

    for column, channel in enumerate(("BHZ", "BHN", "BHE")):
        axis = axes[column]
        axis.fill_between(
            hours,
            low[:, column],
            high[:, column],
            color="tab:blue",
            alpha=0.65,
            linewidth=0,
        )

        for trial in trials:
            start_h = float(trial["arrival_s"]) / 3600.0
            end_h = (
                float(trial["arrival_s"])
                + float(trial["event_duration_s"])
            ) / 3600.0
            axis.axvspan(
                start_h,
                end_h,
                color=event_colors[trial["event_type"]],
                alpha=0.18,
            )

        axis.set_ylabel(f"{channel}\nvelocity")
        axis.grid(True, alpha=0.2)

    axis = axes[3]
    for row_index, result in enumerate(plotted_candidates):
        bars = []
        for candidate in result["candidates"]:
            start_h = (
                UTCDateTime(candidate["start_utc"])
                - prepared.start_utc
            ) / 3600.0
            end_h = (
                UTCDateTime(candidate["end_utc"])
                - prepared.start_utc
            ) / 3600.0
            if end_h > start_h:
                bars.append((start_h, end_h - start_h))

        axis.broken_barh(
            bars,
            (row_index + 0.05, 0.32),
            facecolors="tab:blue",
            alpha=0.8,
        )

        # Colored strips show the labeled injected event durations.
        for trial in trials:
            start_h = float(trial["arrival_s"]) / 3600.0
            width_h = float(trial["event_duration_s"]) / 3600.0
            axis.broken_barh(
                [(start_h, width_h)],
                (row_index + 0.48, 0.18),
                facecolors=event_colors[trial["event_type"]],
                alpha=0.75,
            )

    labels = [
        f"ON {r['on']:.3f}, OFF {r['off']:.3f}"
        for r in plotted_candidates
    ]
    axis.set_yticks(
        [i + 0.35 for i in range(len(labels))],
        labels,
    )
    axis.set_ylim(0, len(labels))
    axis.set_xlim(0, 24)
    axis.set_xlabel("Hours from start of UTC day")
    axis.set_title("Method C candidate intervals and injected durations")
    axis.grid(True, axis="x", alpha=0.2)

    for waveform_axis in axes[:3]:
        waveform_axis.set_xlim(0, 24)

    axes[0].legend(
        handles=[
            Patch(
                facecolor="tab:blue",
                alpha=0.65,
                label="Injected recording envelope",
            ),
            Patch(
                facecolor="tab:purple",
                alpha=0.25,
                label="Earthquake sample duration",
            ),
            Patch(
                facecolor="tab:red",
                alpha=0.25,
                label="Slope-collapse sample duration",
            ),
        ],
        loc="upper right",
        fontsize=8,
    )

    fig.suptitle(f"KKN 2021-01-12, Method C, target SNR={TARGET_SNR_DB:g} dB")
    fig.tight_layout()
    plt.show()


def main():
    inventory = grid.prep.read_inventory(
        str(grid.prep.INVENTORY_FILE)
    )
    prepared = grid.prep.prepare_recording(
        day_start_utc=grid.DAY_START_UTC,
        inventory=inventory,
        blocks=grid.prep.load_blocks(),
        data_dir=grid.prep.DAILY_DATA_DIR,
        padding_s=grid.PADDING_S,
    )

    templates = grid.load_templates()
    schedule = grid.build_schedule(
        templates,
        len(prepared.data),
        prepared.sampling_rate_hz,
    )
    injected, trials = grid.make_injected_day(
        prepared.data,
        schedule,
        TARGET_SNR_DB,
        prepared.sampling_rate_hz,
    )

    scored_hours = (
        len(prepared.data) / prepared.sampling_rate_hz
        - grid.SCORE_START_S
    ) / 3600.0

    setting_rows = []
    trial_rows = []
    plotted_candidates = []

    threshold_pairs = [
        (BASE_ON * on_scale, BASE_OFF * off_scale)
        for on_scale, off_scale in itertools.product(
            THRESHOLD_SCALES,
            THRESHOLD_SCALES,
        )
    ]

    for on, off in threshold_pairs:
        if not 0 < off < on:
            raise ValueError(f"Invalid ON/OFF pair: {on}, {off}")

        baseline_candidates = detect_c(
            prepared.data, prepared, on, off
        )
        injected_candidates = detect_c(
            injected, prepared, on, off
        )

        hit_count = 0
        new_hit_count = 0
        coverage_values = []

        for trial in trials:
            event_start = prepared.start_utc + float(trial["arrival_s"])
            event_end = (
                event_start + float(trial["event_duration_s"])
            )

            baseline_hit = interval_hit(
                baseline_candidates,
                event_start,
                event_end,
            )
            injected_hit = interval_hit(
                injected_candidates,
                event_start,
                event_end,
            )
            coverage = duration_coverage_pct(
                injected_candidates,
                event_start,
                event_end,
            )
            baseline_coverage = duration_coverage_pct(
                baseline_candidates,
                event_start,
                event_end,
            )

            hit_count += int(injected_hit)
            new_hit_count += int(injected_hit and not baseline_hit)
            coverage_values.append(coverage)

            trial_rows.append(
                {
                    "method": "C",
                    "target_snr_db": TARGET_SNR_DB,
                    "on": on,
                    "off": off,
                    "trial": trial["trial"],
                    "recording_id": trial["recording_id"],
                    "event_type": trial["event_type"],
                    "event_duration_s": trial["event_duration_s"],
                    "baseline_hit": baseline_hit,
                    "injected_hit": injected_hit,
                    "new_hit": injected_hit and not baseline_hit,
                    "baseline_coverage_pct": baseline_coverage,
                    "injected_coverage_pct": coverage,
                }
            )

        setting_rows.append(
            {
                "method": "C",
                "target_snr_db": TARGET_SNR_DB,
                "sta_s": STA_S,
                "lta_s": LTA_S,
                "low_hz": LOW_HZ,
                "high_hz": HIGH_HZ,
                "on": on,
                "off": off,
                "merge_gap_s": MERGE_GAP_S,
                "injections_tested": len(trials),
                "injected_window_hits": hit_count,
                "misses": len(trials) - hit_count,
                "new_hits": new_hit_count,
                "mean_duration_coverage_pct": float(
                    np.mean(coverage_values)
                ),
                "baseline_candidates": len(baseline_candidates),
                "baseline_candidates_per_hour": (
                    len(baseline_candidates) / scored_hours
                ),
                "injected_candidates": len(injected_candidates),
                "injected_candidates_per_hour": (
                    len(injected_candidates) / scored_hours
                ),
            }
        )

        plotted_candidates.append(
            {
                "on": on,
                "off": off,
                "candidates": injected_candidates,
            }
        )

        print(
            f"ON={on:.3f}, OFF={off:.3f}: "
            f"hits={hit_count}/{len(trials)}, "
            f"new={new_hit_count}/{len(trials)}, "
            f"mean duration covered="
            f"{np.mean(coverage_values):.1f}%, "
            f"baseline candidates/h="
            f"{len(baseline_candidates) / scored_hours:.2f}",
            flush=True,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    snr_label = f"{TARGET_SNR_DB:g}".replace("-", "m").replace(".", "p")
    settings_path = (
        OUTPUT_DIR / f"method_C_threshold_summary_snr_{snr_label}.csv"
    )
    trials_path = (
        OUTPUT_DIR / f"method_C_threshold_trials_snr_{snr_label}.csv"
    )

    write_rows(settings_path, setting_rows)
    write_rows(trials_path, trial_rows)

    print(f"\nsettings_csv={settings_path}")
    print(f"trial_detail_csv={trials_path}")
    print("Plots are shown only; no plot files are saved.")

    plot_results(
        prepared,
        injected,
        trials,
        plotted_candidates,
    )


if __name__ == "__main__":
    main()