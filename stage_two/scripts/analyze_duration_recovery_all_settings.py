from collections import defaultdict
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from obspy import UTCDateTime


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"

PREVIOUS_RUN_DIR = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_all_methods_local_grid"
)

TRIALS_CSV = PREVIOUS_RUN_DIR / "injection_trials.csv"
CANDIDATES_CSV = PREVIOUS_RUN_DIR / "candidate_catalogues.csv"
SETTINGS_CSV = PREVIOUS_RUN_DIR / "settings.csv"

OUTPUT_DIR = PREVIOUS_RUN_DIR / "duration_recovery_all_settings"

DAY_START_UTC = "2021-01-12T00:00:00Z"
PLOT_SNR_DB = 6.0
PLOT_BIN_SECONDS = 10.0

# ---------- End editable configuration ----------


sys.path.insert(0, str(SCRIPTS_DIR))

# Reuse the same preparation, template, schedule, and injection functions
# from the previous grid script so the plotted day matches that experiment.
import test_paired_local_injection_grid as grid


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def snr_run_name(snr_db):
    return f"snr_{float(snr_db):g}_db"


def covered_seconds(candidates, event_start, event_end):
    """Measure candidate coverage inside the labeled event interval."""
    overlaps = []

    for candidate in candidates:
        start = UTCDateTime(candidate["start_utc"])
        end = UTCDateTime(candidate["end_utc"])

        clipped_start = max(start, event_start)
        clipped_end = min(end, event_end)
        if clipped_end > clipped_start:
            overlaps.append((clipped_start, clipped_end))

    if not overlaps:
        return 0.0

    overlaps.sort(key=lambda pair: pair[0])
    total = 0.0
    current_start, current_end = overlaps[0]

    for next_start, next_end in overlaps[1:]:
        if next_start <= current_end:
            current_end = max(current_end, next_end)
        else:
            total += current_end - current_start
            current_start, current_end = next_start, next_end

    total += current_end - current_start
    return float(total)


def score_all_settings(trials, settings, candidates):
    candidates_by_run = defaultdict(list)

    for candidate in candidates:
        key = (
            candidate["setting_id"],
            candidate["method"],
            candidate["run"],
        )
        candidates_by_run[key].append(candidate)

    day_start = UTCDateTime(DAY_START_UTC)
    scored_hours = (86400.0 - grid.SCORE_START_S) / 3600.0
    detail_rows = []

    for setting in settings:
        setting_id = setting["setting_id"]
        method = setting["method"]

        baseline = candidates_by_run.get(
            (setting_id, method, "baseline"),
            [],
        )
        baseline_rate = len(baseline) / scored_hours

        for trial in trials:
            snr_db = float(trial["target_snr_db"])
            injected = candidates_by_run.get(
                (setting_id, method, snr_run_name(snr_db)),
                [],
            )

            event_start = day_start + float(trial["arrival_s"])
            event_end = (
                event_start + float(trial["event_duration_s"])
            )
            duration_s = event_end - event_start

            baseline_covered_s = covered_seconds(
                baseline, event_start, event_end
            )
            injected_covered_s = covered_seconds(
                injected, event_start, event_end
            )

            baseline_pct = 100.0 * baseline_covered_s / duration_s
            injected_pct = 100.0 * injected_covered_s / duration_s

            detail_rows.append(
                {
                    "setting_id": setting_id,
                    "method": method,
                    "anchor": setting.get("anchor", ""),
                    "is_anchor": setting.get("is_anchor", ""),
                    "sta_s": setting["sta_s"],
                    "lta_s": setting["lta_s"],
                    "low_hz": setting["low_hz"],
                    "high_hz": setting["high_hz"],
                    "on": setting["on"],
                    "off": setting["off"],
                    "merge_gap_s": setting["merge_gap_s"],
                    "recording_id": trial["recording_id"],
                    "event_type": trial["event_type"],
                    "trial": trial["trial"],
                    "target_snr_db": snr_db,
                    "event_duration_s": duration_s,
                    "baseline_coverage_pct": baseline_pct,
                    "injected_coverage_pct": injected_pct,
                    "coverage_gain_percentage_points": (
                        injected_pct - baseline_pct
                    ),
                    "baseline_candidates_per_hour": baseline_rate,
                }
            )

    return detail_rows


def summarize_settings(detail_rows):
    grouped = defaultdict(list)

    for row in detail_rows:
        key = (
            row["setting_id"],
            row["method"],
            row["event_type"],
            float(row["target_snr_db"]),
        )
        grouped[key].append(row)

    by_group = []
    for (setting_id, method, event_type, snr_db), rows in sorted(
        grouped.items()
    ):
        injected = np.asarray(
            [float(row["injected_coverage_pct"]) for row in rows]
        )
        baseline = np.asarray(
            [float(row["baseline_coverage_pct"]) for row in rows]
        )
        gain = np.asarray(
            [float(row["coverage_gain_percentage_points"]) for row in rows]
        )

        by_group.append(
            {
                "setting_id": setting_id,
                "method": method,
                "event_type": event_type,
                "target_snr_db": snr_db,
                "trial_count": len(rows),
                "mean_injected_coverage_pct": float(np.mean(injected)),
                "median_injected_coverage_pct": float(np.median(injected)),
                "p10_injected_coverage_pct": float(
                    np.percentile(injected, 10)
                ),
                "p90_injected_coverage_pct": float(
                    np.percentile(injected, 90)
                ),
                "mean_baseline_coverage_pct": float(np.mean(baseline)),
                "mean_coverage_gain_percentage_points": float(
                    np.mean(gain)
                ),
            }
        )

    overall_groups = defaultdict(list)
    for row in by_group:
        overall_groups[(row["setting_id"], row["method"])].append(row)

    overall = []
    for (setting_id, method), rows in overall_groups.items():
        matching_details = [
            row for row in detail_rows
            if row["setting_id"] == setting_id
            and row["method"] == method
        ]

        first = matching_details[0]
        overall.append(
            {
                "setting_id": setting_id,
                "method": method,
                "anchor": first["anchor"],
                "is_anchor": first["is_anchor"],
                "sta_s": first["sta_s"],
                "lta_s": first["lta_s"],
                "low_hz": first["low_hz"],
                "high_hz": first["high_hz"],
                "on": first["on"],
                "off": first["off"],
                "merge_gap_s": first["merge_gap_s"],
                "baseline_candidates_per_hour": float(
                    first["baseline_candidates_per_hour"]
                ),
                # Equal-weight the eight event-type/SNR groups.
                "mean_injected_coverage_pct": float(
                    np.mean(
                        [
                            row["mean_injected_coverage_pct"]
                            for row in rows
                        ]
                    )
                ),
                "mean_baseline_coverage_pct": float(
                    np.mean(
                        [
                            row["mean_baseline_coverage_pct"]
                            for row in rows
                        ]
                    )
                ),
                "mean_coverage_gain_percentage_points": float(
                    np.mean(
                        [
                            row["mean_coverage_gain_percentage_points"]
                            for row in rows
                        ]
                    )
                ),
            }
        )

    # Rank duration settings by average added duration coverage,
    # then absolute injected coverage, then fewer baseline candidates.
    for method in ("A", "B", "C"):
        method_rows = [row for row in overall if row["method"] == method]
        method_rows.sort(
            key=lambda row: (
                -row["mean_coverage_gain_percentage_points"],
                -row["mean_injected_coverage_pct"],
                row["baseline_candidates_per_hour"],
            )
        )

        for rank, row in enumerate(method_rows, start=1):
            row["duration_rank_within_method"] = rank

    overall.sort(
        key=lambda row: (
            row["method"],
            int(row["duration_rank_within_method"]),
        )
    )

    return by_group, overall


def prepare_injected_plot_day():
    inventory = grid.prep.read_inventory(str(grid.prep.INVENTORY_FILE))
    blocks = grid.prep.load_blocks()

    prepared = grid.prep.prepare_recording(
        day_start_utc=DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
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
        PLOT_SNR_DB,
        prepared.sampling_rate_hz,
    )

    return prepared, injected, trials


def save_injected_day_plot(prepared, injected, trials, output_path):
    fs = prepared.sampling_rate_hz
    bin_samples = round(PLOT_BIN_SECONDS * fs)
    n_bins = len(injected) // bin_samples

    trimmed = injected[:n_bins * bin_samples]
    envelope = trimmed.reshape(n_bins, bin_samples, 3)
    minimum = np.min(envelope, axis=1)
    maximum = np.max(envelope, axis=1)
    hours = (
        np.arange(n_bins) * PLOT_BIN_SECONDS
        + PLOT_BIN_SECONDS / 2
    ) / 3600.0

    colors = {
        "earthquake": "tab:blue",
        "slope_collapse": "tab:orange",
    }

    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True)

    for column, (axis, channel) in enumerate(
        zip(axes, ("BHZ", "BHN", "BHE"))
    ):
        axis.fill_between(
            hours,
            minimum[:, column],
            maximum[:, column],
            alpha=0.65,
            linewidth=0,
            color="tab:blue",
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
                color=colors[trial["event_type"]],
                alpha=0.18,
            )

        axis.set_ylabel(f"{channel}\nvelocity (m/s)")
        axis.grid(True, alpha=0.2)

    axes[-1].set_xlabel("Hours from start of UTC day")
    axes[-1].set_xlim(0, 24)

    legend_items = [
        Patch(facecolor="tab:blue", alpha=0.65, label="Injected recording envelope"),
        Patch(facecolor="tab:blue", alpha=0.2, label="Earthquake sample interval"),
        Patch(facecolor="tab:orange", alpha=0.2, label="Slope-collapse sample interval"),
    ]
    axes[0].legend(handles=legend_items, loc="upper right")

    fig.suptitle(
        f"KKN full day with injected samples, "
        f"target SNR={PLOT_SNR_DB:g} dB"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_candidate_timeline(
    candidates,
    trials,
    best_settings,
    output_path,
):
    day_start = UTCDateTime(DAY_START_UTC)
    run_name = snr_run_name(PLOT_SNR_DB)

    method_colors = {
        "A": "tab:blue",
        "B": "tab:orange",
        "C": "tab:green",
    }
    event_colors = {
        "earthquake": "tab:purple",
        "slope_collapse": "tab:red",
    }

    fig, axis = plt.subplots(figsize=(15, 6))

    for row_index, method in enumerate(("A", "B", "C")):
        setting_id = best_settings[method]["setting_id"]
        method_candidates = [
            candidate for candidate in candidates
            if candidate["setting_id"] == setting_id
            and candidate["method"] == method
            and candidate["run"] == run_name
        ]

        bars = []
        for candidate in method_candidates:
            start_h = (
                UTCDateTime(candidate["start_utc"]) - day_start
            ) / 3600.0
            end_h = (
                UTCDateTime(candidate["end_utc"]) - day_start
            ) / 3600.0
            if end_h > start_h:
                bars.append((start_h, end_h - start_h))

        axis.broken_barh(
            bars,
            (row_index + 0.05, 0.30),
            facecolors=method_colors[method],
            alpha=0.8,
        )

        for trial in trials:
            start_h = float(trial["arrival_s"]) / 3600.0
            width_h = float(trial["event_duration_s"]) / 3600.0
            axis.broken_barh(
                [(start_h, width_h)],
                (row_index + 0.48, 0.22),
                facecolors=event_colors[trial["event_type"]],
                alpha=0.75,
            )

    axis.set_yticks(
        [0.37, 1.37, 2.37],
        [
            f"A: {best_settings['A']['setting_id']}",
            f"B: {best_settings['B']['setting_id']}",
            f"C: {best_settings['C']['setting_id']}",
        ],
    )
    axis.set_xlim(0, 24)
    axis.set_ylim(0, 3)
    axis.set_xlabel("Hours from start of UTC day")
    axis.set_title(
        f"Candidate intervals and injected event durations "
        f"at SNR={PLOT_SNR_DB:g} dB"
    )
    axis.grid(True, axis="x", alpha=0.25)

    legend_items = [
        Patch(facecolor="tab:blue", label="Method A candidate intervals"),
        Patch(facecolor="tab:orange", label="Method B candidate intervals"),
        Patch(facecolor="tab:green", label="Method C candidate intervals"),
        Patch(facecolor="tab:purple", label="Earthquake labeled duration"),
        Patch(facecolor="tab:red", label="Slope-collapse labeled duration"),
    ]
    axis.legend(handles=legend_items, loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    trials = read_rows(TRIALS_CSV)
    candidates = read_rows(CANDIDATES_CSV)
    settings = read_rows(SETTINGS_CSV)

    detail_rows = score_all_settings(trials, settings, candidates)
    group_rows, overall_rows = summarize_settings(detail_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detail_path = OUTPUT_DIR / "duration_coverage_all_trials.csv"
    group_path = OUTPUT_DIR / "duration_coverage_by_type_snr.csv"
    overall_path = OUTPUT_DIR / "duration_settings_ranked.csv"
    waveform_plot_path = OUTPUT_DIR / "injected_day_selected_snr.png"
    candidate_plot_path = OUTPUT_DIR / "candidate_timestamps_selected_snr.png"

    write_rows(detail_path, detail_rows)
    write_rows(group_path, group_rows)
    write_rows(overall_path, overall_rows)

    best_settings = {}
    for method in ("A", "B", "C"):
        best_settings[method] = next(
            row for row in overall_rows
            if row["method"] == method
            and int(row["duration_rank_within_method"]) == 1
        )

    prepared, injected, plot_trials = prepare_injected_plot_day()
    save_injected_day_plot(
        prepared,
        injected,
        plot_trials,
        waveform_plot_path,
    )
    save_candidate_timeline(
        candidates,
        plot_trials,
        best_settings,
        candidate_plot_path,
    )

    print("All-setting duration review PASS")
    print(f"settings_reviewed={len(settings)}")
    print(f"plot_snr_db={PLOT_SNR_DB:g}")
    print(f"detail_csv={detail_path}")
    print(f"by_type_snr_csv={group_path}")
    print(f"ranked_settings_csv={overall_path}")
    print(f"injected_day_plot={waveform_plot_path}")
    print(f"candidate_timestamp_plot={candidate_plot_path}")

    print("\nHighest duration-coverage-gain setting per method:")
    for method in ("A", "B", "C"):
        row = best_settings[method]
        print(
            f"{method}: {row['setting_id']}, "
            f"mean injected coverage="
            f"{float(row['mean_injected_coverage_pct']):.2f}%, "
            f"mean coverage gain="
            f"{float(row['mean_coverage_gain_percentage_points']):.2f} "
            f"percentage points, "
            f"baseline candidates/hour="
            f"{float(row['baseline_candidates_per_hour']):.3f}"
        )


if __name__ == "__main__":
    main()