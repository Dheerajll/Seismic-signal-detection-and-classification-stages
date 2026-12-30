from collections import defaultdict
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]

PREVIOUS_RUN_DIR = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_all_methods_local_grid"
)

TRIALS_CSV = PREVIOUS_RUN_DIR / "injection_trials.csv"
CANDIDATES_CSV = PREVIOUS_RUN_DIR / "candidate_catalogues.csv"

OUTPUT_DIR = PREVIOUS_RUN_DIR / "duration_recovery"
DAY_START_UTC = "2021-01-12T00:00:00Z"

# One leading setting per method, using the previous grid's
# highest-new-hit, then lowest-candidate-rate ranking.
FOCUS_SETTINGS = {
    "A": "A_sta1.5_lta60_on2.990",
    "B": "B_sta2.5_lta45_on2.530",
    "C": "C_sta2.5_lta45_on4.485",
}

# ---------- End editable configuration ----------


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def snr_run_name(snr_db):
    value = float(snr_db)
    return f"snr_{value:g}_db"


def covered_seconds(candidates, event_start, event_end):
    """Return union of candidate time inside the labeled event interval."""
    clipped = []

    for candidate in candidates:
        candidate_start = UTCDateTime(candidate["start_utc"])
        candidate_end = UTCDateTime(candidate["end_utc"])

        overlap_start = max(event_start, candidate_start)
        overlap_end = min(event_end, candidate_end)

        if overlap_end > overlap_start:
            clipped.append((overlap_start, overlap_end))

    if not clipped:
        return 0.0

    clipped.sort(key=lambda interval: interval[0])
    total = 0.0
    current_start, current_end = clipped[0]

    for next_start, next_end in clipped[1:]:
        if next_start <= current_end:
            current_end = max(current_end, next_end)
        else:
            total += current_end - current_start
            current_start, current_end = next_start, next_end

    total += current_end - current_start
    return float(total)


def main():
    trials = read_rows(TRIALS_CSV)
    candidates = read_rows(CANDIDATES_CSV)

    if not trials:
        raise ValueError(f"No injection trials found in {TRIALS_CSV}")

    candidates_by_run = defaultdict(list)
    for candidate in candidates:
        key = (
            candidate["setting_id"],
            candidate["method"],
            candidate["run"],
        )
        candidates_by_run[key].append(candidate)

    day_start = UTCDateTime(DAY_START_UTC)
    trial_results = []

    for trial in trials:
        trial_number = int(trial["trial"])
        snr_db = float(trial["target_snr_db"])
        setting_trials = []

        for method, setting_id in FOCUS_SETTINGS.items():
            # Each setting was tested against the same trial number and SNR.
            baseline = candidates_by_run.get(
                (setting_id, method, "baseline"),
                [],
            )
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

            baseline_fraction = baseline_covered_s / duration_s
            injected_fraction = injected_covered_s / duration_s

            result = {
                "trial": trial_number,
                "recording_id": trial["recording_id"],
                "event_type": trial["event_type"],
                "target_snr_db": snr_db,
                "method": method,
                "setting_id": setting_id,
                "event_duration_s": duration_s,
                "baseline_covered_s": baseline_covered_s,
                "baseline_coverage_pct": 100.0 * baseline_fraction,
                "injected_covered_s": injected_covered_s,
                "injected_coverage_pct": 100.0 * injected_fraction,
                "coverage_change_percentage_points": (
                    100.0 * (injected_fraction - baseline_fraction)
                ),
                "baseline_candidate_overlaps_event": (
                    baseline_covered_s > 0
                ),
                "injected_candidate_overlaps_event": (
                    injected_covered_s > 0
                ),
            }
            trial_results.append(result)
            setting_trials.append(result)

        # The trial CSV has one row per trial/SNR, so all three methods
        # should have contributed one result here.
        if len(setting_trials) != len(FOCUS_SETTINGS):
            raise ValueError(
                f"Trial {trial_number}, SNR {snr_db:g}: "
                "not all methods were processed"
            )

    grouped = defaultdict(list)
    for row in trial_results:
        key = (
            row["method"],
            row["setting_id"],
            row["event_type"],
            row["target_snr_db"],
        )
        grouped[key].append(row)

    summary_rows = []
    for (method, setting_id, event_type, snr_db), rows in sorted(
        grouped.items()
    ):
        baseline_pct = np.asarray(
            [row["baseline_coverage_pct"] for row in rows],
            dtype=float,
        )
        injected_pct = np.asarray(
            [row["injected_coverage_pct"] for row in rows],
            dtype=float,
        )
        gain_pp = np.asarray(
            [
                row["coverage_change_percentage_points"]
                for row in rows
            ],
            dtype=float,
        )

        summary_rows.append(
            {
                "method": method,
                "setting_id": setting_id,
                "event_type": event_type,
                "target_snr_db": snr_db,
                "trial_count": len(rows),
                "baseline_mean_coverage_pct": float(np.mean(baseline_pct)),
                "injected_mean_coverage_pct": float(np.mean(injected_pct)),
                "injected_median_coverage_pct": float(
                    np.median(injected_pct)
                ),
                "injected_p10_coverage_pct": float(
                    np.percentile(injected_pct, 10)
                ),
                "injected_p90_coverage_pct": float(
                    np.percentile(injected_pct, 90)
                ),
                "mean_coverage_change_percentage_points": float(
                    np.mean(gain_pp)
                ),
                "baseline_windows_with_any_coverage": int(
                    np.count_nonzero(baseline_pct > 0)
                ),
                "injected_windows_with_any_coverage": int(
                    np.count_nonzero(injected_pct > 0)
                ),
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trial_path = OUTPUT_DIR / "duration_coverage_by_trial.csv"
    summary_path = OUTPUT_DIR / "duration_coverage_summary.csv"
    plot_path = OUTPUT_DIR / "duration_coverage_by_snr.png"

    with trial_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(trial_results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(trial_results)

    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plot average percentage of the labeled event duration covered.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

    event_types = ("earthquake", "slope_collapse")
    colors = {
        "earthquake": "tab:blue",
        "slope_collapse": "tab:orange",
    }

    for axis, method in zip(axes, ("A", "B", "C")):
        for event_type in event_types:
            rows = [
                row for row in summary_rows
                if row["method"] == method
                and row["event_type"] == event_type
            ]
            rows.sort(key=lambda row: float(row["target_snr_db"]))

            if not rows:
                continue

            axis.plot(
                [float(row["target_snr_db"]) for row in rows],
                [float(row["injected_mean_coverage_pct"]) for row in rows],
                marker="o",
                color=colors[event_type],
                label=f"{event_type}: injected",
            )
            axis.plot(
                [float(row["target_snr_db"]) for row in rows],
                [float(row["baseline_mean_coverage_pct"]) for row in rows],
                marker="x",
                linestyle="--",
                color=colors[event_type],
                alpha=0.75,
                label=f"{event_type}: original day",
            )

        axis.set_title(f"Method {method}")
        axis.set_xlabel("Target SNR (dB)")
        axis.set_xticks((-6, 0, 6, 12))
        axis.grid(True, alpha=0.25)

    axes[0].set_ylabel("Mean labeled event duration covered (%)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Candidate coverage of injected event durations")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.show()

    print("Injection duration coverage review PASS")
    print(f"input_trials_csv={TRIALS_CSV}")
    print(f"input_candidates_csv={CANDIDATES_CSV}")
    print(f"trial_detail_csv={trial_path}")
    print(f"summary_csv={summary_path}")
    print(f"plot={plot_path}")

    print("\nMean injected-event duration covered by method:")
    for row in summary_rows:
        print(
            f"{row['method']} {row['event_type']} "
            f"{float(row['target_snr_db']):g} dB: "
            f"mean={float(row['injected_mean_coverage_pct']):.1f}%, "
            f"median={float(row['injected_median_coverage_pct']):.1f}%, "
            f"original-day mean="
            f"{float(row['baseline_mean_coverage_pct']):.1f}%"
        )


if __name__ == "__main__":
    main()