from collections import defaultdict
import csv
from pathlib import Path
from datetime import datetime, timezone

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


STAGE_TWO = Path(__file__).resolve().parents[1]
RUN_DIR = (
    STAGE_TWO / "outputs/detector_tests/injection_recovery"
    / "20210112_lta_update_comparison_v1"
)
SUMMARY_CSV = RUN_DIR / "event_summary.csv"
CANDIDATES_CSV = RUN_DIR / "candidate_catalogues.csv"

DAY_START = datetime(2021, 1, 12, tzinfo=timezone.utc)
SCORE_START_S = 120.0
DAY_END_S = 24.0 * 3600.0
SCORED_HOURS = (DAY_END_S - SCORE_START_S) / 3600.0

METHODS = ("A", "B", "C")
POLICIES = ("rolling", "frozen", "partial_bleed")
SNRS = (0.0, 6.0)
EVENT_TYPES = ("earthquake", "slope_collapse")
COLORS = {
    "rolling": "tab:blue",
    "frozen": "tab:red",
    "partial_bleed": "tab:green",
}


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def seconds_from_midnight(text):
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return (value - DAY_START).total_seconds()


def intervals_for(candidates, start_s, end_s):
    intervals = []
    for row in candidates:
        left = max(start_s, seconds_from_midnight(row["start_utc"]))
        right = min(end_s, seconds_from_midnight(row["end_utc"]))
        if right > left:
            intervals.append((left, right))
    return intervals


def union_seconds(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    total = 0.0
    left, right = intervals[0]
    for next_left, next_right in intervals[1:]:
        if next_left <= right:
            right = max(right, next_right)
        else:
            total += right - left
            left, right = next_left, next_right
    return total + right - left


def hit_in_event_window(candidates, trial):
    # Matches the paired injection workflow's event window:
    # 5 s lead before arrival and 20 s after the labeled end.
    start = float(trial["arrival_s"]) - 5.0
    end = (
        float(trial["arrival_s"])
        + float(trial["event_duration_s"])
        + 20.0
    )
    return any(
        seconds_from_midnight(c["start_utc"]) <= end
        and seconds_from_midnight(c["end_utc"]) >= start
        for c in candidates
    )


def hourly_start_counts(candidates):
    counts = np.zeros(24, dtype=int)
    for row in candidates:
        start_s = seconds_from_midnight(row["start_utc"])
        if SCORE_START_S <= start_s < DAY_END_S:
            counts[int(start_s // 3600)] += 1
    return counts


def main():
    trials = read_rows(SUMMARY_CSV)
    all_candidates = read_rows(CANDIDATES_CSV)

    by_run = defaultdict(list)
    for candidate in all_candidates:
        key = (
            candidate["method"],
            candidate["policy"],
            candidate["run"],
        )
        by_run[key].append(candidate)

    summaries = {}
    print("Full-day candidate activity and event-duration recovery")
    print(
        "method policy       SNR  baseline starts/h  injected starts/h  "
        "baseline occupied%  injected occupied%  "
        "hits baseline->injected  new hits  mean coverage baseline->injected"
    )

    for method in METHODS:
        for policy in POLICIES:
            baseline = by_run[(method, policy, "baseline")]
            base_occ = 100.0 * union_seconds(
                intervals_for(baseline, SCORE_START_S, DAY_END_S)
            ) / (DAY_END_S - SCORE_START_S)

            for snr in SNRS:
                run_name = f"snr_{snr:g}_db"
                injected = by_run[(method, policy, run_name)]
                inj_occ = 100.0 * union_seconds(
                    intervals_for(injected, SCORE_START_S, DAY_END_S)
                ) / (DAY_END_S - SCORE_START_S)

                selected_trials = [
                    t for t in trials
                    if t["method"] == method
                    and t["policy"] == policy
                    and float(t["target_snr_db"]) == snr
                ]

                base_coverages = []
                inj_coverages = []
                base_hits = 0
                inj_hits = 0
                new_hits = 0

                for trial in selected_trials:
                    event_start = float(trial["arrival_s"])
                    event_end = (
                        event_start + float(trial["event_duration_s"])
                    )
                    duration = event_end - event_start

                    base_coverage = 100.0 * union_seconds(
                        intervals_for(baseline, event_start, event_end)
                    ) / duration
                    inj_coverage = 100.0 * union_seconds(
                        intervals_for(injected, event_start, event_end)
                    ) / duration
                    base_coverages.append(base_coverage)
                    inj_coverages.append(inj_coverage)

                    base_hit = hit_in_event_window(baseline, trial)
                    inj_hit = hit_in_event_window(injected, trial)
                    base_hits += int(base_hit)
                    inj_hits += int(inj_hit)
                    new_hits += int(inj_hit and not base_hit)

                mean_base = float(np.mean(base_coverages))
                mean_inj = float(np.mean(inj_coverages))
                summaries[(method, policy, snr)] = {
                    "baseline_coverage": mean_base,
                    "injected_coverage": mean_inj,
                    "baseline_hits": base_hits,
                    "injected_hits": inj_hits,
                    "new_hits": new_hits,
                }

                print(
                    f"{method:>2} {policy:>13} {snr:>5.0f} "
                    f"{len(baseline) / SCORED_HOURS:>17.3f} "
                    f"{len(injected) / SCORED_HOURS:>17.3f} "
                    f"{base_occ:>19.2f} {inj_occ:>18.2f} "
                    f"{base_hits}/{len(selected_trials)} -> "
                    f"{inj_hits}/{len(selected_trials):<2} "
                    f"{new_hits:>8}/{len(selected_trials):<2} "
                    f"{mean_base:>8.1f}% -> {mean_inj:.1f}%"
                )

    # Per-event details, so the three templates remain visible separately.
    print("\nPer-event results:")
    print(
        "method policy       SNR recording  hit baseline->injected  "
        "coverage baseline->injected"
    )
    for trial in trials:
        method = trial["method"]
        policy = trial["policy"]
        snr = float(trial["target_snr_db"])
        baseline = by_run[(method, policy, "baseline")]
        injected = by_run[(method, policy, f"snr_{snr:g}_db")]
        event_start = float(trial["arrival_s"])
        event_end = event_start + float(trial["event_duration_s"])
        duration = event_end - event_start

        base_pct = 100.0 * union_seconds(
            intervals_for(baseline, event_start, event_end)
        ) / duration
        inj_pct = 100.0 * union_seconds(
            intervals_for(injected, event_start, event_end)
        ) / duration
        base_hit = hit_in_event_window(baseline, trial)
        inj_hit = hit_in_event_window(injected, trial)

        print(
            f"{method:>2} {policy:>13} {snr:>5.0f} "
            f"{trial['recording_id']:>9} "
            f"{int(base_hit)} -> {int(inj_hit)} "
            f"{base_pct:>7.1f}% -> {inj_pct:.1f}%"
        )

    # Plot 1: candidate starts per hour across all 24 hours.
    fig1, axes1 = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    hours = np.arange(24)

    for i, method in enumerate(METHODS):
        for j, policy in enumerate(POLICIES):
            axis = axes1[i, j]
            baseline = by_run[(method, policy, "baseline")]
            axis.plot(
                hours, hourly_start_counts(baseline),
                color="black", marker=".", label="baseline day",
            )
            for snr in SNRS:
                injected = by_run[
                    (method, policy, f"snr_{snr:g}_db")
                ]
                axis.plot(
                    hours, hourly_start_counts(injected),
                    marker=".", label=f"injected {snr:g} dB",
                )
            axis.set_title(f"Method {method} — {policy}")
            axis.grid(True, alpha=0.25)
            axis.set_xticks((0, 4, 8, 12, 16, 20, 23))

    for axis in axes1[-1]:
        axis.set_xlabel("Hour of 2021-01-12 UTC")
    for axis in axes1[:, 0]:
        axis.set_ylabel("Candidate starts in hour")
    axes1[0, 0].legend(fontsize=8)
    fig1.suptitle("Whole-day candidate-start activity")
    fig1.tight_layout()

    # Plot 2: mean duration coverage; dashed is baseline, solid is injected.
    fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)

    for i, event_type in enumerate(EVENT_TYPES):
        for j, method in enumerate(METHODS):
            axis = axes2[i, j]
            matching_trials = [
                t for t in trials
                if t["event_type"] == event_type and t["method"] == method
            ]
            for policy in POLICIES:
                base_values = []
                inj_values = []
                for snr in SNRS:
                    rows = [
                        t for t in matching_trials
                        if t["policy"] == policy
                        and float(t["target_snr_db"]) == snr
                    ]
                    base_values.append(float(np.mean([
                        summaries[(method, policy, snr)]["baseline_coverage"]
                        for _ in rows
                    ])))
                    inj_values.append(
                        summaries[(method, policy, snr)]["injected_coverage"]
                    )

                color = COLORS[policy]
                axis.plot(
                    SNRS, base_values, linestyle="--", marker="x",
                    color=color,
                )
                axis.plot(
                    SNRS, inj_values, linestyle="-", marker="o",
                    color=color,
                )

            axis.set_title(f"Method {method} — {event_type}")
            axis.set_xticks(SNRS)
            axis.grid(True, alpha=0.25)

    for axis in axes2[-1]:
        axis.set_xlabel("Target SNR (dB)")
    for axis in axes2[:, 0]:
        axis.set_ylabel("Mean labeled duration covered (%)")

    legend = [
        Line2D([0], [0], color=COLORS[p], lw=2, label=p)
        for p in POLICIES
    ]
    legend += [
        Line2D([0], [0], color="black", linestyle="--", marker="x",
               label="baseline day"),
        Line2D([0], [0], color="black", linestyle="-", marker="o",
               label="injected day"),
    ]
    fig2.legend(handles=legend, loc="lower center", ncol=5)
    fig2.suptitle("Event-duration coverage by method and LTA policy")
    fig2.tight_layout(rect=(0, 0.07, 1, 0.95))

    # Display only. No CSV, image, or other result files are written.
    plt.show()


if __name__ == "__main__":
    main()