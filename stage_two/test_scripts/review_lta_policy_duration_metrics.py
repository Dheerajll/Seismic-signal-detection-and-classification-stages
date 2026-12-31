from collections import defaultdict
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
RUN_DIR = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_lta_update_comparison_v1"
)
SUMMARY_CSV = RUN_DIR / "event_summary.csv"
CANDIDATES_CSV = RUN_DIR / "candidate_catalogues.csv"
DAY_START_UTC = "2021-01-12T00:00:00Z"

METHODS = ("A", "B", "C")
POLICIES = ("rolling", "frozen", "partial_bleed")
EVENT_TYPES = ("earthquake", "slope_collapse")
POLICY_COLORS = {
    "rolling": "tab:blue",
    "frozen": "tab:red",
    "partial_bleed": "tab:green",
}


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def covered_seconds(candidates, event_start, event_end):
    """Union of candidate intervals clipped to the labeled event window."""
    clipped = []

    for candidate in candidates:
        cstart = UTCDateTime(candidate["start_utc"])
        cend = UTCDateTime(candidate["end_utc"])
        left = max(event_start, cstart)
        right = min(event_end, cend)
        if right > left:
            clipped.append((left, right))

    if not clipped:
        return 0.0

    clipped.sort(key=lambda interval: interval[0])
    total = 0.0
    left, right = clipped[0]

    for next_left, next_right in clipped[1:]:
        if next_left <= right:
            right = max(right, next_right)
        else:
            total += right - left
            left, right = next_left, next_right

    return float(total + (right - left))


def main():
    summary_rows = read_rows(SUMMARY_CSV)
    candidate_rows = read_rows(CANDIDATES_CSV)

    if not summary_rows:
        raise ValueError(f"No event rows in {SUMMARY_CSV}")

    candidates_by_run = defaultdict(list)
    for row in candidate_rows:
        key = (row["method"], row["policy"], row["run"])
        candidates_by_run[key].append(row)

    day_start = UTCDateTime(DAY_START_UTC)
    trial_metrics = []

    for trial in summary_rows:
        method = trial["method"]
        policy = trial["policy"]
        snr_db = float(trial["target_snr_db"])
        run_name = f"snr_{snr_db:g}_db"

        baseline = candidates_by_run.get(
            (method, policy, "baseline"), []
        )
        injected = candidates_by_run.get(
            (method, policy, run_name), []
        )

        event_start = day_start + float(trial["arrival_s"])
        event_end = event_start + float(trial["event_duration_s"])
        duration_s = event_end - event_start

        baseline_covered_s = covered_seconds(
            baseline, event_start, event_end
        )
        injected_covered_s = covered_seconds(
            injected, event_start, event_end
        )
        baseline_pct = 100.0 * baseline_covered_s / duration_s
        injected_pct = 100.0 * injected_covered_s / duration_s

        trial_metrics.append({
            "method": method,
            "policy": policy,
            "recording_id": trial["recording_id"],
            "event_type": trial["event_type"],
            "target_snr_db": snr_db,
            "event_duration_s": duration_s,
            "baseline_coverage_pct": baseline_pct,
            "injected_coverage_pct": injected_pct,
            "coverage_gain_pp": injected_pct - baseline_pct,
            "baseline_any_coverage": baseline_covered_s > 0,
            "injected_any_coverage": injected_covered_s > 0,
            "baseline_candidates_per_hour": float(
                trial["baseline_candidates_per_hour"]
            ),
        })

    grouped = defaultdict(list)
    for row in trial_metrics:
        key = (
            row["method"],
            row["policy"],
            row["event_type"],
            row["target_snr_db"],
        )
        grouped[key].append(row)

    report = {}
    print("Event-duration coverage by method, LTA policy, type, and SNR")
    print(
        "method policy event_type SNR  n  baseline_mean%  "
        "injected_mean%  injected_median%  injected_p10–p90%  "
        "mean_gain_pp  any_coverage  baseline_candidates/hour"
    )

    for key in sorted(grouped):
        method, policy, event_type, snr_db = key
        rows = grouped[key]

        baseline = np.asarray(
            [r["baseline_coverage_pct"] for r in rows], dtype=float
        )
        injected = np.asarray(
            [r["injected_coverage_pct"] for r in rows], dtype=float
        )
        gains = np.asarray(
            [r["coverage_gain_pp"] for r in rows], dtype=float
        )
        base_rate = float(np.mean([
            r["baseline_candidates_per_hour"] for r in rows
        ]))
        any_coverage = sum(r["injected_any_coverage"] for r in rows)

        report[key] = {
            "n": len(rows),
            "baseline_mean": float(np.mean(baseline)),
            "injected_mean": float(np.mean(injected)),
            "injected_median": float(np.median(injected)),
            "injected_p10": float(np.percentile(injected, 10)),
            "injected_p90": float(np.percentile(injected, 90)),
            "gain_mean": float(np.mean(gains)),
            "any_coverage": any_coverage,
            "baseline_rate": base_rate,
        }

        print(
            f"{method:>2} {policy:>13} {event_type:>14} "
            f"{snr_db:>4.0f} {len(rows):>2} "
            f"{np.mean(baseline):>14.1f} "
            f"{np.mean(injected):>15.1f} "
            f"{np.median(injected):>17.1f} "
            f"{np.percentile(injected, 10):>7.1f}–"
            f"{np.percentile(injected, 90):<7.1f} "
            f"{np.mean(gains):>12.1f} "
            f"{any_coverage:>5}/{len(rows):<2} "
            f"{base_rate:>28.3f}"
        )

    # Display-only plot: no savefig call and no output files.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)

    for row_index, event_type in enumerate(EVENT_TYPES):
        for col_index, method in enumerate(METHODS):
            axis = axes[row_index, col_index]

            for policy in POLICIES:
                color = POLICY_COLORS[policy]
                for run_kind, style, marker in (
                    ("baseline_mean", "--", "x"),
                    ("injected_mean", "-", "o"),
                ):
                    points = []
                    for snr_db in (0.0, 6.0):
                        key = (method, policy, event_type, snr_db)
                        if key in report:
                            points.append(
                                (snr_db, report[key][run_kind])
                            )

                    if points:
                        axis.plot(
                            [p[0] for p in points],
                            [p[1] for p in points],
                            color=color,
                            linestyle=style,
                            marker=marker,
                            label=f"{policy}: {run_kind}",
                        )

            axis.set_title(f"Method {method} — {event_type}")
            axis.set_xticks((0, 6))
            axis.grid(True, alpha=0.25)

    for axis in axes[-1]:
        axis.set_xlabel("Target SNR (dB)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Mean labeled event duration covered (%)")

    legend_handles = [
        Line2D([0], [0], color=POLICY_COLORS[policy], lw=2, label=policy)
        for policy in POLICIES
    ]
    legend_handles += [
        Line2D([0], [0], color="black", linestyle="--", marker="x",
               label="original day"),
        Line2D([0], [0], color="black", linestyle="-", marker="o",
               label="injected day"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle("Injected-event duration coverage by LTA update policy")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    plt.show()


if __name__ == "__main__":
    main()