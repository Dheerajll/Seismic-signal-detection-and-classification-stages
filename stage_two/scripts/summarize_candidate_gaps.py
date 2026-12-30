from pathlib import Path
import csv
from collections import defaultdict

import numpy as np


STAGE_TWO = Path(__file__).resolve().parents[1]
GAP_DIR = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "candidate_gap_review"
)

EVENT_GAPS_CSV = GAP_DIR / "within_event_candidate_gaps.csv"
BASELINE_GAPS_CSV = GAP_DIR / "baseline_consecutive_candidate_gaps.csv"

MERGE_GAP_OPTIONS_S = (1, 2, 5, 10, 15, 20, 30, 45, 60)


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def gap_stats(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return None

    return {
        "count": len(values),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def print_group(title, values):
    stats = gap_stats(values)

    print(f"\n{title}")
    if stats is None:
        print("  no gaps")
        return

    print(
        f"  count={stats['count']}, "
        f"median={stats['median']:.3f}s, "
        f"p90={stats['p90']:.3f}s, "
        f"p95={stats['p95']:.3f}s, "
        f"max={stats['max']:.3f}s"
    )

    for merge_gap in MERGE_GAP_OPTIONS_S:
        bridged = sum(gap <= merge_gap for gap in values)
        percent = 100.0 * bridged / len(values)
        print(
            f"  gap={merge_gap:>2}s would bridge "
            f"{bridged}/{len(values)} ({percent:.1f}%)"
        )


def main():
    event_rows = read_csv(EVENT_GAPS_CSV)
    baseline_rows = read_csv(BASELINE_GAPS_CSV)

    event_groups = defaultdict(list)
    for row in event_rows:
        key = (row["method"], float(row["target_snr_db"]))
        event_groups[key].append(float(row["gap_s"]))

    baseline_groups = defaultdict(list)
    for row in baseline_rows:
        baseline_groups[row["method"]].append(float(row["gap_s"]))

    print("Within-injected-event candidate gaps")
    for method in ("A", "B", "C"):
        for snr_db in (0.0, 6.0):
            values = event_groups.get((method, snr_db), [])
            print_group(
                f"Method {method}, SNR={snr_db:g} dB",
                values,
            )

    print("\nOriginal-day consecutive candidate gaps")
    for method in ("A", "B", "C"):
        print_group(
            f"Method {method}, original day",
            baseline_groups.get(method, []),
        )

    if event_rows:
        largest = sorted(
            event_rows,
            key=lambda row: float(row["gap_s"]),
            reverse=True,
        )[:10]

        print("\nTen largest within-event gaps")
        for row in largest:
            print(
                f"  Method {row['method']}, "
                f"SNR={float(row['target_snr_db']):g} dB, "
                f"trial={row['trial']} {row['recording_id']}: "
                f"gap={float(row['gap_s']):.3f}s"
            )


if __name__ == "__main__":
    main()