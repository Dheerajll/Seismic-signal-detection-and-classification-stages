from collections import defaultdict
from pathlib import Path
import csv
import math
import statistics


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
OUTPUT_DIR = STAGE_TWO / "outputs" / "detector_tests"
DAY_LABEL = "20210112"

CANDIDATES_480_CSV = (
    OUTPUT_DIR / f"kkn_{DAY_LABEL}_candidates_480s_review.csv"
)
PADDING_DETAILS_CSV = (
    OUTPUT_DIR / f"kkn_{DAY_LABEL}_candidate_padding_details.csv"
)
HOURLY_SUMMARY_CSV = (
    OUTPUT_DIR / f"kkn_{DAY_LABEL}_candidate_hourly_summary.csv"
)

TOP_N = 10

# ---------- End editable configuration ----------


def read_csv(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    if value is None or value == "":
        return None
    return float(value)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def describe(values):
    if not values:
        return {
            "median": None,
            "p90": None,
            "maximum": None,
        }
    return {
        "median": statistics.median(values),
        "p90": percentile(values, 0.90),
        "maximum": max(values),
    }


def print_metric(label, values, unit):
    summary = describe(values)
    if summary["median"] is None:
        print(f"  {label}: no values")
        return

    print(
        f"  {label}: median={summary['median']:.8g} {unit}, "
        f"p90={summary['p90']:.8g} {unit}, "
        f"max={summary['maximum']:.8g} {unit}"
    )


def main():
    candidate_rows = read_csv(CANDIDATES_480_CSV)
    detail_rows = read_csv(PADDING_DETAILS_CSV)
    hourly_rows = read_csv(HOURLY_SUMMARY_CSV)

    print("Detector padding output audit")
    print(f"480-second candidate rows={len(candidate_rows)}")
    print(f"padding detail rows={len(detail_rows)}")
    print()

    # Print the per-hour number of candidates for each method.
    counts = defaultdict(dict)
    for row in hourly_rows:
        method = row["method"]
        hour = int(row["hour_utc"])
        counts[hour][method] = int(row["candidate_count"])

    print("Candidates by UTC hour (480-second padding):")
    print("hour_utc,A,B,C")
    for hour in range(24):
        hour_counts = counts.get(hour, {})
        print(
            f"{hour:02d},"
            f"{hour_counts.get('A', 0)},"
            f"{hour_counts.get('B', 0)},"
            f"{hour_counts.get('C', 0)}"
        )

    summary_rows = []
    ranked_rows = []

    for method in ("A", "B", "C"):
        rows = [row for row in detail_rows if row["method"] == method]
        paired_rows = [
            row
            for row in rows
            if row["present_at_480_s"].lower() == "true"
            and row["present_at_960_s"].lower() == "true"
        ]

        duration_changes = []
        peak_changes_percent = []
        snr_changes_db = []

        for row in paired_rows:
            duration_delta = number(
                row["duration_delta_960_minus_480_s"]
            )
            peak_delta = number(
                row["peak_delta_960_minus_480_m_s"]
            )
            peak_480 = number(row["peak_m_s_480"])
            snr_delta = number(row["snr_delta_960_minus_480_db"])

            abs_duration_delta = (
                abs(duration_delta) if duration_delta is not None else None
            )
            abs_peak_change_percent = None
            if peak_delta is not None and peak_480 not in (None, 0.0):
                abs_peak_change_percent = 100.0 * abs(peak_delta) / abs(peak_480)

            abs_snr_delta = abs(snr_delta) if snr_delta is not None else None

            if abs_duration_delta is not None:
                duration_changes.append(abs_duration_delta)
            if abs_peak_change_percent is not None:
                peak_changes_percent.append(abs_peak_change_percent)
            if abs_snr_delta is not None:
                snr_changes_db.append(abs_snr_delta)

            ranked_rows.append(
                {
                    "method": method,
                    "start_utc": row["start_utc"],
                    "duration_change_abs_s": abs_duration_delta,
                    "peak_change_abs_percent": abs_peak_change_percent,
                    "snr_change_abs_db": abs_snr_delta,
                    "duration_s_480": row["duration_s_480"],
                    "duration_s_960": row["duration_s_960"],
                    "peak_m_s_480": row["peak_m_s_480"],
                    "peak_m_s_960": row["peak_m_s_960"],
                    "snr_db_480": row["snr_db_480"],
                    "snr_db_960": row["snr_db_960"],
                }
            )

        duration_stats = describe(duration_changes)
        peak_stats = describe(peak_changes_percent)
        snr_stats = describe(snr_changes_db)

        summary_rows.append(
            {
                "method": method,
                "candidate_pairs": len(paired_rows),
                "duration_abs_delta_median_s": duration_stats["median"],
                "duration_abs_delta_p90_s": duration_stats["p90"],
                "duration_abs_delta_max_s": duration_stats["maximum"],
                "peak_abs_change_median_percent": peak_stats["median"],
                "peak_abs_change_p90_percent": peak_stats["p90"],
                "peak_abs_change_max_percent": peak_stats["maximum"],
                "snr_abs_delta_median_db": snr_stats["median"],
                "snr_abs_delta_p90_db": snr_stats["p90"],
                "snr_abs_delta_max_db": snr_stats["maximum"],
            }
        )

        print(f"\nMethod {method}: paired candidates={len(paired_rows)}")
        print_metric("absolute duration change", duration_changes, "s")
        print_metric(
            "absolute peak change relative to 480 s",
            peak_changes_percent,
            "%",
        )
        print_metric("absolute SNR change", snr_changes_db, "dB")

    summary_path = OUTPUT_DIR / f"kkn_{DAY_LABEL}_padding_output_audit.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Save the largest ten changes separately for each output measure.
    top_rows = []
    metrics = (
        ("duration_change_abs_s", "duration"),
        ("peak_change_abs_percent", "peak"),
        ("snr_change_abs_db", "snr"),
    )

    for metric_field, metric_name in metrics:
        eligible = [
            row for row in ranked_rows
            if row[metric_field] is not None
        ]
        eligible.sort(key=lambda row: row[metric_field], reverse=True)

        for rank, row in enumerate(eligible[:TOP_N], start=1):
            top_rows.append(
                {
                    "metric": metric_name,
                    "rank": rank,
                    **row,
                }
            )

    top_path = OUTPUT_DIR / f"kkn_{DAY_LABEL}_largest_padding_differences.csv"
    with top_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(top_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(top_rows)

    print(f"\nsummary_csv={summary_path}")
    print(f"largest_differences_csv={top_path}")


if __name__ == "__main__":
    main()