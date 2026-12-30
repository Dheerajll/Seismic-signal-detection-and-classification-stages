from collections import defaultdict
from pathlib import Path
import csv
import math
import statistics


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
DAY_LABEL = "20210112"

INPUT_CSV = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / f"kkn_{DAY_LABEL}_detector_padding_candidates.csv"
)

OUTPUT_DIR = STAGE_TWO / "outputs" / "detector_tests"

REFERENCE_PADDING_S = 480.0
COMPARISON_PADDING_S = 960.0

# ---------- End editable configuration ----------


def optional_float(value):
    if value is None or value == "":
        return None
    return float(value)


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def read_candidates(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"No candidate rows found in {path}")

    required = {
        "padding_s",
        "method",
        "start_utc",
        "end_utc",
        "duration_s",
        "peak_amplitude_m_s",
        "snr_db",
        "channels_used",
        "ends_at_boundary",
    }

    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"Candidate CSV is missing columns: {sorted(missing)}")

    return rows


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(
            f"Candidate CSV not found: {INPUT_CSV}\n"
            "Run compare_detector_padding.py first."
        )

    rows = read_candidates(INPUT_CSV)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    by_padding_and_key = {}
    rows_480 = []

    for row in rows:
        padding = float(row["padding_s"])
        key = (row["method"], row["start_utc"])

        if (padding, key) in by_padding_and_key:
            raise ValueError(f"Duplicate candidate row for {padding=} {key=}")

        by_padding_and_key[(padding, key)] = row

        if padding == REFERENCE_PADDING_S:
            rows_480.append(row)

    rows_960 = [
        row for row in rows
        if float(row["padding_s"]) == COMPARISON_PADDING_S
    ]

    keys_480 = {(row["method"], row["start_utc"]) for row in rows_480}
    keys_960 = {(row["method"], row["start_utc"]) for row in rows_960}

    if keys_480 != keys_960:
        print("Warning: candidate method/start-time sets differ between padding runs.")
        print(f"only_480={len(keys_480 - keys_960)}")
        print(f"only_960={len(keys_960 - keys_480)}")

    # Full candidate list for the selected 480-second baseline.
    review_rows = []
    for row in sorted(rows_480, key=lambda item: (item["method"], item["start_utc"])):
        start_hour = int(row["start_utc"][11:13])
        review_rows.append(
            {
                **row,
                "hour_utc": start_hour,
            }
        )

    review_fields = list(review_rows[0].keys())
    review_path = OUTPUT_DIR / f"kkn_{DAY_LABEL}_candidates_480s_review.csv"
    write_csv(review_path, review_rows, review_fields)

    # Compare every candidate's reported outputs across the two padding runs.
    pair_rows = []
    all_keys = sorted(keys_480 | keys_960)

    for method, start_utc in all_keys:
        row_480 = by_padding_and_key.get(
            (REFERENCE_PADDING_S, (method, start_utc))
        )
        row_960 = by_padding_and_key.get(
            (COMPARISON_PADDING_S, (method, start_utc))
        )

        duration_480 = (
            optional_float(row_480["duration_s"]) if row_480 else None
        )
        duration_960 = (
            optional_float(row_960["duration_s"]) if row_960 else None
        )
        peak_480 = (
            optional_float(row_480["peak_amplitude_m_s"]) if row_480 else None
        )
        peak_960 = (
            optional_float(row_960["peak_amplitude_m_s"]) if row_960 else None
        )
        snr_480 = optional_float(row_480["snr_db"]) if row_480 else None
        snr_960 = optional_float(row_960["snr_db"]) if row_960 else None

        pair_rows.append(
            {
                "method": method,
                "start_utc": start_utc,
                "present_at_480_s": row_480 is not None,
                "present_at_960_s": row_960 is not None,
                "end_utc_480_s": row_480["end_utc"] if row_480 else "",
                "end_utc_960_s": row_960["end_utc"] if row_960 else "",
                "duration_s_480": duration_480,
                "duration_s_960": duration_960,
                "duration_delta_960_minus_480_s": (
                    duration_960 - duration_480
                    if duration_480 is not None and duration_960 is not None
                    else None
                ),
                "peak_m_s_480": peak_480,
                "peak_m_s_960": peak_960,
                "peak_delta_960_minus_480_m_s": (
                    peak_960 - peak_480
                    if peak_480 is not None and peak_960 is not None
                    else None
                ),
                "snr_db_480": snr_480,
                "snr_db_960": snr_960,
                "snr_delta_960_minus_480_db": (
                    snr_960 - snr_480
                    if snr_480 is not None and snr_960 is not None
                    else None
                ),
                "ends_at_boundary_480_s": (
                    row_480["ends_at_boundary"] if row_480 else ""
                ),
                "ends_at_boundary_960_s": (
                    row_960["ends_at_boundary"] if row_960 else ""
                ),
            }
        )

    pair_path = OUTPUT_DIR / f"kkn_{DAY_LABEL}_candidate_padding_details.csv"
    write_csv(pair_path, pair_rows, list(pair_rows[0].keys()))

    # Hour-by-hour overview for each method at the selected 480-second padding.
    groups = defaultdict(list)
    for row in rows_480:
        hour_utc = int(row["start_utc"][11:13])
        groups[(row["method"], hour_utc)].append(row)

    hourly_rows = []
    for (method, hour_utc), group in sorted(groups.items()):
        durations = [float(row["duration_s"]) for row in group]
        peaks = [float(row["peak_amplitude_m_s"]) for row in group]
        snrs = [
            value
            for row in group
            if (value := optional_float(row["snr_db"])) is not None
        ]

        hourly_rows.append(
            {
                "method": method,
                "hour_utc": hour_utc,
                "candidate_count": len(group),
                "duration_median_s": statistics.median(durations),
                "duration_p90_s": percentile(durations, 0.90),
                "duration_max_s": max(durations),
                "peak_amplitude_max_m_s": max(peaks),
                "snr_median_db": (
                    statistics.median(snrs) if snrs else ""
                ),
                "ends_at_boundary_count": sum(
                    row["ends_at_boundary"].lower() == "true"
                    for row in group
                ),
            }
        )

    hourly_path = OUTPUT_DIR / f"kkn_{DAY_LABEL}_candidate_hourly_summary.csv"
    write_csv(hourly_path, hourly_rows, list(hourly_rows[0].keys()))

    print("Candidate review PASS")
    print(f"input_csv={INPUT_CSV}")
    print(f"candidate_rows_480_s={len(rows_480)}")
    print(f"candidate_rows_960_s={len(rows_960)}")
    print(f"review_csv={review_path}")
    print(f"padding_detail_csv={pair_path}")
    print(f"hourly_summary_csv={hourly_path}")

    print("\n480-second baseline summary:")
    for method in ("A", "B", "C"):
        method_rows = [
            row for row in rows_480 if row["method"] == method
        ]
        durations = [float(row["duration_s"]) for row in method_rows]
        snrs = [
            value
            for row in method_rows
            if (value := optional_float(row["snr_db"])) is not None
        ]

        print(
            f"{method}: count={len(method_rows)}, "
            f"duration median/p90/max="
            f"{statistics.median(durations):.3f}/"
            f"{percentile(durations, 0.90):.3f}/"
            f"{max(durations):.3f} s, "
            f"SNR median="
            f"{statistics.median(snrs):.3f} dB"
            if snrs
            else f"{method}: count={len(method_rows)}, no SNR values"
        )


if __name__ == "__main__":
    main()