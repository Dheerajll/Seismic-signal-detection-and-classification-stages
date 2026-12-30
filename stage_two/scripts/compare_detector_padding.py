from datetime import datetime
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"

PADDING_CASES_S = (480.0, 960.0)
MATCH_TOLERANCE_S = 2.0

OUTPUT_DIR = STAGE_TWO / "outputs" / "detector_tests"

# ---------- End editable configuration ----------


sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import candidate_detector as detector


def parse_utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def write_candidate_csv(path, rows):
    fields = (
        "padding_s",
        "method",
        "start_utc",
        "end_utc",
        "duration_s",
        "peak_amplitude_m_s",
        "snr_db",
        "channels_used",
        "ends_at_boundary",
    )

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def compare_method(reference_rows, comparison_rows, tolerance_s):
    """Match same-method candidates by closest start time within tolerance."""
    reference_rows = sorted(reference_rows, key=lambda row: row["start_utc"])
    comparison_rows = sorted(
        comparison_rows, key=lambda row: row["start_utc"]
    )

    available = set(range(len(comparison_rows)))
    matched = []
    unmatched_reference = []

    for reference_row in reference_rows:
        reference_start = parse_utc(reference_row["start_utc"])

        possible = []
        for index in available:
            comparison_start = parse_utc(
                comparison_rows[index]["start_utc"]
            )
            delta_s = abs((comparison_start - reference_start).total_seconds())
            if delta_s <= tolerance_s:
                possible.append((delta_s, index))

        if not possible:
            unmatched_reference.append(reference_row)
            continue

        delta_s, best_index = min(possible)
        available.remove(best_index)
        matched.append(
            (
                reference_row,
                comparison_rows[best_index],
                delta_s,
            )
        )

    unmatched_comparison = [
        comparison_rows[index] for index in sorted(available)
    ]

    start_shifts = [
        (
            parse_utc(other["start_utc"])
            - parse_utc(reference["start_utc"])
        ).total_seconds()
        for reference, other, _ in matched
    ]

    return {
        "reference_count": len(reference_rows),
        "comparison_count": len(comparison_rows),
        "matched_count": len(matched),
        "unmatched_480_count": len(unmatched_reference),
        "unmatched_960_count": len(unmatched_comparison),
        "max_absolute_start_shift_s": (
            max((abs(value) for value in start_shifts), default=0.0)
        ),
        "mean_absolute_start_shift_s": (
            sum(abs(value) for value in start_shifts) / len(start_shifts)
            if start_shifts
            else 0.0
        ),
    }


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this command from the stage_two folder")

    if len(PADDING_CASES_S) != 2:
        raise ValueError("Configure exactly two padding values")

    blocks = prep.load_blocks()
    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))

    prepared = {}
    for padding_s in PADDING_CASES_S:
        print(f"Preparing one day with padding_s={padding_s:g}")
        prepared[padding_s] = prep.prepare_recording(
            day_start_utc=prep.DAY_START_UTC,
            inventory=inventory,
            blocks=blocks,
            data_dir=prep.DAILY_DATA_DIR,
            padding_s=padding_s,
        )

    reference_padding, comparison_padding = PADDING_CASES_S
    reference = prepared[reference_padding]
    comparison = prepared[comparison_padding]

    if reference.data.shape != comparison.data.shape:
        raise ValueError("Prepared arrays have different shapes")

    config = detector.DetectorConfig(fs=prep.SAMPLE_RATE_HZ)

    # Keep the normalization fixed between runs. This uses the tested day as
    # the reference, so the output is for padding sensitivity only.
    noise_power = detector.estimate_noise_power(reference.data, config)

    candidate_rows = []
    candidates_by_padding = {}

    for padding_s in PADDING_CASES_S:
        recording = prepared[padding_s]
        candidates = detector.detect_candidates(
            data=recording.data,
            start_utc=recording.start_utc.datetime,
            noise_power=noise_power,
            config=config,
        )
        candidates_by_padding[padding_s] = candidates

        for candidate in candidates:
            candidate_rows.append(
                {
                    "padding_s": padding_s,
                    **candidate,
                }
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    day_label = reference.start_utc.strftime("%Y%m%d")

    candidates_path = (
        OUTPUT_DIR / f"kkn_{day_label}_detector_padding_candidates.csv"
    )
    write_candidate_csv(candidates_path, candidate_rows)

    summary_rows = []
    for method in ("A", "B", "C"):
        reference_rows = [
            row
            for row in candidates_by_padding[reference_padding]
            if row["method"] == method
        ]
        comparison_rows = [
            row
            for row in candidates_by_padding[comparison_padding]
            if row["method"] == method
        ]

        result = compare_method(
            reference_rows,
            comparison_rows,
            MATCH_TOLERANCE_S,
        )
        summary_rows.append(
            {
                "method": method,
                "reference_padding_s": reference_padding,
                "comparison_padding_s": comparison_padding,
                "match_tolerance_s": MATCH_TOLERANCE_S,
                **result,
            }
        )

    summary_path = (
        OUTPUT_DIR / f"kkn_{day_label}_detector_padding_summary.csv"
    )
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plot each candidate interval in its method row. The two padding cases
    # use separate lanes so their times and durations can be compared.
    fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)

    for axis, method in zip(axes, ("A", "B", "C")):
        for lane, padding_s in enumerate(PADDING_CASES_S):
            rows = [
                row
                for row in candidates_by_padding[padding_s]
                if row["method"] == method
            ]

            bars = []
            for row in rows:
                start = parse_utc(row["start_utc"])
                end = parse_utc(row["end_utc"])
                start_hours = (
                    start - reference.start_utc.datetime
                ).total_seconds() / 3600.0
                duration_hours = (
                    end - start
                ).total_seconds() / 3600.0
                bars.append((start_hours, duration_hours))

            if bars:
                axis.broken_barh(
                    bars,
                    (lane * 0.8, 0.55),
                    label=f"{padding_s:g} s padding",
                )

        axis.set_yticks((0.275, 1.075))
        axis.set_yticklabels(
            (f"{reference_padding:g} s", f"{comparison_padding:g} s")
        )
        axis.set_ylabel(f"Method {method}")
        axis.grid(True, axis="x", alpha=0.25)
        axis.legend(fontsize=8, loc="upper right")

    axes[-1].set_xlim(0, 24)
    axes[-1].set_xticks(range(0, 25, 2))
    axes[-1].set_xlabel("Hours from start of UTC day")
    fig.suptitle(
        f"Detector candidates by padding: {reference.start_utc.date} UTC"
    )
    fig.tight_layout()

    plot_path = (
        OUTPUT_DIR / f"kkn_{day_label}_detector_padding_candidates.png"
    )
    fig.savefig(plot_path, dpi=150)

    print("Detector padding comparison PASS")
    print(f"day_start_utc={reference.start_utc.isoformat()}")
    print(f"data_shape={reference.data.shape}")
    print(f"reference_padding_s={reference_padding:g}")
    print(f"comparison_padding_s={comparison_padding:g}")
    print("noise_power_source=2021-01-12 prepared day; comparison use only")
    print(f"candidate_csv={candidates_path}")
    print(f"summary_csv={summary_path}")
    print(f"candidate_plot={plot_path}")

    print("\nCandidate comparison by method:")
    for row in summary_rows:
        print(
            f"{row['method']}: "
            f"{reference_padding:g}s={row['reference_count']}, "
            f"{comparison_padding:g}s={row['comparison_count']}, "
            f"matched={row['matched_count']}, "
            f"unmatched_480={row['unmatched_480_count']}, "
            f"unmatched_960={row['unmatched_960_count']}, "
            f"max_start_shift_s="
            f"{row['max_absolute_start_shift_s']:.6g}"
        )

    plt.show()


if __name__ == "__main__":
    main()