from datetime import datetime, timezone
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


METHODS = {
    "A": {
        "sta_s": 1.5, "lta_s": 60.0,
        "low_hz": 0.5, "high_hz": 4.0,
        "on": 2.990, "reference_off": 1.6965,
        "review_off": 0.81432,
    },
    "B": {
        "sta_s": 2.5, "lta_s": 45.0,
        "low_hz": 0.5, "high_hz": 4.0,
        "on": 2.530, "reference_off": 1.5355,
        "review_off": 0.73704,
    },
    "C": {
        "sta_s": 2.5, "lta_s": 45.0,
        "low_hz": 0.5, "high_hz": 4.0,
        "on": 4.485, "reference_off": 2.21975,
        "review_off": 1.06548,
    },
}

MERGE_GAP_S = 30.0
PLOT_PADDING_S = 10.0
PLOT_TOP_EXTENSIONS_PER_METHOD = 10

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_candidate_review"
)


def make_setting(method, off):
    values = METHODS[method]
    return {
        "method": method,
        "sta_s": values["sta_s"],
        "lta_s": values["lta_s"],
        "low_hz": values["low_hz"],
        "high_hz": values["high_hz"],
        "on": values["on"],
        "off": off,
        "merge_gap_s": MERGE_GAP_S,
    }


def run_candidates(method, off, prepared, reference):
    setting = make_setting(method, off)
    config = injection.detector.DetectorConfig(
        fs=prepared.sampling_rate_hz,
        sta_s=setting["sta_s"],
        lta_s=setting["lta_s"],
        low_hz=setting["low_hz"],
        high_hz=setting["high_hz"],
        merge_gap_s=MERGE_GAP_S,
        bands=injection.C_BANDS if method == "C" else (),
    )
    noise_power = injection.detector.estimate_noise_power(
        reference, config
    )
    return injection.detect_for_setting(
        prepared.data, prepared, setting, noise_power
    )


def candidate_time(candidate, field):
    return UTCDateTime(candidate[field])


def compare_candidates(method, reference, tuned):
    ref_by_start = {
        candidate["start_utc"]: candidate for candidate in reference
    }
    tuned_by_start = {
        candidate["start_utc"]: candidate for candidate in tuned
    }

    rows = []
    matched_tuned_starts = set()

    for ref_start, ref in ref_by_start.items():
        tuned_candidate = tuned_by_start.get(ref_start)
        status = "same_start_changed_end"
        mapped_start = ref_start

        if tuned_candidate is None:
            ref_start_time = candidate_time(ref, "start_utc")
            ref_end_time = candidate_time(ref, "end_utc")
            containing = [
                candidate for candidate in tuned
                if candidate_time(candidate, "start_utc") <= ref_start_time
                and candidate_time(candidate, "end_utc") >= ref_end_time
            ]

            if containing:
                tuned_candidate = min(
                    containing,
                    key=lambda candidate: abs(
                        candidate_time(candidate, "start_utc")
                        - ref_start_time
                    ),
                )
                mapped_start = tuned_candidate["start_utc"]
                status = "merged_into_candidate"
            else:
                status = "removed"
                mapped_start = ""

        if tuned_candidate is not None:
            matched_tuned_starts.add(tuned_candidate["start_utc"])
            delta = (
                candidate_time(tuned_candidate, "end_utc")
                - candidate_time(ref, "end_utc")
            )
            tuned_end = tuned_candidate["end_utc"]
            tuned_duration = tuned_candidate["duration_s"]
        else:
            delta = ""
            tuned_end = ""
            tuned_duration = ""

        rows.append({
            "method": method,
            "reference_start_utc": ref_start,
            "reference_end_utc": ref["end_utc"],
            "reference_duration_s": ref["duration_s"],
            "tuned_start_utc": mapped_start,
            "tuned_end_utc": tuned_end,
            "tuned_duration_s": tuned_duration,
            "end_change_s": delta,
            "status": status,
        })

    for tuned_start, candidate in tuned_by_start.items():
        if tuned_start not in matched_tuned_starts:
            rows.append({
                "method": method,
                "reference_start_utc": "",
                "reference_end_utc": "",
                "reference_duration_s": "",
                "tuned_start_utc": tuned_start,
                "tuned_end_utc": candidate["end_utc"],
                "tuned_duration_s": candidate["duration_s"],
                "end_change_s": "",
                "status": "added",
            })

    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_candidate(pdf, method, row, ref_by_start, tuned_by_start,
                   prepared):
    ref = ref_by_start.get(row["reference_start_utc"])
    tuned = tuned_by_start.get(row["tuned_start_utc"])

    if ref is None and tuned is None:
        return

    fs = prepared.sampling_rate_hz
    day_start = UTCDateTime(injection.DAY_START_UTC)

    starts = []
    ends = []
    for candidate in (ref, tuned):
        if candidate:
            starts.append(candidate_time(candidate, "start_utc"))
            ends.append(candidate_time(candidate, "end_utc"))

    left = max(
        day_start,
        min(starts) - PLOT_PADDING_S,
    )
    right = min(
        day_start + len(prepared.data) / fs,
        max(ends) + PLOT_PADDING_S,
    )
    first = max(0, int((left - day_start) * fs))
    last = min(len(prepared.data), int((right - day_start) * fs))
    stride = max(1, round(fs / 10.0))

    sample_times = (
        (range(first, last, stride).__iter__())
    )
    sample_indices = list(sample_times)
    times = [(index / fs) - (left - day_start) for index in sample_indices]

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    channel_names = ("BHZ", "BHN", "BHE")

    for component, ax in enumerate(axes):
        values = prepared.data[first:last:stride, component]
        ax.plot(times, values, linewidth=0.5, color="black")

        for candidate, color, label in (
            (ref, "tab:blue", "reference OFF"),
            (tuned, "tab:orange", "lower OFF"),
        ):
            if candidate:
                start_s = candidate_time(candidate, "start_utc") - left
                end_s = candidate_time(candidate, "end_utc") - left
                ax.axvspan(start_s, end_s, color=color, alpha=0.16)
                ax.axvline(start_s, color=color, linewidth=0.8)
                ax.axvline(end_s, color=color, linestyle="--", linewidth=0.8)

        ax.set_ylabel(channel_names[component])
        ax.grid(True, alpha=0.2)

    ax.set_xlabel("Seconds from plot-window start")
    fig.suptitle(
        f"Method {method} | {row['status']} | "
        f"reference start {row['reference_start_utc'] or 'none'}"
    )
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    prepared = prep.prepare_recording(
        day_start_utc=injection.DAY_START_UTC,
        inventory=inventory,
        blocks=prep.load_blocks(),
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=injection.PADDING_S,
    )

    reference = prepared.data[
        round(20 * prepared.sampling_rate_hz):
        round(120 * prepared.sampling_rate_hz)
    ]

    all_rows = []
    candidate_sets = {}

    for method, values in METHODS.items():
        reference_candidates = run_candidates(
            method, values["reference_off"], prepared, reference
        )
        tuned_candidates = run_candidates(
            method, values["review_off"], prepared, reference
        )

        candidate_sets[method] = (
            reference_candidates,
            tuned_candidates,
        )
        all_rows.extend(
            compare_candidates(
                method, reference_candidates, tuned_candidates
            )
        )

        print(
            f"{method}: reference={len(reference_candidates)}, "
            f"lower_OFF={len(tuned_candidates)}, "
            f"OFF={values['reference_off']} -> {values['review_off']}"
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    review_csv = output_dir / "baseline_candidate_review.csv"
    write_csv(review_csv, all_rows)

    plot_rows = []
    for method in METHODS:
        rows = [row for row in all_rows if row["method"] == method]
        merges = [
            row for row in rows
            if row["status"] == "merged_into_candidate"
        ]
        extensions = sorted(
            (
                row for row in rows
                if row["status"] == "same_start_changed_end"
            ),
            key=lambda row: float(row["end_change_s"]),
            reverse=True,
        )
        plot_rows.extend(merges)
        plot_rows.extend(extensions[:PLOT_TOP_EXTENSIONS_PER_METHOD])

    pdf_path = output_dir / "priority_candidate_waveform_review.pdf"
    with PdfPages(pdf_path) as pdf:
        for method in METHODS:
            reference_candidates, tuned_candidates = candidate_sets[method]
            ref_by_start = {
                candidate["start_utc"]: candidate
                for candidate in reference_candidates
            }
            tuned_by_start = {
                candidate["start_utc"]: candidate
                for candidate in tuned_candidates
            }

            for row in plot_rows:
                if row["method"] == method:
                    plot_candidate(
                        pdf,
                        method,
                        row,
                        ref_by_start,
                        tuned_by_start,
                        prepared,
                    )

    print(f"\nreview_csv={review_csv}")
    print(f"priority_waveform_pdf={pdf_path}")


if __name__ == "__main__":
    main()