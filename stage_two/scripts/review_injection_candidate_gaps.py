from pathlib import Path
import csv
import sys

from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


SNR_VALUES_DB = (0.0, 6.0)
AUDIT_MERGE_GAP_S = 0.0

OUTPUT_DIR = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "candidate_gap_review"
)

SETTINGS = {
    "A": {
        "sta_s": 1.5,
        "lta_s": 60.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "off": 1.6965,
    },
    "B": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "off": 1.5355,
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 4.485,
        "off": 2.21975,
    },
}


def write_csv(path, rows, fields):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_setting(method):
    setting = dict(SETTINGS[method])
    setting.update({
        "method": method,
        "setting_id": f"gap_audit_{method}",
        "merge_gap_s": AUDIT_MERGE_GAP_S,
    })
    return setting


def run_candidates(data, prepared, reference):
    """Run each detector with no intentional gap merging."""
    result = {}

    for method in ("A", "B", "C"):
        setting = make_setting(method)

        config = injection.detector.DetectorConfig(
            fs=prepared.sampling_rate_hz,
            sta_s=setting["sta_s"],
            lta_s=setting["lta_s"],
            low_hz=setting["low_hz"],
            high_hz=setting["high_hz"],
            merge_gap_s=AUDIT_MERGE_GAP_S,
            bands=injection.C_BANDS if method == "C" else (),
        )

        noise_power = injection.detector.estimate_noise_power(
            reference,
            config,
        )

        result[method] = injection.detect_for_setting(
            data,
            prepared,
            setting,
            noise_power,
        )

    return result


def candidate_seconds(candidate, boundary, day_start_utc):
    return float(
        UTCDateTime(candidate[boundary]) - day_start_utc
    )


def candidates_in_window(candidates, window_start_s, window_end_s,
                         day_start_utc):
    matched = []

    for candidate in candidates:
        start_s = candidate_seconds(
            candidate, "start_utc", day_start_utc
        )
        end_s = candidate_seconds(
            candidate, "end_utc", day_start_utc
        )

        if start_s <= window_end_s and end_s >= window_start_s:
            matched.append({
                "start_s": start_s,
                "end_s": end_s,
                "candidate": candidate,
            })

    return sorted(matched, key=lambda row: row["start_s"])


def build_baseline_gap_rows(method, candidates, day_start_utc):
    ordered = sorted(
        candidates,
        key=lambda row: candidate_seconds(
            row, "start_utc", day_start_utc
        ),
    )

    rows = []
    for index in range(len(ordered) - 1):
        current = ordered[index]
        following = ordered[index + 1]

        current_end = candidate_seconds(
            current, "end_utc", day_start_utc
        )
        next_start = candidate_seconds(
            following, "start_utc", day_start_utc
        )

        rows.append({
            "method": method,
            "candidate_1_start_utc": current["start_utc"],
            "candidate_1_end_utc": current["end_utc"],
            "candidate_2_start_utc": following["start_utc"],
            "candidate_2_end_utc": following["end_utc"],
            "gap_s": next_start - current_end,
        })

    return rows


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    templates = injection.load_templates()

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    blocks = prep.load_blocks()
    prepared = prep.prepare_recording(
        day_start_utc=injection.DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=injection.PADDING_S,
    )

    fs = prepared.sampling_rate_hz
    background = prepared.data
    day_start_utc = UTCDateTime(injection.DAY_START_UTC)

    if abs(fs - injection.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(
            f"Expected {injection.SAMPLE_RATE_HZ} Hz, got {fs} Hz"
        )

    schedule = injection.build_schedule(
        templates,
        len(background),
        fs,
    )

    # Same background reference used by the paired injection grid.
    reference = background[
        round(20 * fs):
        round(120 * fs)
    ]

    baseline_candidates = run_candidates(
        background,
        prepared,
        reference,
    )

    event_summary_rows = []
    event_candidate_rows = []
    within_event_gap_rows = []
    baseline_gap_rows = []

    for method in ("A", "B", "C"):
        baseline_gap_rows.extend(
            build_baseline_gap_rows(
                method,
                baseline_candidates[method],
                day_start_utc,
            )
        )

    for snr_db in SNR_VALUES_DB:
        injected_data, trial_rows = injection.make_injected_day(
            background=background,
            schedule=schedule,
            target_snr_db=snr_db,
            fs=fs,
        )

        injected_candidates = run_candidates(
            injected_data,
            prepared,
            reference,
        )
        del injected_data

        for method in ("A", "B", "C"):
            for trial_number, item in enumerate(schedule, start=1):
                template = item["template"]
                arrival_s = float(item["arrival_s"])
                event_duration_s = (
                    float(template["end_s"]) - float(template["arrival_s"])
                )
                event_end_s = arrival_s + event_duration_s

                # Match the same buffered event window used by the earlier
                # injection recovery review.
                window_start_s = arrival_s - 5.0
                window_end_s = event_end_s + 20.0

                baseline_matches = candidates_in_window(
                    baseline_candidates[method],
                    window_start_s,
                    window_end_s,
                    day_start_utc,
                )
                injected_matches = candidates_in_window(
                    injected_candidates[method],
                    window_start_s,
                    window_end_s,
                    day_start_utc,
                )

                gaps = []
                for index in range(len(injected_matches) - 1):
                    first = injected_matches[index]
                    following = injected_matches[index + 1]
                    gap_s = following["start_s"] - first["end_s"]
                    gaps.append(gap_s)

                    within_event_gap_rows.append({
                        "method": method,
                        "target_snr_db": snr_db,
                        "trial": trial_number,
                        "recording_id": template["recording_id"],
                        "event_type": template["event_type"],
                        "candidate_1_start_utc":
                            first["candidate"]["start_utc"],
                        "candidate_1_end_utc":
                            first["candidate"]["end_utc"],
                        "candidate_2_start_utc":
                            following["candidate"]["start_utc"],
                        "candidate_2_end_utc":
                            following["candidate"]["end_utc"],
                        "gap_s": gap_s,
                    })

                event_summary_rows.append({
                    "method": method,
                    "target_snr_db": snr_db,
                    "trial": trial_number,
                    "recording_id": template["recording_id"],
                    "event_type": template["event_type"],
                    "event_start_utc":
                        (day_start_utc + arrival_s).isoformat(),
                    "event_end_utc_exclusive":
                        (day_start_utc + event_end_s).isoformat(),
                    "event_duration_s": event_duration_s,
                    "baseline_candidates_in_window": len(baseline_matches),
                    "injected_candidates_in_window": len(injected_matches),
                    "multiple_injected_candidates":
                        len(injected_matches) > 1,
                    "inter_candidate_gaps_s":
                        ";".join(f"{gap:.3f}" for gap in gaps),
                    "largest_inter_candidate_gap_s":
                        max(gaps) if gaps else "",
                    "audit_merge_gap_s": AUDIT_MERGE_GAP_S,
                })

                for candidate_index, match in enumerate(
                    injected_matches, start=1
                ):
                    event_candidate_rows.append({
                        "method": method,
                        "target_snr_db": snr_db,
                        "trial": trial_number,
                        "recording_id": template["recording_id"],
                        "event_type": template["event_type"],
                        "candidate_number_in_event": candidate_index,
                        "candidate_start_utc":
                            match["candidate"]["start_utc"],
                        "candidate_end_utc":
                            match["candidate"]["end_utc"],
                        "candidate_start_relative_to_event_s":
                            match["start_s"] - arrival_s,
                        "candidate_end_relative_to_event_s":
                            match["end_s"] - arrival_s,
                        "candidate_duration_s":
                            match["end_s"] - match["start_s"],
                    })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUTPUT_DIR / "event_candidate_gap_summary.csv"
    candidates_path = OUTPUT_DIR / "event_candidate_intervals.csv"
    gaps_path = OUTPUT_DIR / "within_event_candidate_gaps.csv"
    baseline_gaps_path = OUTPUT_DIR / "baseline_consecutive_candidate_gaps.csv"

    write_csv(
        summary_path,
        event_summary_rows,
        [
            "method",
            "target_snr_db",
            "trial",
            "recording_id",
            "event_type",
            "event_start_utc",
            "event_end_utc_exclusive",
            "event_duration_s",
            "baseline_candidates_in_window",
            "injected_candidates_in_window",
            "multiple_injected_candidates",
            "inter_candidate_gaps_s",
            "largest_inter_candidate_gap_s",
            "audit_merge_gap_s",
        ],
    )

    write_csv(
        candidates_path,
        event_candidate_rows,
        [
            "method",
            "target_snr_db",
            "trial",
            "recording_id",
            "event_type",
            "candidate_number_in_event",
            "candidate_start_utc",
            "candidate_end_utc",
            "candidate_start_relative_to_event_s",
            "candidate_end_relative_to_event_s",
            "candidate_duration_s",
        ],
    )

    write_csv(
        gaps_path,
        within_event_gap_rows,
        [
            "method",
            "target_snr_db",
            "trial",
            "recording_id",
            "event_type",
            "candidate_1_start_utc",
            "candidate_1_end_utc",
            "candidate_2_start_utc",
            "candidate_2_end_utc",
            "gap_s",
        ],
    )

    write_csv(
        baseline_gaps_path,
        baseline_gap_rows,
        [
            "method",
            "candidate_1_start_utc",
            "candidate_1_end_utc",
            "candidate_2_start_utc",
            "candidate_2_end_utc",
            "gap_s",
        ],
    )

    print("Candidate gap audit PASS")
    print(f"audit_merge_gap_s={AUDIT_MERGE_GAP_S}")
    print(f"snr_values_db={SNR_VALUES_DB}")
    print(f"event_summary_csv={summary_path}")
    print(f"event_candidate_intervals_csv={candidates_path}")
    print(f"within_event_gaps_csv={gaps_path}")
    print(f"baseline_gaps_csv={baseline_gaps_path}")

    for method in ("A", "B", "C"):
        for snr_db in SNR_VALUES_DB:
            rows = [
                row for row in event_summary_rows
                if row["method"] == method
                and row["target_snr_db"] == snr_db
            ]
            multi = sum(row["multiple_injected_candidates"] for row in rows)
            print(
                f"Method {method}, SNR={snr_db:g} dB: "
                f"events with multiple candidates={multi}/{len(rows)}"
            )


if __name__ == "__main__":
    main()