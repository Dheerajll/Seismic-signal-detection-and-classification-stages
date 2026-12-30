from datetime import datetime, timezone
from pathlib import Path
import csv
import gc
import sys

import numpy as np
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


SNR_VALUES_DB = (0.0, 6.0)
OFF_THRESHOLD_SCALES = (1.0, 0.9, 0.8, 0.7, 0.6)
MERGE_GAP_S = 30.0

BEST_OFF = {
    "A": 1.01790,
    "B": 0.92130,
    "C": 1.33185,
}

# Multipliers applied to each method's best OFF from the last sweep.
OFF_REFINEMENT_MULTIPLIERS = (1.2, 1.1, 1.0, 0.9, 0.8)

# E-053 / D-044 working anchors for the Jan 12 one-day comparison.
ANCHORS = {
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

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_threshold_tuning"
)


def make_settings():
    settings = []

    for method, anchor in ANCHORS.items():
        for off_multiplier in OFF_REFINEMENT_MULTIPLIERS:
            setting = dict(anchor)
            setting.update({
                "method": method,
                "on_scale": 1.0,
                "off_scale": off_multiplier,
                "on": anchor["on"],
                "off": BEST_OFF[method] * off_multiplier,
                "merge_gap_s": MERGE_GAP_S,
            })

            if not 0 < setting["off"] < setting["on"]:
                raise ValueError(
                    f"Invalid threshold pair for {method}: "
                    f"ON={setting['on']}, OFF={setting['off']}"
                )

            settings.append(setting)

    return settings

def event_metrics(candidates, trials, day_start):
    """Return hit and duration-coverage metrics by event type and overall."""
    groups = {
        "earthquake": [],
        "slope_collapse": [],
        "all": [],
    }

    for trial in trials:
        event_type = trial["event_type"]
        event_start = day_start + float(trial["arrival_s"])
        event_end = event_start + float(trial["event_duration_s"])
        search_start = event_start - 5.0
        search_end = event_end + 20.0

        hit = False
        overlaps = []

        for candidate in candidates:
            start = UTCDateTime(candidate["start_utc"])
            end = UTCDateTime(candidate["end_utc"])

            if start <= search_end and end >= search_start:
                hit = True

            overlap_start = max(event_start, start)
            overlap_end = min(event_end, end)
            if overlap_end > overlap_start:
                overlaps.append((overlap_start, overlap_end))

        covered_seconds = 0.0
        if overlaps:
            overlaps.sort(key=lambda pair: pair[0])
            current_start, current_end = overlaps[0]

            for start, end in overlaps[1:]:
                if start <= current_end:
                    current_end = max(current_end, end)
                else:
                    covered_seconds += current_end - current_start
                    current_start, current_end = start, end

            covered_seconds += current_end - current_start

        coverage_pct = (
            100.0 * covered_seconds / (event_end - event_start)
        )

        row = {
            "hit": hit,
            "coverage_pct": coverage_pct,
        }
        groups[event_type].append(row)
        groups["all"].append(row)

    return groups
def compare_baseline_candidates(reference, tuned, method, tuned_off):
    reference_by_start = {
        row["start_utc"]: row for row in reference
    }
    tuned_by_start = {
        row["start_utc"]: row for row in tuned
    }

    reference_starts = set(reference_by_start)
    tuned_starts = set(tuned_by_start)
    shared = reference_starts & tuned_starts
    added = tuned_starts - reference_starts
    removed = reference_starts - tuned_starts

    changed_ends = [
        start for start in shared
        if reference_by_start[start]["end_utc"]
        != tuned_by_start[start]["end_utc"]
    ]

    summary = {
        "baseline_reference_candidates": len(reference),
        "baseline_tuned_candidates": len(tuned),
        "baseline_candidate_count_delta": len(tuned) - len(reference),
        "baseline_shared_starts": len(shared),
        "baseline_added_starts": len(added),
        "baseline_removed_starts": len(removed),
        "baseline_shared_starts_with_changed_end": len(changed_ends),
    }

    details = []
    for start in sorted(
        reference_starts | tuned_starts,
        key=lambda value: UTCDateTime(value),
    ):
        ref = reference_by_start.get(start)
        cur = tuned_by_start.get(start)

        if ref is None:
            status = "added"
        elif cur is None:
            status = "removed"
        elif ref["end_utc"] != cur["end_utc"]:
            status = "same_start_changed_end"
        else:
            status = "unchanged"

        details.append({
            "method": method,
            "tuned_off": tuned_off,
            "start_utc": start,
            "status": status,
            "reference_end_utc": ref["end_utc"] if ref else "",
            "tuned_end_utc": cur["end_utc"] if cur else "",
            "reference_duration_s": ref["duration_s"] if ref else "",
            "tuned_duration_s": cur["duration_s"] if cur else "",
        })

    return summary, details

def summarize_group(
    group_name,
    group_rows,
    setting,
    snr_db,
    baseline_candidates,
    injected_candidates,
    scored_hours,
):
    trial_count = len(group_rows)
    hits = sum(row["hit"] for row in group_rows)
    coverage = (
        float(np.mean([row["coverage_pct"] for row in group_rows]))
        if trial_count else 0.0
    )

    return {
        "method": setting["method"],
        "event_group": group_name,
        "target_snr_db": snr_db,
        "sta_s": setting["sta_s"],
        "lta_s": setting["lta_s"],
        "low_hz": setting["low_hz"],
        "high_hz": setting["high_hz"],
        "on_scale": setting["on_scale"],
        "off_scale": setting["off_scale"],
        "on": setting["on"],
        "off": setting["off"],
        "merge_gap_s": setting["merge_gap_s"],
        "trial_count": trial_count,
        "injected_hits": hits,
        "injected_misses": trial_count - hits,
        "mean_injected_duration_coverage_pct": coverage,
        "baseline_candidates": len(baseline_candidates),
        "baseline_candidates_per_hour": (
            len(baseline_candidates) / scored_hours
        ),
        "injected_candidates": len(injected_candidates),
        "injected_candidates_per_hour": (
            len(injected_candidates) / scored_hours
        ),
    }


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    templates = injection.load_templates()

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    prepared = prep.prepare_recording(
        day_start_utc=injection.DAY_START_UTC,
        inventory=inventory,
        blocks=prep.load_blocks(),
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=injection.PADDING_S,
    )

    fs = prepared.sampling_rate_hz
    if abs(fs - injection.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(f"Expected 50 Hz, got {fs} Hz")

    schedule = injection.build_schedule(
        templates,
        len(prepared.data),
        fs,
    )

    reference = prepared.data[
        round(20 * fs):round(120 * fs)
    ]

    scored_hours = (
        len(prepared.data) / fs - injection.SCORE_START_S
    ) / 3600.0
    if scored_hours <= 0:
        raise ValueError("Scored exposure must be positive")

    settings = make_settings()
    summary_rows = []
    trial_rows = []

    day_start = UTCDateTime(injection.DAY_START_UTC)
    reference_baselines = {}
    baseline_candidate_rows = []
    for setting_index, setting in enumerate(settings, start=1):
        method = setting["method"]
        config = injection.detector.DetectorConfig(
            fs=fs,
            sta_s=setting["sta_s"],
            lta_s=setting["lta_s"],
            low_hz=setting["low_hz"],
            high_hz=setting["high_hz"],
            merge_gap_s=MERGE_GAP_S,
            bands=injection.C_BANDS if method == "C" else (),
        )

        noise_power = injection.detector.estimate_noise_power(
            reference,
            config,
        )

        baseline_candidates = injection.detect_for_setting(
            prepared.data,
            prepared,
            setting,
            noise_power,
        )
        if method not in reference_baselines:
            reference_setting = dict(setting)
            reference_setting["on"] = ANCHORS[method]["on"]
            reference_setting["off"] = ANCHORS[method]["off"]

            reference_baselines[method] = injection.detect_for_setting(
                prepared.data,
                prepared,
                reference_setting,
                noise_power,
            )

        baseline_change, baseline_details = compare_baseline_candidates(
            reference_baselines[method],
            baseline_candidates,
            method,
            setting["off"],
        )
        baseline_candidate_rows.extend(baseline_details)
        print(
            f"[{setting_index}/{len(settings)}] "
            f"{method} ON={setting['on']:.5f} "
            f"OFF={setting['off']:.5f}; "
            f"baseline candidates={len(baseline_candidates)}",
            flush=True,
        )

        for snr_db in SNR_VALUES_DB:
            injected_data, trials = injection.make_injected_day(
                background=prepared.data,
                schedule=schedule,
                target_snr_db=snr_db,
                fs=fs,
            )

            injected_candidates = injection.detect_for_setting(
                injected_data,
                prepared,
                setting,
                noise_power,
            )

            baseline_groups = event_metrics(
                baseline_candidates,
                trials,
                day_start,
            )
            injected_groups = event_metrics(
                injected_candidates,
                trials,
                day_start,
            )

            for group_name in ("earthquake", "slope_collapse", "all"):
                base_rows = baseline_groups[group_name]
                injected_rows = injected_groups[group_name]

                summary = summarize_group(
                    group_name,
                    injected_rows,
                    setting,
                    snr_db,
                    baseline_candidates,
                    injected_candidates,
                    scored_hours,
                )
                summary.update(baseline_change)
                summary["baseline_event_window_hits"] = sum(
                    row["hit"] for row in base_rows
                )
                summary["new_hits_over_baseline"] = sum(
                    injected_rows[i]["hit"] and not base_rows[i]["hit"]
                    for i in range(len(injected_rows))
                )
                summary_rows.append(summary)

                for trial, base, detected in zip(
                    trials,
                    base_rows if group_name != "all"
                    else baseline_groups["all"],
                    injected_rows,
                ):
                    if group_name == "all":
                        trial_rows.append({
                            "method": method,
                            "target_snr_db": snr_db,
                            "on": setting["on"],
                            "off": setting["off"],
                            "event_group": trial["event_type"],
                            "trial": trial["trial"],
                            "recording_id": trial["recording_id"],
                            "event_duration_s": trial["event_duration_s"],
                            "baseline_hit": base["hit"],
                            "injected_hit": detected["hit"],
                            "new_hit_over_baseline": (
                                detected["hit"] and not base["hit"]
                            ),
                            "baseline_duration_coverage_pct": (
                                base["coverage_pct"]
                            ),
                            "injected_duration_coverage_pct": (
                                detected["coverage_pct"]
                            ),
                        })

            print(
                f"  SNR={snr_db:g} dB: "
                f"hits={summary_rows[-1]['injected_hits']}/"
                f"{summary_rows[-1]['trial_count']}, "
                f"new={summary_rows[-1]['new_hits_over_baseline']}, "
                f"coverage="
                f"{summary_rows[-1]['mean_injected_duration_coverage_pct']:.1f}%, "
                f"baseline candidates/h="
                f"{summary_rows[-1]['baseline_candidates_per_hour']:.2f}",
                flush=True,
            )

            del injected_data, injected_candidates
            gc.collect()

        del config, noise_power, baseline_candidates
        gc.collect()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_path = output_dir / "threshold_tuning_summary.csv"
    trials_path = output_dir / "threshold_tuning_trials.csv"
    write_csv(summary_path, summary_rows)
    write_csv(trials_path, trial_rows)
    write_csv(
    output_dir / "baseline_candidate_changes.csv",
    baseline_candidate_rows,
)

    print(f"\nsummary_csv={summary_path}")
    print(f"trial_detail_csv={trials_path}")
    print("The script does not select a winning setting.")


if __name__ == "__main__":
    main()