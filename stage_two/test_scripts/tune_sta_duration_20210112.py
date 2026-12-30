"""One-day STA sweep for selected KKN injection-recovery settings.

Only STA duration varies. LTA, bands, ON/OFF thresholds, merge gap,
templates, injection placements, and SNRs remain fixed. No setting is
selected automatically.
"""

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
MERGE_GAP_S = 60.0
SCORING_PADDING_BEFORE_S = 5.0
SCORING_PADDING_AFTER_S = 20.0

# Keep each method's original selected LTA fixed.
METHODS = {
    "A": {
        "sta_values_s": (1.5, 2.0, 2.5, 3.0, 3.5),
        "reference_sta_s": 1.5,
        "lta_s": 65.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "off": 0.48859,
    },
    "B": {
        "sta_values_s": (2.5, 3.0, 3.5, 4.0, 4.5),
        "reference_sta_s": 2.5,
        "lta_s": 50.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "off": 0.66334,
    },
    "C": {
        "sta_values_s": (2.5, 3.0, 3.5, 4.0, 4.5),
        "reference_sta_s": 2.5,
        "lta_s": 50.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 4.485,
        "off": 0.63929,
    },
}

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_sta_duration_tuning"
)


def make_settings():
    settings = []

    for method, values in METHODS.items():
        for sta_s in values["sta_values_s"]:
            setting = {
                key: value
                for key, value in values.items()
                if key not in ("sta_values_s", "reference_sta_s")
            }
            setting.update({
                "method": method,
                "sta_s": float(sta_s),
                "reference_sta_s": float(values["reference_sta_s"]),
                "merge_gap_s": MERGE_GAP_S,
            })

            if not 0 < setting["sta_s"] < setting["lta_s"]:
                raise ValueError(
                    f"Invalid STA/LTA for {method}: "
                    f"{setting['sta_s']}/{setting['lta_s']}"
                )
            if not 0 < setting["off"] < setting["on"]:
                raise ValueError(
                    f"Invalid ON/OFF pair for {method}: "
                    f"{setting['on']}/{setting['off']}"
                )

            settings.append(setting)

    return settings


def make_config(setting, fs, sta_s=None):
    method = setting["method"]
    return injection.detector.DetectorConfig(
        fs=fs,
        sta_s=float(setting["sta_s"] if sta_s is None else sta_s),
        lta_s=float(setting["lta_s"]),
        low_hz=float(setting["low_hz"]),
        high_hz=float(setting["high_hz"]),
        merge_gap_s=MERGE_GAP_S,
        bands=injection.C_BANDS if method == "C" else (),
    )


def detect_candidates(data, prepared, setting, fixed_noise_power):
    return injection.detect_for_setting(
        data,
        prepared,
        setting,
        fixed_noise_power,
    )


def find_matches(candidates, event_start, event_end):
    search_start = event_start - SCORING_PADDING_BEFORE_S
    search_end = event_end + SCORING_PADDING_AFTER_S
    matches = []

    for candidate in candidates:
        start = UTCDateTime(candidate["start_utc"])
        end = UTCDateTime(candidate["end_utc"])

        if start <= search_end and end >= search_start:
            matches.append((start, end, candidate))

    return sorted(matches, key=lambda item: item[0])


def union_coverage_seconds(matches, event_start, event_end):
    intersections = []

    for start, end, _ in matches:
        left = max(start, event_start)
        right = min(end, event_end)
        if right > left:
            intersections.append((left, right))

    if not intersections:
        return 0.0

    intersections.sort(key=lambda pair: pair[0])
    covered = 0.0
    current_start, current_end = intersections[0]

    for start, end in intersections[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            covered += current_end - current_start
            current_start, current_end = start, end

    return covered + (current_end - current_start)


def event_metrics(candidates, trial, day_start):
    event_start = day_start + float(trial["arrival_s"])
    event_end = event_start + float(trial["event_duration_s"])
    matches = find_matches(candidates, event_start, event_end)
    covered_s = union_coverage_seconds(matches, event_start, event_end)
    duration_s = event_end - event_start

    if matches:
        # Outer-envelope boundary errors use the earliest and latest matching
        # candidate. The CSV also reports match count and union-covered seconds.
        start_error_s = matches[0][0] - event_start
        end_error_s = matches[-1][1] - event_end
        envelope_duration_s = matches[-1][1] - matches[0][0]
    else:
        start_error_s = ""
        end_error_s = ""
        envelope_duration_s = ""

    return {
        "event_start": event_start,
        "event_end": event_end,
        "hit": bool(matches),
        "match_count": len(matches),
        "coverage_pct": 100.0 * covered_s / duration_s,
        "covered_s": covered_s,
        "start_error_s": start_error_s,
        "end_error_s": end_error_s,
        "envelope_duration_s": envelope_duration_s,
    }


def candidate_activity(candidates, scored_start, scored_end, scored_hours):
    intervals = []
    longest_s = 0.0

    for candidate in candidates:
        start = max(UTCDateTime(candidate["start_utc"]), scored_start)
        end = min(UTCDateTime(candidate["end_utc"]), scored_end)

        if end > start:
            intervals.append((start, end))
            longest_s = max(longest_s, end - start)

    if not intervals:
        active_s = 0.0
    else:
        intervals.sort(key=lambda pair: pair[0])
        active_s = 0.0
        current_start, current_end = intervals[0]

        for start, end in intervals[1:]:
            if start <= current_end:
                current_end = max(current_end, end)
            else:
                active_s += current_end - current_start
                current_start, current_end = start, end

        active_s += current_end - current_start

    exposure_s = scored_hours * 3600.0

    return {
        "candidate_count": len(candidates),
        "candidates_per_hour": len(candidates) / scored_hours,
        "active_s": active_s,
        "active_h": active_s / 3600.0,
        "active_pct": 100.0 * active_s / exposure_s,
        "longest_candidate_s": longest_s,
    }


def percentile_or_blank(values, percentile):
    return float(np.percentile(values, percentile)) if values else ""


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_group(
    method,
    setting,
    snr_db,
    event_group,
    event_rows,
    baseline_activity,
    injected_activity,
    scored_hours,
):
    selected = [
        row for row in event_rows
        if event_group == "all" or row["event_type"] == event_group
    ]
    hits = [row for row in selected if row["injected_hit"]]
    baseline_hits = sum(row["baseline_hit"] for row in selected)
    injected_hits = len(hits)
    new_hits = sum(row["new_hit_over_baseline"] for row in selected)

    coverage = [row["injected_union_coverage_pct"] for row in selected]
    baseline_coverage = [
        row["baseline_union_coverage_pct"] for row in selected
    ]
    recovered_s = [
        row["injected_recovered_duration_s"] for row in selected
    ]

    start_errors = [
        abs(row["injected_outer_start_error_s"])
        for row in hits
        if row["injected_outer_start_error_s"] != ""
    ]
    end_errors = [
        abs(row["injected_outer_end_error_s"])
        for row in hits
        if row["injected_outer_end_error_s"] != ""
    ]

    mean_coverage_gain = (
        float(np.mean(
            np.asarray(coverage) - np.asarray(baseline_coverage)
        ))
        if coverage else 0.0
    )

    return {
        "method": method,
        "event_group": event_group,
        "target_snr_db": snr_db,
        "sta_s": setting["sta_s"],
        "reference_sta_s": setting["reference_sta_s"],
        "lta_s": setting["lta_s"],
        "is_reference_sta": (
            setting["sta_s"] == setting["reference_sta_s"]
        ),
        "low_hz": setting["low_hz"],
        "high_hz": setting["high_hz"],
        "on": setting["on"],
        "off": setting["off"],
        "merge_gap_s": MERGE_GAP_S,
        "trial_count": len(selected),
        "baseline_event_window_hits": baseline_hits,
        "injected_hits": injected_hits,
        "injected_misses": len(selected) - injected_hits,
        "new_hits_over_baseline": new_hits,
        "injected_hit_rate_pct": (
            100.0 * injected_hits / len(selected) if selected else 0.0
        ),
        "mean_injected_duration_coverage_pct": (
            float(np.mean(coverage)) if coverage else 0.0
        ),
        "median_injected_duration_coverage_pct": (
            float(np.median(coverage)) if coverage else 0.0
        ),
        "p10_injected_duration_coverage_pct": (
            percentile_or_blank(coverage, 10)
        ),
        "mean_baseline_duration_coverage_pct": (
            float(np.mean(baseline_coverage))
            if baseline_coverage else 0.0
        ),
        "mean_coverage_gain_vs_baseline_pct_points": mean_coverage_gain,
        "mean_injected_recovered_duration_s": (
            float(np.mean(recovered_s)) if recovered_s else 0.0
        ),
        "median_injected_recovered_duration_s": (
            float(np.median(recovered_s)) if recovered_s else 0.0
        ),
        "mean_injected_recovered_duration_min": (
            float(np.mean(recovered_s)) / 60.0 if recovered_s else 0.0
        ),
        "multi_candidate_hit_trials": sum(
            row["injected_match_count"] > 1 for row in hits
        ),
        "mean_injected_candidates_in_event_window": (
            float(np.mean([
                row["injected_match_count"] for row in selected
            ]))
            if selected else 0.0
        ),
        "median_abs_outer_start_error_s": (
            percentile_or_blank(start_errors, 50)
        ),
        "p90_abs_outer_start_error_s": (
            percentile_or_blank(start_errors, 90)
        ),
        "median_abs_outer_end_error_s": (
            percentile_or_blank(end_errors, 50)
        ),
        "p90_abs_outer_end_error_s": (
            percentile_or_blank(end_errors, 90)
        ),
        "baseline_candidates": baseline_activity["candidate_count"],
        "baseline_candidates_per_hour": (
            baseline_activity["candidates_per_hour"]
        ),
        "baseline_active_hours_union": baseline_activity["active_h"],
        "baseline_active_pct_union": baseline_activity["active_pct"],
        "baseline_longest_candidate_s": (
            baseline_activity["longest_candidate_s"]
        ),
        "injected_candidates": injected_activity["candidate_count"],
        "injected_candidates_per_hour": (
            injected_activity["candidates_per_hour"]
        ),
        "injected_active_hours_union": injected_activity["active_h"],
        "injected_active_pct_union": injected_activity["active_pct"],
        "injected_longest_candidate_s": (
            injected_activity["longest_candidate_s"]
        ),
        "scored_exposure_h": scored_hours,
    }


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

    schedule = injection.build_schedule(templates, len(prepared.data), fs)

    # Same fixed reference segment for B channel weights across all STA values.
    reference_noise = prepared.data[round(20 * fs):round(120 * fs)]

    scored_hours = (
        len(prepared.data) / fs - injection.SCORE_START_S
    ) / 3600.0
    if scored_hours <= 0:
        raise ValueError("Scored exposure must be positive")

    injected_runs = {}
    for snr_db in SNR_VALUES_DB:
        injected_data, trials = injection.make_injected_day(
            background=prepared.data,
            schedule=schedule,
            target_snr_db=snr_db,
            fs=fs,
        )
        injected_runs[snr_db] = (injected_data, trials)

    settings = make_settings()
    summary_rows = []
    trial_rows = []
    baseline_rows = []

    day_start = UTCDateTime(injection.DAY_START_UTC)
    scored_start = day_start + injection.SCORE_START_S
    scored_end = day_start + len(prepared.data) / fs

    # Calculate the fixed B channel weights once per method using its original
    # STA/LTA configuration; STA changes do not change this reference estimate.
    fixed_noise_by_method = {}
    for method, values in METHODS.items():
        reference_setting = {
            "method": method,
            "sta_s": values["reference_sta_s"],
            "lta_s": values["lta_s"],
            "low_hz": values["low_hz"],
            "high_hz": values["high_hz"],
        }
        fixed_noise_by_method[method] = (
            injection.detector.estimate_noise_power(
                reference_noise,
                make_config(reference_setting, fs),
            )
        )

    for setting_index, setting in enumerate(settings, start=1):
        method = setting["method"]
        fixed_noise_power = fixed_noise_by_method[method]

        baseline_candidates = detect_candidates(
            prepared.data, prepared, setting, fixed_noise_power
        )
        baseline_activity = candidate_activity(
            baseline_candidates,
            scored_start,
            scored_end,
            scored_hours,
        )

        print(
            f"[{setting_index}/{len(settings)}] {method} "
            f"STA={setting['sta_s']:g}s "
            f"LTA={setting['lta_s']:g}s "
            f"baseline candidates={baseline_activity['candidate_count']}, "
            f"active={baseline_activity['active_pct']:.1f}%",
            flush=True,
        )

        for snr_db, (injected_data, trials) in injected_runs.items():
            injected_candidates = detect_candidates(
                injected_data, prepared, setting, fixed_noise_power
            )
            injected_activity = candidate_activity(
                injected_candidates,
                scored_start,
                scored_end,
                scored_hours,
            )

            per_trial = []

            for trial in trials:
                baseline = event_metrics(
                    baseline_candidates, trial, day_start
                )
                detected = event_metrics(
                    injected_candidates, trial, day_start
                )

                row = {
                    "method": method,
                    "target_snr_db": snr_db,
                    "sta_s": setting["sta_s"],
                    "reference_sta_s": setting["reference_sta_s"],
                    "lta_s": setting["lta_s"],
                    "on": setting["on"],
                    "off": setting["off"],
                    "merge_gap_s": MERGE_GAP_S,
                    "trial": trial["trial"],
                    "recording_id": trial["recording_id"],
                    "event_type": trial["event_type"],
                    "event_duration_s": trial["event_duration_s"],
                    "event_start_utc": baseline["event_start"].isoformat(),
                    "event_end_utc": baseline["event_end"].isoformat(),
                    "baseline_hit": baseline["hit"],
                    "injected_hit": detected["hit"],
                    "new_hit_over_baseline": (
                        detected["hit"] and not baseline["hit"]
                    ),
                    "baseline_match_count": baseline["match_count"],
                    "injected_match_count": detected["match_count"],
                    "baseline_union_coverage_pct": baseline["coverage_pct"],
                    "injected_union_coverage_pct": detected["coverage_pct"],
                    "baseline_recovered_duration_s": baseline["covered_s"],
                    "injected_recovered_duration_s": detected["covered_s"],
                    "injected_recovered_duration_min": (
                        detected["covered_s"] / 60.0
                    ),
                    "coverage_gain_pct_points": (
                        detected["coverage_pct"] - baseline["coverage_pct"]
                    ),
                    "injected_outer_start_error_s": (
                        detected["start_error_s"]
                    ),
                    "injected_outer_end_error_s": (
                        detected["end_error_s"]
                    ),
                    "injected_outer_envelope_duration_s": (
                        detected["envelope_duration_s"]
                    ),
                }
                per_trial.append(row)
                trial_rows.append(row)

            for event_group in ("all", "earthquake", "slope_collapse"):
                summary_rows.append(summarize_group(
                    method=method,
                    setting=setting,
                    snr_db=snr_db,
                    event_group=event_group,
                    event_rows=per_trial,
                    baseline_activity=baseline_activity,
                    injected_activity=injected_activity,
                    scored_hours=scored_hours,
                ))

            mean_coverage = np.mean([
                row["injected_union_coverage_pct"] for row in per_trial
            ])
            hits = sum(row["injected_hit"] for row in per_trial)
            new_hits = sum(
                row["new_hit_over_baseline"] for row in per_trial
            )

            print(
                f"  SNR={snr_db:g} dB: hits={hits}/{len(per_trial)}, "
                f"new={new_hits}, "
                f"mean union coverage={mean_coverage:.1f}%, "
                f"injected active={injected_activity['active_pct']:.1f}%",
                flush=True,
            )

        baseline_rows.append({
            "method": method,
            "sta_s": setting["sta_s"],
            "reference_sta_s": setting["reference_sta_s"],
            "lta_s": setting["lta_s"],
            "is_reference_sta": (
                setting["sta_s"] == setting["reference_sta_s"]
            ),
            "low_hz": setting["low_hz"],
            "high_hz": setting["high_hz"],
            "on": setting["on"],
            "off": setting["off"],
            "merge_gap_s": MERGE_GAP_S,
            **baseline_activity,
        })

        gc.collect()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_path = output_dir / "sta_tuning_summary.csv"
    trial_path = output_dir / "sta_tuning_trials.csv"
    baseline_path = output_dir / "sta_baseline_candidates.csv"

    write_csv(summary_path, summary_rows)
    write_csv(trial_path, trial_rows)
    write_csv(baseline_path, baseline_rows)

    print(f"\nsummary_csv={summary_path}")
    print(f"trial_detail_csv={trial_path}")
    print(f"baseline_candidate_metrics_csv={baseline_path}")
    print("No setting is selected automatically.")

    for injected_data, _ in injected_runs.values():
        del injected_data

    gc.collect()


if __name__ == "__main__":
    main()