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
MERGE_GAP_S = 30.0

# Sweep 0%, 10%, 20%, 30%, and 40% lower than the current best OFF.
OFF_MULTIPLIERS = (1.0, 0.9, 0.8, 0.7, 0.6)

METHODS = {
    "A": {
        "sta_s": 1.5,
        "lta_s": 60.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "current_best_off": 0.48859,
    },
    "B": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "current_best_off": 0.44222,
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 4.485,
        "current_best_off": 0.63929,
    },
}

OFF_VALUES = {
    "A": (0.48859, 0.43973, 0.39087, 0.34201, 0.29315),
    # Keep 0.51593 as the higher-coverage tradeoff reference for B.
    "B": (0.51593, 0.44222, 0.39800, 0.35378, 0.30955),
    "C": (0.63929, 0.57536, 0.51143, 0.44750, 0.38357),
}

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_off_threshold_followup2"
)

def make_settings():
    settings = []

    for method, values in METHODS.items():
        for off in OFF_VALUES[method]:
            setting = dict(values)
            setting.update({
                "method": method,
                "off": off,
                "off_multiplier": off / values["current_best_off"],
                "merge_gap_s": MERGE_GAP_S,
            })

            if not 0 < setting["off"] < setting["on"]:
                raise ValueError(
                    f"Invalid {method} ON/OFF pair: "
                    f"{setting['on']}/{setting['off']}"
                )

            settings.append(setting)

    return settings


def detect_candidates(data, prepared, reference, setting):
    method = setting["method"]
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
        reference,
        config,
    )

    candidates = injection.detect_for_setting(
        data,
        prepared,
        setting,
        noise_power,
    )

    return candidates


def candidate_trial_metrics(candidates, trials, day_start):
    results = []

    for trial in trials:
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

        results.append({
            "trial": trial,
            "hit": hit,
            "coverage_pct": coverage_pct,
        })

    return results


def compare_baseline_candidates(method, reference, tuned, off):
    reference_by_start = {
        candidate["start_utc"]: candidate for candidate in reference
    }
    tuned_by_start = {
        candidate["start_utc"]: candidate for candidate in tuned
    }

    rows = []
    for start in sorted(
        set(reference_by_start) | set(tuned_by_start),
        key=lambda value: UTCDateTime(value),
    ):
        ref = reference_by_start.get(start)
        cur = tuned_by_start.get(start)

        if ref is None:
            status = "added"
            duration_delta = ""
        elif cur is None:
            status = "removed_or_merged"
            duration_delta = ""
        elif ref["end_utc"] == cur["end_utc"]:
            status = "unchanged"
            duration_delta = 0.0
        else:
            status = "same_start_changed_end"
            duration_delta = (
                float(cur["duration_s"]) - float(ref["duration_s"])
            )

        rows.append({
            "method": method,
            "reference_off": METHODS[method]["current_best_off"],
            "tested_off": off,
            "start_utc": start,
            "status": status,
            "reference_end_utc": ref["end_utc"] if ref else "",
            "tested_end_utc": cur["end_utc"] if cur else "",
            "reference_duration_s": ref["duration_s"] if ref else "",
            "tested_duration_s": cur["duration_s"] if cur else "",
            "duration_change_s": duration_delta,
        })

    return rows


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

    reference_noise = prepared.data[
        round(20 * fs):round(120 * fs)
    ]

    scored_hours = (
        len(prepared.data) / fs - injection.SCORE_START_S
    ) / 3600.0
    if scored_hours <= 0:
        raise ValueError("Scored exposure must be positive")

    # Build each injected day once; reuse the same placements for all settings.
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
    baseline_change_rows = []

    day_start = UTCDateTime(injection.DAY_START_UTC)
    reference_baselines = {}

    for index, setting in enumerate(settings, start=1):
        method = setting["method"]

        baseline_candidates = detect_candidates(
            prepared.data,
            prepared,
            reference_noise,
            setting,
        )

        if method not in reference_baselines:
            reference_setting = dict(setting)
            reference_setting["off"] = METHODS[method]["current_best_off"]
            reference_baselines[method] = detect_candidates(
                prepared.data,
                prepared,
                reference_noise,
                reference_setting,
            )

        baseline_change_rows.extend(
            compare_baseline_candidates(
                method,
                reference_baselines[method],
                baseline_candidates,
                setting["off"],
            )
        )

        print(
            f"[{index}/{len(settings)}] {method} "
            f"ON={setting['on']:.5f} OFF={setting['off']:.5f}; "
            f"baseline candidates={len(baseline_candidates)}",
            flush=True,
        )

        for snr_db, (injected_data, trials) in injected_runs.items():
            injected_candidates = detect_candidates(
                injected_data,
                prepared,
                reference_noise,
                setting,
            )

            baseline_metrics = candidate_trial_metrics(
                baseline_candidates,
                trials,
                day_start,
            )
            injected_metrics = candidate_trial_metrics(
                injected_candidates,
                trials,
                day_start,
            )

            for event_group in ("earthquake", "slope_collapse", "all"):
                paired = []
                for base, detected in zip(
                    baseline_metrics,
                    injected_metrics,
                ):
                    event_type = base["trial"]["event_type"]
                    if (
                        event_group == "all"
                        or event_type == event_group
                    ):
                        paired.append((base, detected))

                trial_count = len(paired)
                hits = sum(detected["hit"] for _, detected in paired)
                baseline_hits = sum(
                    base["hit"] for base, _ in paired
                )
                new_hits = sum(
                    detected["hit"] and not base["hit"]
                    for base, detected in paired
                )
                mean_coverage = (
                    float(np.mean([
                        detected["coverage_pct"]
                        for _, detected in paired
                    ]))
                    if paired else 0.0
                )

                summary_rows.append({
                    "method": method,
                    "event_group": event_group,
                    "target_snr_db": snr_db,
                    "sta_s": setting["sta_s"],
                    "lta_s": setting["lta_s"],
                    "low_hz": setting["low_hz"],
                    "high_hz": setting["high_hz"],
                    "on": setting["on"],
                    "off": setting["off"],
                    "off_multiplier_from_current_best": (
                        setting["off_multiplier"]
                    ),
                    "merge_gap_s": MERGE_GAP_S,
                    "trial_count": trial_count,
                    "injected_hits": hits,
                    "injected_misses": trial_count - hits,
                    "baseline_event_window_hits": baseline_hits,
                    "new_hits_over_baseline": new_hits,
                    "mean_injected_duration_coverage_pct": mean_coverage,
                    "baseline_candidates": len(baseline_candidates),
                    "baseline_candidates_per_hour": (
                        len(baseline_candidates) / scored_hours
                    ),
                    "injected_candidates": len(injected_candidates),
                    "injected_candidates_per_hour": (
                        len(injected_candidates) / scored_hours
                    ),
                })

                if event_group == "all":
                    for base, detected in paired:
                        trial = detected["trial"]
                        trial_rows.append({
                            "method": method,
                            "target_snr_db": snr_db,
                            "on": setting["on"],
                            "off": setting["off"],
                            "trial": trial["trial"],
                            "recording_id": trial["recording_id"],
                            "event_type": trial["event_type"],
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

            total_row = summary_rows[-1]
            print(
                f"  SNR={snr_db:g} dB: "
                f"hits={total_row['injected_hits']}/"
                f"{total_row['trial_count']}, "
                f"new={total_row['new_hits_over_baseline']}, "
                f"coverage="
                f"{total_row['mean_injected_duration_coverage_pct']:.1f}%, "
                f"baseline candidates/h="
                f"{total_row['baseline_candidates_per_hour']:.2f}",
                flush=True,
            )

        gc.collect()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_path = output_dir / "off_followup_summary.csv"
    trials_path = output_dir / "off_followup_trials.csv"
    baseline_path = output_dir / "baseline_candidate_changes.csv"

    write_csv(summary_path, summary_rows)
    write_csv(trials_path, trial_rows)
    write_csv(baseline_path, baseline_change_rows)

    print(f"\nsummary_csv={summary_path}")
    print(f"trial_detail_csv={trials_path}")
    print(f"baseline_candidate_changes_csv={baseline_path}")
    print("No setting is selected automatically.")

    for injected_data, _ in injected_runs.values():
        del injected_data
    gc.collect()


if __name__ == "__main__":
    main()