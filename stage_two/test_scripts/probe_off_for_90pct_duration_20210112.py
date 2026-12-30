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
TARGET_COVERAGE_PCT = 90.0
MERGE_GAP_S = 30.0

# Probe progressively lower OFF values from each method's
# highest-coverage setting in the latest sweep.
OFF_MULTIPLIERS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.1, 0.05)

METHODS = {
    "A": {
        "sta_s": 1.5,
        "lta_s": 60.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "best_coverage_off": 0.29315,
    },
    "B": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "best_coverage_off": 0.30955,
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 4.485,
        "best_coverage_off": 0.38357,
    },
}

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_off_target90_probe"
)


def make_settings():
    settings = []

    for method, values in METHODS.items():
        for multiplier in OFF_MULTIPLIERS:
            setting = dict(values)
            setting.update({
                "method": method,
                "off_multiplier": multiplier,
                "off": values["best_coverage_off"] * multiplier,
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

    return injection.detect_for_setting(
        data,
        prepared,
        setting,
        noise_power,
    )


def measure_trial(candidates, trial, day_start):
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

    return hit, coverage_pct


def append_catalogue_rows(
    rows,
    candidates,
    method,
    off,
    recording_type,
    snr_db="",
):
    for index, candidate in enumerate(candidates, start=1):
        rows.append({
            "method": method,
            "off": off,
            "recording_type": recording_type,
            "target_snr_db": snr_db,
            "candidate_index": index,
            "start_utc": candidate["start_utc"],
            "end_utc": candidate["end_utc"],
            "duration_s": candidate["duration_s"],
            "peak_amplitude_m_s": candidate["peak_amplitude_m_s"],
            "snr_db": candidate["snr_db"],
            "ends_at_boundary": candidate["ends_at_boundary"],
        })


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

    # Reuse the same day, templates, and placements for every setting.
    injected_runs = {}
    for snr_db in SNR_VALUES_DB:
        injected_data, trials = injection.make_injected_day(
            background=prepared.data,
            schedule=schedule,
            target_snr_db=snr_db,
            fs=fs,
        )
        injected_runs[snr_db] = (injected_data, trials)

    summary_rows = []
    trial_rows = []
    catalogue_rows = []

    settings = make_settings()
    day_start = UTCDateTime(injection.DAY_START_UTC)

    for index, setting in enumerate(settings, start=1):
        method = setting["method"]
        off = setting["off"]

        baseline_candidates = detect_candidates(
            prepared.data,
            prepared,
            reference,
            setting,
        )
        append_catalogue_rows(
            catalogue_rows,
            baseline_candidates,
            method,
            off,
            "baseline",
        )

        baseline_results_by_snr = {}

        for snr_db, (injected_data, trials) in injected_runs.items():
            injected_candidates = detect_candidates(
                injected_data,
                prepared,
                reference,
                setting,
            )
            append_catalogue_rows(
                catalogue_rows,
                injected_candidates,
                method,
                off,
                "injected",
                snr_db,
            )

            baseline_results = [
                measure_trial(baseline_candidates, trial, day_start)
                for trial in trials
            ]
            injected_results = [
                measure_trial(injected_candidates, trial, day_start)
                for trial in trials
            ]
            baseline_results_by_snr[snr_db] = baseline_results

            for event_group in ("earthquake", "slope_collapse", "all"):
                paired = []
                for trial, base, detected in zip(
                    trials,
                    baseline_results,
                    injected_results,
                ):
                    if (
                        event_group == "all"
                        or trial["event_type"] == event_group
                    ):
                        paired.append((trial, base, detected))

                trial_count = len(paired)
                hits = sum(detected[0] for _, _, detected in paired)
                baseline_hits = sum(base[0] for _, base, _ in paired)
                new_hits = sum(
                    detected[0] and not base[0]
                    for _, base, detected in paired
                )
                mean_coverage = (
                    float(np.mean([
                        detected[1] for _, _, detected in paired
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
                    "off": off,
                    "off_multiplier_from_best_coverage": (
                        setting["off_multiplier"]
                    ),
                    "merge_gap_s": MERGE_GAP_S,
                    "target_coverage_pct": TARGET_COVERAGE_PCT,
                    "mean_injected_duration_coverage_pct": mean_coverage,
                    "coverage_gap_to_target_pct": (
                        TARGET_COVERAGE_PCT - mean_coverage
                    ),
                    "trial_count": trial_count,
                    "injected_hits": hits,
                    "injected_misses": trial_count - hits,
                    "baseline_event_window_hits": baseline_hits,
                    "new_hits_over_baseline": new_hits,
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
                    for trial, base, detected in paired:
                        trial_rows.append({
                            "method": method,
                            "target_snr_db": snr_db,
                            "off": off,
                            "trial": trial["trial"],
                            "recording_id": trial["recording_id"],
                            "event_type": trial["event_type"],
                            "event_duration_s": trial["event_duration_s"],
                            "baseline_hit": base[0],
                            "injected_hit": detected[0],
                            "new_hit_over_baseline": (
                                detected[0] and not base[0]
                            ),
                            "baseline_duration_coverage_pct": base[1],
                            "injected_duration_coverage_pct": detected[1],
                        })

            total = summary_rows[-1]
            print(
                f"  SNR={snr_db:g} dB: "
                f"coverage={total['mean_injected_duration_coverage_pct']:.1f}% "
                f"(gap to 90={total['coverage_gap_to_target_pct']:.1f}), "
                f"hits={total['injected_hits']}/{total['trial_count']}, "
                f"new={total['new_hits_over_baseline']}",
                flush=True,
            )

        print(
            f"[{index}/{len(settings)}] {method} "
            f"ON={setting['on']:.5f} OFF={off:.5f}; "
            f"baseline candidates={len(baseline_candidates)}",
            flush=True,
        )
        gc.collect()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    summary_path = output_dir / "off_target90_summary.csv"
    trials_path = output_dir / "off_target90_trials.csv"
    catalogue_path = output_dir / "candidate_catalogue.csv"

    write_csv(summary_path, summary_rows)
    write_csv(trials_path, trial_rows)
    write_csv(catalogue_path, catalogue_rows)

    print(f"\nsummary_csv={summary_path}")
    print(f"trial_detail_csv={trials_path}")
    print(f"candidate_catalogue_csv={catalogue_path}")
    print("The script measures the 90% target; it does not assume or guarantee it.")

    for injected_data, _ in injected_runs.values():
        del injected_data
    gc.collect()


if __name__ == "__main__":
    main()