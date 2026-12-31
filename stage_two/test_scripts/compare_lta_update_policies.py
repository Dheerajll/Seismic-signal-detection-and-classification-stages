from pathlib import Path
import argparse
import csv
import sys

import numpy as np
from obspy import UTCDateTime

stage_two = Path.cwd().resolve()
scripts = stage_two / "scripts"
if not (scripts / "run_paired_local_injection_grid.py").is_file():
    raise SystemExit("Run this script from the stage_two directory.")
sys.path.insert(0, str(scripts))

import candidate_detector as detector
import recording_preparation as prep
import run_paired_local_injection_grid as grid


METHODS = {
    "A": dict(sta_s=3.5, lta_s=65.0, low_hz=0.5, high_hz=4.0,
              on=2.990, off=0.48859),
    "B": dict(sta_s=4.5, lta_s=50.0, low_hz=0.5, high_hz=4.0,
              on=2.530, off=0.66334),
    "C": dict(sta_s=2.5, lta_s=50.0, low_hz=0.5, high_hz=4.0,
              on=4.485, off=0.63929),
}
POLICIES = ("rolling", "frozen", "partial_bleed")
SELECTED_IDS = {"EQ11", "EQ05", "SC01"}
SNRS_DB = (0.0, 6.0)
BLEED_TAU_MULTIPLIER = 5.0
MERGE_GAP_S = 60.0
SCORE_START_S = 120.0


def write_csv(path, rows, empty_fields=()):
    fields = list(rows[0]) if rows else list(empty_fields)
    if not fields:
        raise ValueError(f"No columns specified for {path}")
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rolling_mean(values, window):
    values = np.asarray(values, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    right = np.arange(1, len(values) + 1)
    left = np.maximum(0, right - window)
    result = (cs[right] - cs[left]) / float(window)
    result[:window - 1] = np.nan
    return result


def policy_intervals(energies, fs, sta_s, lta_s, on, off, policy):
    """Rolling LTA while idle; frozen or slowly bleeding LTA while triggered."""
    nsta, nlta = round(sta_s * fs), round(lta_s * fs)
    if not 1 <= nsta <= nlta:
        raise ValueError("Invalid STA/LTA windows")

    energies = [np.asarray(x, dtype=np.float64) for x in energies]
    stas = [rolling_mean(x, nsta) for x in energies]
    rolling_ltas = [rolling_mean(x, nlta) for x in energies]
    if len({len(x) for x in energies}) != 1:
        raise ValueError("Energy arrays have different lengths")

    active = False
    start = frozen = bleed = None
    intervals = []
    alpha = 1.0 / max(1.0, BLEED_TAU_MULTIPLIER * lta_s * fs)

    for i in range(len(energies[0])):
        if not active or policy == "rolling":
            ltas = [x[i] for x in rolling_ltas]
        elif policy == "frozen":
            ltas = frozen
        else:
            for j, energy in enumerate(energies):
                bleed[j] += alpha * (energy[i] - bleed[j])
            ltas = bleed

        ratios = [
            sta[i] / lta
            for sta, lta in zip(stas, ltas)
            if np.isfinite(sta[i]) and np.isfinite(lta) and lta > 0
        ]
        ratio = max(ratios) if ratios else np.nan

        if not active:
            if np.isfinite(ratio) and ratio >= on:
                active, start = True, i
                frozen = [float(x[i]) for x in rolling_ltas]
                bleed = list(frozen)
        elif not np.isfinite(ratio) or ratio < off:
            intervals.append((start, i))
            active, start, frozen, bleed = False, None, None, None

    if active:
        intervals.append((start, len(energies[0])))
    return intervals


def make_energies(data, method, setting, noise_power, fs):
    if method == "C":
        energies = []
        for low, high in grid.C_BANDS:
            filtered = detector.filter_recording(data, low, high, fs)
            energies.append(detector.calculate_energy(filtered))
        filtered_for_catalogue = detector.filter_recording(
            data, setting["low_hz"], setting["high_hz"], fs
        )
        return energies, filtered_for_catalogue

    filtered = detector.filter_recording(
        data, setting["low_hz"], setting["high_hz"], fs
    )
    if method == "A":
        energy = detector.calculate_energy(filtered)
    else:
        energy = np.mean(filtered ** 2 / np.asarray(noise_power), axis=1)
    return [energy], filtered


def detect(data, prepared, method, policy, setting, noise_power):
    fs = prepared.sampling_rate_hz
    config = detector.DetectorConfig(
        fs=fs,
        sta_s=setting["sta_s"],
        lta_s=setting["lta_s"],
        low_hz=setting["low_hz"],
        high_hz=setting["high_hz"],
        merge_gap_s=MERGE_GAP_S,
        bands=grid.C_BANDS if method == "C" else (),
    )
    energies, filtered = make_energies(data, method, setting, noise_power, fs)
    intervals = policy_intervals(
        energies, fs, setting["sta_s"], setting["lta_s"],
        setting["on"], setting["off"], policy,
    )
    intervals = detector.merge_triggers(intervals, config)
    first_scored = round(SCORE_START_S * fs)
    intervals = [(a, b) for a, b in intervals if a >= first_scored]
    candidates = detector.make_catalogue(
        intervals, filtered, prepared.start_utc.datetime, method, config
    )
    return candidates


def trial_hit_count(candidates, trial, day_start):
    start = day_start + float(trial["arrival_s"]) - 5.0
    end = (
        day_start + float(trial["arrival_s"])
        + float(trial["event_duration_s"]) + 20.0
    )
    hits = 0
    for candidate in candidates:
        cstart = UTCDateTime(candidate["start_utc"])
        cend = UTCDateTime(candidate["end_utc"])
        hits += cstart <= end and cend >= start
    return hits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=stage_two / "outputs/detector_tests/injection_recovery"
        / "20210112_lta_update_comparison_v1",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")

    templates = [
        t for t in grid.load_templates()
        if t["recording_id"] in SELECTED_IDS
    ]
    if {t["recording_id"] for t in templates} != SELECTED_IDS:
        raise ValueError("Expected EQ11, EQ05, and SC01 templates")

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    prepared = prep.prepare_recording(
        day_start_utc=grid.DAY_START_UTC,
        inventory=inventory,
        blocks=prep.load_blocks(),
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=grid.PADDING_S,
    )
    fs = prepared.sampling_rate_hz
    if abs(fs - grid.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(f"Expected 50 Hz; got {fs}")

    schedule = grid.build_schedule(templates, len(prepared.data), fs)
    injected = {}
    trials = {}
    for snr in SNRS_DB:
        injected[snr], trials[snr] = grid.make_injected_day(
            prepared.data, schedule, snr, fs
        )

    scored_hours = (len(prepared.data) / fs - SCORE_START_S) / 3600.0
    summary, catalogue, settings_out = [], [], []

    for method, setting in METHODS.items():
        config = detector.DetectorConfig(
            fs=fs, sta_s=setting["sta_s"], lta_s=setting["lta_s"],
            low_hz=setting["low_hz"], high_hz=setting["high_hz"],
            merge_gap_s=MERGE_GAP_S,
            bands=grid.C_BANDS if method == "C" else (),
        )
        reference = prepared.data[round(20 * fs):round(120 * fs)]
        noise_power = detector.estimate_noise_power(reference, config)

        for policy in POLICIES:
            settings_out.append({
                "method": method, "policy": policy, **setting,
                "merge_gap_s": MERGE_GAP_S,
                "bleed_tau_multiplier": (
                    BLEED_TAU_MULTIPLIER if policy == "partial_bleed" else ""
                ),
            })
            baseline = detect(
                prepared.data, prepared, method, policy, setting, noise_power
            )
            for c in baseline:
                catalogue.append({
                    "method": method, "policy": policy, "run": "baseline", **c
                })

            for snr in SNRS_DB:
                found = detect(
                    injected[snr], prepared, method, policy, setting, noise_power
                )
                for c in found:
                    catalogue.append({
                        "method": method, "policy": policy,
                        "run": f"snr_{snr:g}_db", **c,
                    })
                for trial in trials[snr]:
                    summary.append({
                        "method": method,
                        "policy": policy,
                        "recording_id": trial["recording_id"],
                        "event_type": trial["event_type"],
                        "target_snr_db": snr,
                        "arrival_s": trial["arrival_s"],
                        "event_duration_s": trial["event_duration_s"],
                        "event_window_hit_count": trial_hit_count(
                            found, trial, prepared.start_utc
                        ),
                        "baseline_candidate_count": len(baseline),
                        "injected_candidate_count": len(found),
                        "baseline_candidates_per_hour": (
                            len(baseline) / scored_hours
                        ),
                        "scored_hours": scored_hours,
                    })

    output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(output_dir / "settings.csv", settings_out)
    write_csv(output_dir / "event_summary.csv", summary)
    write_csv(
        output_dir / "candidate_catalogues.csv",
        catalogue,
        empty_fields=("method", "policy", "run"),
    )
    print(f"output_dir={output_dir}")
    print(f"summary_csv={output_dir / 'event_summary.csv'}")
    print(f"candidate_csv={output_dir / 'candidate_catalogues.csv'}")


if __name__ == "__main__":
    main()