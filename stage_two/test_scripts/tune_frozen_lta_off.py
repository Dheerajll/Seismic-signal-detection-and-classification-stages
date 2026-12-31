from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS))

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
OFF_FACTORS = (1.5, 1.75, 2.0, 2.15)
SNRS_DB = (0.0, 6.0)
SCORE_START_S = 120.0
MERGE_GAP_S = 60.0


def rolling_mean(values, window):
    values = np.asarray(values, dtype=np.float64)
    csum = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    right = np.arange(1, len(values) + 1)
    left = np.maximum(0, right - window)
    result = (csum[right] - csum[left]) / float(window)
    result[:window - 1] = np.nan
    return result


def frozen_intervals(energies, fs, setting):
    """Rolling LTA while idle; freeze its value after ON until OFF."""
    nsta = round(setting["sta_s"] * fs)
    nlta = round(setting["lta_s"] * fs)

    energies = [np.asarray(x, dtype=np.float64) for x in energies]
    stas = [rolling_mean(x, nsta) for x in energies]
    rolling_ltas = [rolling_mean(x, nlta) for x in energies]

    active = False
    start = None
    frozen = None
    intervals = []

    for i in range(len(energies[0])):
        ltas = frozen if active else [x[i] for x in rolling_ltas]
        ratios = [
            sta[i] / lta
            for sta, lta in zip(stas, ltas)
            if np.isfinite(sta[i]) and np.isfinite(lta) and lta > 0
        ]
        ratio = max(ratios) if ratios else np.nan

        if not active:
            if np.isfinite(ratio) and ratio >= setting["on"]:
                active = True
                start = i
                frozen = [float(x[i]) for x in rolling_ltas]
        elif not np.isfinite(ratio) or ratio < setting["off"]:
            intervals.append((start, i))
            active = False
            start = None
            frozen = None

    if active:
        intervals.append((start, len(energies[0])))

    config = detector.DetectorConfig(
        fs=fs,
        sta_s=setting["sta_s"],
        lta_s=setting["lta_s"],
        low_hz=setting["low_hz"],
        high_hz=setting["high_hz"],
        merge_gap_s=MERGE_GAP_S,
        bands=grid.C_BANDS if setting["method"] == "C" else (),
    )
    intervals = detector.merge_triggers(intervals, config)
    first_scored = round(SCORE_START_S * fs)
    return [(a, b) for a, b in intervals if a >= first_scored]


def energy_arrays(data, method, setting, noise_power, fs):
    if method == "C":
        result = []
        for low, high in grid.C_BANDS:
            band = detector.filter_recording(data, low, high, fs)
            result.append(detector.calculate_energy(band))
        return result

    filtered = detector.filter_recording(
        data, setting["low_hz"], setting["high_hz"], fs
    )
    if method == "A":
        energy = detector.calculate_energy(filtered)
    else:
        energy = np.mean(filtered ** 2 / np.asarray(noise_power), axis=1)
    return [energy]


def union_seconds(intervals, low, high, fs):
    clipped = []
    for start, end in intervals:
        left = max(low, start / fs)
        right = min(high, end / fs)
        if right > left:
            clipped.append((left, right))

    if not clipped:
        return 0.0

    clipped.sort()
    total = 0.0
    left, right = clipped[0]
    for next_left, next_right in clipped[1:]:
        if next_left <= right:
            right = max(right, next_right)
        else:
            total += right - left
            left, right = next_left, next_right
    return total + right - left


def event_hit(intervals, trial, fs):
    start = float(trial["arrival_s"]) - 5.0
    end = (
        float(trial["arrival_s"])
        + float(trial["event_duration_s"])
        + 20.0
    )
    return any(
        a / fs <= end and b / fs >= start
        for a, b in intervals
    )


def evaluate(intervals, trial_rows, fs, scored_seconds):
    occupied_pct = 100.0 * union_seconds(
        intervals, SCORE_START_S, scored_seconds, fs
    ) / (scored_seconds - SCORE_START_S)

    baseline_hits = sum(event_hit(intervals, t, fs) for t in trial_rows)
    coverages = []
    for trial in trial_rows:
        start = float(trial["arrival_s"])
        end = start + float(trial["event_duration_s"])
        duration = end - start
        covered = union_seconds(intervals, start, end, fs)
        coverages.append(100.0 * covered / duration)

    return {
        "candidate_count": len(intervals),
        "starts_per_hour": len(intervals)
            / ((scored_seconds - SCORE_START_S) / 3600.0),
        "occupied_pct": occupied_pct,
        "hits": baseline_hits,
        "mean_coverage": float(np.mean(coverages)),
    }


def main():
    templates = grid.load_templates()
    if len(templates) != 24:
        raise ValueError(f"Expected 24 templates, found {len(templates)}")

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
    scored_seconds = len(prepared.data) / fs

    # Baseline detector intervals for every method and OFF value.
    baseline_intervals = {}
    for method, base in METHODS.items():
        setting = {**base, "method": method}
        config = detector.DetectorConfig(
            fs=fs, sta_s=setting["sta_s"], lta_s=setting["lta_s"],
            low_hz=setting["low_hz"], high_hz=setting["high_hz"],
            merge_gap_s=MERGE_GAP_S,
            bands=grid.C_BANDS if method == "C" else (),
        )
        reference = prepared.data[round(20 * fs):round(120 * fs)]
        noise_power = detector.estimate_noise_power(reference, config)
        energies = energy_arrays(
            prepared.data, method, setting, noise_power, fs
        )

        for factor in OFF_FACTORS:
            tuned = {**setting, "off": base["off"] * factor}
            baseline_intervals[(method, factor)] = frozen_intervals(
                energies, fs, tuned
            )

    results = {}
    for snr_db in SNRS_DB:
        injected, trials = grid.make_injected_day(
            prepared.data, schedule, snr_db, fs
        )
        if len(trials) != 24:
            raise ValueError(f"Expected 24 injected templates; got {len(trials)}")

        for method, base in METHODS.items():
            setting = {**base, "method": method}
            config = detector.DetectorConfig(
                fs=fs, sta_s=setting["sta_s"], lta_s=setting["lta_s"],
                low_hz=setting["low_hz"], high_hz=setting["high_hz"],
                merge_gap_s=MERGE_GAP_S,
                bands=grid.C_BANDS if method == "C" else (),
            )
            reference = prepared.data[round(20 * fs):round(120 * fs)]
            noise_power = detector.estimate_noise_power(reference, config)
            energies = energy_arrays(
                injected, method, setting, noise_power, fs
            )

            for factor in OFF_FACTORS:
                tuned = {**setting, "off": base["off"] * factor}
                intervals = frozen_intervals(energies, fs, tuned)
                base_intervals = baseline_intervals[(method, factor)]

                base_metrics = evaluate(
                    base_intervals, trials, fs, scored_seconds
                )
                inj_metrics = evaluate(
                    intervals, trials, fs, scored_seconds
                )

                new_hits = sum(
                    event_hit(intervals, trial, fs)
                    and not event_hit(base_intervals, trial, fs)
                    for trial in trials
                )

                results[(method, factor, snr_db)] = {
                    "off": tuned["off"],
                    "baseline": base_metrics,
                    "injected": inj_metrics,
                    "new_hits": new_hits,
                }

        del injected

    print("Frozen-LTA OFF-threshold comparison; all 24 templates")
    print(
        "method OFF increase OFF value SNR  "
        "baseline starts/h injected starts/h baseline occ% injected occ% "
        "hits base->injected new hits coverage base->injected"
    )
    for method, base in METHODS.items():
        for factor in OFF_FACTORS:
            for snr_db in SNRS_DB:
                r = results[(method, factor, snr_db)]
                b, inj = r["baseline"], r["injected"]
                print(
                    f"{method:>2} {(factor - 1) * 100:>10.0f}% "
                    f"{r['off']:>9.5f} {snr_db:>3.0f} "
                    f"{b['starts_per_hour']:>17.3f} "
                    f"{inj['starts_per_hour']:>17.3f} "
                    f"{b['occupied_pct']:>11.2f} "
                    f"{inj['occupied_pct']:>11.2f} "
                    f"{b['hits']:>2}/24 -> {inj['hits']:>2}/24 "
                    f"{r['new_hits']:>3}/24 "
                    f"{b['mean_coverage']:>7.1f}% -> "
                    f"{inj['mean_coverage']:.1f}%"
                )

    # Display-only plots; this script writes no output files.
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True)

    for col, method in enumerate(METHODS):
        x = np.asarray([(f - 1) * 100 for f in OFF_FACTORS])

        for snr_db, color in ((0.0, "tab:blue"), (6.0, "tab:orange")):
            rows = [results[(method, f, snr_db)] for f in OFF_FACTORS]
            axes[0, col].plot(
                x,
                [r["injected"]["mean_coverage"] for r in rows],
                marker="o", color=color, label=f"injected {snr_db:g} dB",
            )
            axes[1, col].plot(
                x,
                [r["injected"]["occupied_pct"] for r in rows],
                marker="o", color=color, label=f"injected {snr_db:g} dB",
            )

        baseline_rows = [
            results[(method, f, 0.0)]["baseline"] for f in OFF_FACTORS
        ]
        axes[0, col].plot(
            x, [r["mean_coverage"] for r in baseline_rows],
            linestyle="--", color="black", marker="x",
            label="baseline coverage",
        )
        axes[1, col].plot(
            x, [r["occupied_pct"] for r in baseline_rows],
            linestyle="--", color="black", marker="x",
            label="baseline occupancy",
        )

        axes[0, col].set_title(f"Method {method}")
        axes[0, col].set_ylabel("Mean event duration covered (%)")
        axes[1, col].set_ylabel("Full-day candidate occupancy (%)")
        axes[1, col].set_xlabel("OFF increase over current value (%)")
        axes[1, col].set_xticks(x)
        axes[0, col].grid(True, alpha=0.25)
        axes[1, col].grid(True, alpha=0.25)

    axes[0, 0].legend(fontsize=8)
    axes[1, 0].legend(fontsize=8)
    fig.suptitle("Frozen-LTA OFF sweep on the same KKN day")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
