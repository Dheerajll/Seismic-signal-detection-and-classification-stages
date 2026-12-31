from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

TEST_DAY_START_UTC = "2021-01-13T00:00:00Z"
STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS))

import candidate_detector as detector
import recording_preparation as prep
import run_paired_local_injection_grid as grid


METHODS = {
    "A": dict(sta_s=3.5, lta_s=65.0, low_hz=0.5, high_hz=4.0,
              on=2.990, off=0.85503),
    "B": dict(sta_s=4.5, lta_s=50.0, low_hz=0.5, high_hz=4.0,
              on=2.530, off=1.16085),
    "C": dict(sta_s=2.5, lta_s=50.0, low_hz=0.5, high_hz=4.0,
              on=4.485, off=1.11876),
}
POLICIES = ("rolling", "frozen", "partial_bleed")
SNRS_DB = (0.0, 6.0)
BLEED_TAU_MULTIPLIER = 5.0
SCORE_START_S = 120.0
MERGE_GAP_S = 60.0

POLICY_COLORS = {
    "rolling": "tab:blue",
    "frozen": "tab:red",
    "partial_bleed": "tab:green",
}


def rolling_mean(values, window):
    values = np.asarray(values, dtype=np.float64)
    csum = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    right = np.arange(1, len(values) + 1)
    left = np.maximum(0, right - window)
    result = (csum[right] - csum[left]) / float(window)
    result[:window - 1] = np.nan
    return result


def policy_intervals(energies, fs, setting, policy):
    """Use rolling LTA while idle, then freeze or slowly bleed while active."""
    nsta = round(setting["sta_s"] * fs)
    nlta = round(setting["lta_s"] * fs)

    energies = [np.asarray(x, dtype=np.float64) for x in energies]
    stas = [rolling_mean(x, nsta) for x in energies]
    rolling_ltas = [rolling_mean(x, nlta) for x in energies]

    active = False
    start = frozen = bleed = None
    intervals = []
    alpha = 1.0 / max(
        1.0, BLEED_TAU_MULTIPLIER * setting["lta_s"] * fs
    )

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
            if np.isfinite(ratio) and ratio >= setting["on"]:
                active = True
                start = i
                frozen = [float(x[i]) for x in rolling_ltas]
                bleed = list(frozen)
        elif not np.isfinite(ratio) or ratio < setting["off"]:
            intervals.append((start, i))
            active = False
            start = frozen = bleed = None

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
            band_data = detector.filter_recording(data, low, high, fs)
            result.append(detector.calculate_energy(band_data))
        return result

    filtered = detector.filter_recording(
        data, setting["low_hz"], setting["high_hz"], fs
    )
    if method == "A":
        energy = detector.calculate_energy(filtered)
    else:
        energy = np.mean(filtered ** 2 / np.asarray(noise_power), axis=1)
    return [energy]


def main():
    templates = grid.load_templates()
    if len(templates) != 24:
        raise ValueError(f"Expected 24 templates, found {len(templates)}")

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    prepared = prep.prepare_recording(
        day_start_utc=TEST_DAY_START_UTC,
        inventory=inventory,
        blocks=prep.load_blocks(),
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=grid.PADDING_S,
    )
    fs = prepared.sampling_rate_hz
    if abs(fs - grid.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(f"Expected 50 Hz; got {fs}")

    schedule = grid.build_schedule(templates, len(prepared.data), fs)
    if len(schedule) != 24:
        raise ValueError(f"Expected 24 scheduled injections, got {len(schedule)}")

    fig, axes = plt.subplots(
        1 + len(METHODS) * len(POLICIES),
        len(SNRS_DB),
        figsize=(18, 15),
        sharex="col",
        gridspec_kw={"height_ratios": [1.7] + [1.0] * 9},
    )

    for col, snr_db in enumerate(SNRS_DB):
        injected, trial_rows = grid.make_injected_day(
            prepared.data, schedule, snr_db, fs
        )
        if len(trial_rows) != 24:
            raise ValueError("Injection run did not contain all 24 templates")

        # Full-day overview of filtered vertical-component waveform.
        # Decimation is only for display; candidate detection uses full rate.
        waveform = detector.filter_recording(injected, 0.5, 4.0, fs)[:, 0]
        step = max(1, round(fs / 10.0))
        sample_indices = np.arange(0, len(waveform), step)
        time_hours = sample_indices / fs / 3600.0
        axes[0, col].plot(
            time_hours, waveform[::step],
            color="black", linewidth=0.35,
        )
        axes[0, col].set_title(f"All 24 injections — {snr_db:g} dB")
        axes[0, col].set_ylabel("BHZ filtered\nvelocity")

        # Mark all 24 labeled event intervals on each panel.
        for trial in trial_rows:
            start_h = float(trial["arrival_s"]) / 3600.0
            end_h = (
                float(trial["arrival_s"])
                + float(trial["event_duration_s"])
            ) / 3600.0
            for axis in axes[:, col]:
                axis.axvspan(start_h, end_h, color="gold", alpha=0.12)
                axis.axvline(
                    start_h, color="darkgoldenrod",
                    linestyle="--", linewidth=0.45,
                )
                axis.axvline(
                    end_h, color="darkgoldenrod",
                    linestyle=":", linewidth=0.45,
                )

        row_index = 1
        for method, base_setting in METHODS.items():
            setting = {**base_setting, "method": method}

            reference = prepared.data[
                round(20 * fs):round(120 * fs)
            ]
            config = detector.DetectorConfig(
                fs=fs,
                sta_s=setting["sta_s"],
                lta_s=setting["lta_s"],
                low_hz=setting["low_hz"],
                high_hz=setting["high_hz"],
                merge_gap_s=MERGE_GAP_S,
                bands=grid.C_BANDS if method == "C" else (),
            )
            noise_power = detector.estimate_noise_power(reference, config)

            energies = energy_arrays(
                injected, method, setting, noise_power, fs
            )

            for policy in POLICIES:
                axis = axes[row_index, col]
                intervals = policy_intervals(
                    energies, fs, setting, policy
                )

                for start_sample, end_sample in intervals:
                    start_h = start_sample / fs / 3600.0
                    end_h = end_sample / fs / 3600.0
                    axis.barh(
                        0,
                        end_h - start_h,
                        left=start_h,
                        height=0.55,
                        color=POLICY_COLORS[policy],
                        edgecolor="black",
                        linewidth=0.25,
                    )
                    axis.plot(
                        [start_h, end_h], [0, 0],
                        linestyle="none",
                        marker="|",
                        markersize=9,
                        color="black",
                    )

                axis.set_yticks([])
                axis.set_ylabel(
                    f"{method} · {policy}\n"
                    f"STA {setting['sta_s']:g}s / "
                    f"LTA {setting['lta_s']:g}s",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=55,
                    fontsize=8,
                )
                axis.grid(axis="x", alpha=0.2)
                print(
                    f"SNR {snr_db:g} dB | {method} {policy}: "
                    f"{len(intervals)} candidate intervals"
                )
                row_index += 1

        duration_h = len(prepared.data) / fs / 3600.0
        for axis in axes[:, col]:
            axis.set_xlim(0, duration_h)
            axis.set_xticks(np.arange(0, 25, 2))

    for axis in axes[-1, :]:
        axis.set_xlabel("Hours from prepared recording start (UTC)")

    legend = [
        Line2D([0], [0], color=POLICY_COLORS[p], lw=5, label=p)
        for p in POLICIES
    ]
    legend += [
        Line2D([0], [0], color="darkgoldenrod", linestyle="--",
               label="injected event start"),
        Line2D([0], [0], color="darkgoldenrod", linestyle=":",
               label="injected event end"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=5)
    fig.suptitle(
        "Full-day KKN waveform and candidate intervals "
        "for all 24 synthetic injections",
        y=0.985,
    )
    fig.tight_layout(rect=(0.08, 0.02, 1, 0.96))
    plt.show()


if __name__ == "__main__":
    main()