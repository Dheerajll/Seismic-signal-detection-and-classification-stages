from datetime import datetime, timezone
from pathlib import Path
import gc
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from obspy import UTCDateTime
from scipy.signal import resample_poly


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


CHANNELS = ("BHZ", "BHN", "BHE")
SNR_VALUES_DB = (0.0, 6.0)
MERGE_GAP_S = 30.0
PLOT_DECIMATION = 5  # Display at 10 Hz; detection remains at 50 Hz.

METHOD_COLORS = {
    "A": "tab:orange",
    "B": "tab:purple",
    "C": "tab:green",
}
EVENT_COLORS = {
    "earthquake": "tab:blue",
    "slope_collapse": "tab:red",
}
INJECTION_START_COLOR = "tab:cyan"
INJECTION_END_COLOR = "tab:brown"

# Lowest OFF values from the latest Jan 12 sweep.
# These are development settings for this one-day comparison.
SETTINGS = {
    "A": {
        "sta_s": 1.5,
        "lta_s": 60.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "off": 0.81432,
    },
    "B": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "off": 0.73704,
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 4.485,
        "off": 1.06548,
    },
}

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_best_off_whole_day"
)


def make_setting(method):
    setting = dict(SETTINGS[method])
    setting.update({
        "method": method,
        "setting_id": f"best_off_{method}_merge30",
        "merge_gap_s": MERGE_GAP_S,
    })
    return setting


def get_injection_windows(schedule, sample_rate_hz):
    """Return labeled event start/end times in seconds from day start."""
    windows = []

    for item in schedule:
        template = item["template"]
        event_start_s = item["arrival_sample"] / sample_rate_hz
        event_duration_s = template["end_s"] - template["arrival_s"]

        windows.append({
            "event_type": template["event_type"],
            "event_start_s": event_start_s,
            "event_end_s": event_start_s + event_duration_s,
        })

    return windows


def run_candidates(data, prepared, reference):
    result = {}

    for method in ("A", "B", "C"):
        setting = make_setting(method)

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

        result[method] = injection.detect_for_setting(
            data,
            prepared,
            setting,
            noise_power,
        )

        del config, noise_power

    return result


def candidate_boundary_minutes(candidates, boundary, day_start_utc):
    return np.asarray([
        (UTCDateTime(candidate[boundary]) - day_start_utc) / 60.0
        for candidate in candidates
    ])


def plot_method(
    method,
    display_by_snr,
    candidates_by_snr,
    windows,
    display_sample_rate_hz,
):
    day_start_utc = UTCDateTime(injection.DAY_START_UTC)

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(20, 11),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )

    for column, snr_db in enumerate(SNR_VALUES_DB):
        data = display_by_snr[snr_db]
        candidates = candidates_by_snr[snr_db][method]

        minutes = (
            np.arange(len(data))
            / display_sample_rate_hz
            / 60.0
        )

        for component, channel in enumerate(CHANNELS):
            ax = axes[component, column]

            # Shading shows the labeled duration of each injected event.
            for window in windows:
                ax.axvspan(
                    window["event_start_s"] / 60.0,
                    window["event_end_s"] / 60.0,
                    color=EVENT_COLORS[window["event_type"]],
                    alpha=0.10,
                    linewidth=0,
                    zorder=0,
                )

                # These mark the labeled event start and end.
                ax.axvline(
                    window["event_start_s"] / 60.0,
                    color=INJECTION_START_COLOR,
                    linestyle=":",
                    linewidth=0.75,
                    alpha=0.85,
                    zorder=3,
                )
                ax.axvline(
                    window["event_end_s"] / 60.0,
                    color=INJECTION_END_COLOR,
                    linestyle="-.",
                    linewidth=0.75,
                    alpha=0.85,
                    zorder=3,
                )

            ax.plot(
                minutes,
                data[:, component],
                color="black",
                linewidth=0.35,
                alpha=0.85,
                rasterized=True,
                zorder=2,
            )

            y_min, y_max = ax.get_ylim()

            starts = candidate_boundary_minutes(
                candidates,
                "start_utc",
                day_start_utc,
            )
            ends = candidate_boundary_minutes(
                candidates,
                "end_utc",
                day_start_utc,
            )

            starts = starts[(starts >= 0) & (starts <= 1440)]
            ends = ends[(ends >= 0) & (ends <= 1440)]

            if len(starts):
                ax.vlines(
                    starts,
                    y_min,
                    y_max,
                    color=METHOD_COLORS[method],
                    linestyle="-",
                    linewidth=0.8,
                    alpha=0.75,
                    zorder=4,
                )

            if len(ends):
                ax.vlines(
                    ends,
                    y_min,
                    y_max,
                    color=METHOD_COLORS[method],
                    linestyle="--",
                    linewidth=0.8,
                    alpha=0.75,
                    zorder=4,
                )

            if column == 0:
                ax.set_ylabel(f"{channel} velocity (m/s)")

            if component == 0:
                ax.set_title(f"Injected recording: {snr_db:g} dB")

            if component == 2:
                ax.set_xlabel("Minutes from start of UTC day")

            ax.set_xlim(0, 1440)
            ax.grid(True, alpha=0.2, zorder=1)

    legend_items = [
        Line2D(
            [0], [0],
            color=METHOD_COLORS[method],
            linestyle="-",
            label=f"Method {method} candidate start",
        ),
        Line2D(
            [0], [0],
            color=METHOD_COLORS[method],
            linestyle="--",
            label=f"Method {method} candidate end",
        ),
        Line2D(
            [0], [0],
            color=INJECTION_START_COLOR,
            linestyle=":",
            label="Injected event start",
        ),
        Line2D(
            [0], [0],
            color=INJECTION_END_COLOR,
            linestyle="-.",
            label="Injected event end",
        ),
        Patch(
            facecolor=EVENT_COLORS["earthquake"],
            alpha=0.25,
            label="Earthquake labeled duration",
        ),
        Patch(
            facecolor=EVENT_COLORS["slope_collapse"],
            alpha=0.25,
            label="Slope-collapse labeled duration",
        ),
    ]

    fig.legend(handles=legend_items, loc="upper center", ncol=3)
    setting = SETTINGS[method]
    fig.suptitle(
        f"Method {method}: full injected day, "
        f"ON={setting['on']:.5f}, OFF={setting['off']:.5f}, "
        f"merge gap={MERGE_GAP_S:g} s",
        fontsize=15,
    )

    return fig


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

    sample_rate_hz = prepared.sampling_rate_hz
    if abs(sample_rate_hz - injection.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(
            f"Expected {injection.SAMPLE_RATE_HZ} Hz, "
            f"got {sample_rate_hz} Hz"
        )

    background = prepared.data
    schedule = injection.build_schedule(
        templates,
        len(background),
        sample_rate_hz,
    )
    windows = get_injection_windows(schedule, sample_rate_hz)

    reference = background[
        round(20 * sample_rate_hz):
        round(120 * sample_rate_hz)
    ]

    display_sample_rate_hz = sample_rate_hz / PLOT_DECIMATION
    display_by_snr = {}
    candidates_by_snr = {}

    for snr_db in SNR_VALUES_DB:
        injected_data, _trial_rows = injection.make_injected_day(
            background=background,
            schedule=schedule,
            target_snr_db=snr_db,
            fs=sample_rate_hz,
        )

        candidates_by_snr[snr_db] = run_candidates(
            injected_data,
            prepared,
            reference,
        )

        # Decimation is for display only; detection uses the full 50 Hz data.
        display_by_snr[snr_db] = resample_poly(
            injected_data,
            up=1,
            down=PLOT_DECIMATION,
            axis=0,
        )

        print(f"Finished SNR={snr_db:g} dB")
        del injected_data, _trial_rows
        gc.collect()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    for method in ("A", "B", "C"):
        fig = plot_method(
            method=method,
            display_by_snr=display_by_snr,
            candidates_by_snr=candidates_by_snr,
            windows=windows,
            display_sample_rate_hz=display_sample_rate_hz,
        )

        image_path = output_dir / f"method_{method}_whole_day.png"
        fig.savefig(image_path, dpi=160)
        print(f"plot={image_path}")

        plt.show()
        plt.close(fig)
        gc.collect()

    del display_by_snr, candidates_by_snr
    gc.collect()

    print(f"\noutput_dir={output_dir}")


if __name__ == "__main__":
    main()