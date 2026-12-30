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
    "earthquake": "tab:purple",
    "slope_collapse": "tab:red",
}
INJECTION_START_COLOR = "tab:cyan"
INJECTION_END_COLOR = "tab:brown"

# Best observed settings so far under the selection rule above.
SETTINGS = {
    "A": {
        "sta_s": 1.5,
        "lta_s": 60.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "off": 0.48859,
    },
    "B": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "off": 0.66334,
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 45.0,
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
    / "20210112_selected_best_settings_plots"
)


def make_setting(method):
    setting = dict(SETTINGS[method])
    setting.update({
        "method": method,
        "setting_id": f"best_new_hit_{method}_merge30",
        "merge_gap_s": MERGE_GAP_S,
    })
    return setting


def injection_windows(schedule, sample_rate_hz):
    windows = []

    for item in schedule:
        template = item["template"]
        start_s = item["arrival_sample"] / sample_rate_hz
        duration_s = template["end_s"] - template["arrival_s"]

        windows.append({
            "event_type": template["event_type"],
            "start_s": start_s,
            "end_s": start_s + duration_s,
        })

    return windows


def run_candidates(data, prepared, reference):
    candidates_by_method = {}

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
        candidates_by_method[method] = injection.detect_for_setting(
            data,
            prepared,
            setting,
            noise_power,
        )

    return candidates_by_method


def boundary_minutes(candidates, field, day_start):
    return np.asarray([
        (UTCDateTime(candidate[field]) - day_start) / 60.0
        for candidate in candidates
    ])


def plot_method(
    method,
    display_by_snr,
    candidates_by_snr,
    windows,
    display_sample_rate_hz,
):
    day_start = UTCDateTime(injection.DAY_START_UTC)

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(20, 11),
        sharex=True,
        sharey="row",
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

            # Labeled event windows and their exact start/end markers.
            for window in windows:
                start_min = window["start_s"] / 60.0
                end_min = window["end_s"] / 60.0

                ax.axvspan(
                    start_min,
                    end_min,
                    color=EVENT_COLORS[window["event_type"]],
                    alpha=0.10,
                    linewidth=0,
                    zorder=0,
                )
                ax.axvline(
                    start_min,
                    color=INJECTION_START_COLOR,
                    linestyle=":",
                    linewidth=0.75,
                    alpha=0.85,
                    zorder=4,
                )
                ax.axvline(
                    end_min,
                    color=INJECTION_END_COLOR,
                    linestyle="-.",
                    linewidth=0.75,
                    alpha=0.85,
                    zorder=4,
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
            starts = boundary_minutes(candidates, "start_utc", day_start)
            ends = boundary_minutes(candidates, "end_utc", day_start)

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
                    zorder=5,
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
                    zorder=5,
                )

            if column == 0:
                ax.set_ylabel(f"{channel} velocity (m/s)")

            if component == 0:
                ax.set_title(f"Injected recording: {snr_db:g} dB")

            if component == 2:
                ax.set_xlabel("Minutes from start of UTC day")

            ax.set_xlim(0, 1440)
            ax.grid(True, alpha=0.2, zorder=1)

    setting = SETTINGS[method]
    fig.suptitle(
        f"Method {method}: full injected day | "
        f"STA/LTA={setting['sta_s']:g}/{setting['lta_s']:g} s | "
        f"ON/OFF={setting['on']:.5f}/{setting['off']:.5f} | "
        f"merge={MERGE_GAP_S:g} s",
        fontsize=14,
        y=0.985,
    )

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

    fig.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        fontsize=9,
    )
    fig.subplots_adjust(
        left=0.07,
        right=0.99,
        bottom=0.07,
        top=0.87,
        hspace=0.10,
        wspace=0.08,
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

    fs = prepared.sampling_rate_hz
    if abs(fs - injection.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(f"Expected 50 Hz, got {fs} Hz")

    schedule = injection.build_schedule(
        templates,
        len(prepared.data),
        fs,
    )
    windows = injection_windows(schedule, fs)

    reference = prepared.data[
        round(20 * fs):round(120 * fs)
    ]

    display_by_snr = {}
    candidates_by_snr = {}
    display_fs = fs / PLOT_DECIMATION

    for snr_db in SNR_VALUES_DB:
        injected_data, _trials = injection.make_injected_day(
            background=prepared.data,
            schedule=schedule,
            target_snr_db=snr_db,
            fs=fs,
        )

        candidates_by_snr[snr_db] = run_candidates(
            injected_data,
            prepared,
            reference,
        )
        display_by_snr[snr_db] = resample_poly(
            injected_data,
            up=1,
            down=PLOT_DECIMATION,
            axis=0,
        )

        print(f"Finished SNR={snr_db:g} dB")
        del injected_data, _trials
        gc.collect()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    for method in ("A", "B", "C"):
        fig = plot_method(
            method,
            display_by_snr,
            candidates_by_snr,
            windows,
            display_fs,
        )

        png_path = output_dir / f"method_{method}_full_day.png"
        fig.savefig(png_path, dpi=160)
        print(f"plot={png_path}")

        plt.show()
        plt.close(fig)
        gc.collect()

    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()