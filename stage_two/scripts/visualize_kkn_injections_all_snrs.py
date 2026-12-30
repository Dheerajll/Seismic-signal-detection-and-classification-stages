from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

# Reuse the same preparation and injection code as the paired local
# injection experiment.
import recording_preparation as prep
import test_paired_local_injection_grid as injection


CHANNELS = ("BHZ", "BHN", "BHE")
ENVELOPE_SECONDS = 10.0

EVENT_COLORS = {
    "earthquake": "tab:purple",
    "slope_collapse": "tab:red",
}


def make_envelope(data, sample_rate_hz, bin_seconds):
    """Return one minimum and maximum per time bin for each component."""
    samples_per_bin = round(sample_rate_hz * bin_seconds)
    bin_count = len(data) // samples_per_bin

    if bin_count == 0:
        raise ValueError("Recording is too short to make an envelope")

    usable = data[: bin_count * samples_per_bin]
    blocks = usable.reshape(bin_count, samples_per_bin, data.shape[1])

    minimum = blocks.min(axis=1)
    maximum = blocks.max(axis=1)
    hours = (
        np.arange(bin_count) * bin_seconds + bin_seconds / 2
    ) / 3600.0

    return hours, minimum, maximum


def get_injection_windows(schedule, sample_rate_hz):
    """Return each added template span and its labeled event span."""
    windows = []

    for item in schedule:
        template = item["template"]

        source_arrival = round(template["arrival_s"] * sample_rate_hz)
        source_end = round(template["end_s"] * sample_rate_hz)

        source_first = max(
            0,
            source_arrival
            - round(injection.TEMPLATE_LEAD_S * sample_rate_hz),
        )
        source_last = min(
            len(template["arrays"]),
            source_end
            + round(injection.TEMPLATE_TAIL_S * sample_rate_hz),
        )

        lead_samples = source_arrival - source_first
        target_first = item["arrival_sample"] - lead_samples
        target_last = target_first + (source_last - source_first)

        event_start_s = item["arrival_sample"] / sample_rate_hz
        event_duration_s = template["end_s"] - template["arrival_s"]

        windows.append({
            "event_type": template["event_type"],
            "added_start_s": target_first / sample_rate_hz,
            "added_end_s": target_last / sample_rate_hz,
            "event_start_s": event_start_s,
            "event_end_s": event_start_s + event_duration_s,
        })

    return windows


def plot_snr_comparison(background, injected_data, injected_title,
                        windows, sample_rate_hz):
    """Show original and injected full-day envelopes for one SNR."""
    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(17, 10),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )

    recordings = [
        ("Original KKN day", background),
        (injected_title, injected_data),
    ]

    for row, channel in enumerate(CHANNELS):
        for column, (title, data) in enumerate(recordings):
            hours, minimum, maximum = make_envelope(
                data,
                sample_rate_hz,
                ENVELOPE_SECONDS,
            )

            ax = axes[row, column]
            ax.fill_between(
                hours,
                minimum[:, row],
                maximum[:, row],
                color="0.35" if column == 0 else "tab:blue",
                linewidth=0,
                alpha=0.75,
            )

            if column == 1:
                for window in windows:
                    color = EVENT_COLORS[window["event_type"]]

                    # The wider band marks the complete template segment
                    # added to KKN, including its lead and tail.
                    ax.axvspan(
                        window["added_start_s"] / 3600.0,
                        window["added_end_s"] / 3600.0,
                        color=color,
                        alpha=0.12,
                        linewidth=0,
                    )

                    # The stronger band marks the labeled event duration.
                    ax.axvspan(
                        window["event_start_s"] / 3600.0,
                        window["event_end_s"] / 3600.0,
                        color=color,
                        alpha=0.35,
                        linewidth=0,
                    )

            if column == 0:
                ax.set_ylabel(f"{channel} velocity (m/s)")

            if row == 0:
                ax.set_title(title)

            if row == 2:
                ax.set_xlabel("Hours from start of UTC day")

            ax.set_xlim(0, 24)
            ax.grid(True, alpha=0.25)

    legend_items = [
        Patch(
            facecolor="tab:purple",
            alpha=0.35,
            label="Earthquake labeled duration",
        ),
        Patch(
            facecolor="tab:red",
            alpha=0.35,
            label="Slope-collapse labeled duration",
        ),
        Patch(
            facecolor="0.5",
            alpha=0.12,
            label="Wider band: full template segment added",
        ),
    ]

    fig.legend(
        handles=legend_items,
        loc="upper center",
        ncol=3,
    )

    figure_snr = injected_title.replace("Injected: ", "")
    fig.suptitle(
        "KKN 2021-01-12: original vs injected recording, "
        f"SNR={figure_snr}",
        fontsize=15,
    )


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

    sample_rate_hz = prepared.sampling_rate_hz
    background = prepared.data

    if abs(sample_rate_hz - injection.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(
            f"Expected {injection.SAMPLE_RATE_HZ} Hz, "
            f"got {sample_rate_hz} Hz"
        )

    schedule = injection.build_schedule(
        templates,
        len(background),
        sample_rate_hz,
    )
    windows = get_injection_windows(schedule, sample_rate_hz)

    for snr_db in injection.TARGET_SNR_DB:
        injected_data, trial_rows = injection.make_injected_day(
            background=background,
            schedule=schedule,
            target_snr_db=snr_db,
            fs=sample_rate_hz,
        )

        local_noise_rms = [
            row["local_background_rms_m_s"]
            for row in trial_rows
        ]
        print(
            f"SNR={snr_db:g} dB; "
            f"local pre-event KKN noise RMS median="
            f"{np.median(local_noise_rms):.6g} m/s"
        )

        plot_snr_comparison(
            background=background,
            injected_data=injected_data,
            injected_title=f"Injected: {snr_db:g} dB",
            windows=windows,
            sample_rate_hz=sample_rate_hz,
        )

    # Display the four figures; no plot files are written.
    plt.show()


if __name__ == "__main__":
    main()