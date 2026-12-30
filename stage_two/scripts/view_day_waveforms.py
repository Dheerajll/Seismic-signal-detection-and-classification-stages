from datetime import timedelta
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
PREPARATION_SCRIPT_DIR = STAGE_TWO / "scripts"

PADDING_S = 480.0
PLOT_BIN_SECONDS = 10.0
OUTPUT_DIR = STAGE_TWO / "outputs" / "recording_preparation"

# ---------- End editable configuration ----------


sys.path.insert(0, str(PREPARATION_SCRIPT_DIR))

import recording_preparation as prep


def min_max_envelope(values, sampling_rate_hz, bin_seconds):
    samples_per_bin = round(sampling_rate_hz * bin_seconds)
    if samples_per_bin < 1:
        raise ValueError("PLOT_BIN_SECONDS is too small")

    count = len(values) // samples_per_bin
    if count == 0:
        raise ValueError("Not enough samples to make the plot envelope")

    clipped = np.asarray(values[: count * samples_per_bin])
    bins = clipped.reshape(count, samples_per_bin)

    centers_seconds = (
        np.arange(count) * samples_per_bin + samples_per_bin / 2
    ) / sampling_rate_hz

    return centers_seconds, bins.min(axis=1), bins.max(axis=1)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this command from the stage_two folder")

    day_start = prep.utc(prep.DAY_START_UTC)
    day_end = day_start + timedelta(days=1)
    padded_start = day_start - timedelta(seconds=PADDING_S)
    padded_end = day_end + timedelta(seconds=PADDING_S)

    blocks = prep.load_blocks()

    # Check the padded interval before either raw or corrected reads.
    prep.check_window(
        day_start,
        day_end,
        "calibrate",
        blocks,
        padding_s=PADDING_S,
    )

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))

    files = prep._daily_files_for_window(
        padded_start,
        padded_end,
        prep.DAILY_DATA_DIR,
        prep.DAILY_FILE_TEMPLATE,
    )

    padding_samples = round(PADDING_S * prep.SAMPLE_RATE_HZ)
    day_samples = round(24 * 3600 * prep.SAMPLE_RATE_HZ)

    raw_channels = []
    raw_duplicates = {}

    for channel in prep.CHANNELS:
        padded_data, duplicate_count = prep._read_channel_across_files(
            channel=channel,
            file_paths=files,
            padded_start=padded_start,
            padded_end=padded_end,
            sampling_rate_hz=prep.SAMPLE_RATE_HZ,
        )

        day_data = padded_data[
            padding_samples : padding_samples + day_samples
        ]
        if len(day_data) != day_samples:
            raise ValueError(f"Wrong raw day sample count for {channel}")
        if not np.isfinite(day_data).all():
            raise ValueError(f"Raw {channel} contains NaN or Inf")

        raw_channels.append(day_data)
        raw_duplicates[channel] = duplicate_count

    raw_data = np.column_stack(raw_channels)

    corrected = prep.prepare_recording(
        day_start_utc=prep.DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=PADDING_S,
    )

    if raw_data.shape != corrected.data.shape:
        raise ValueError(
            f"Raw and corrected shapes differ: "
            f"{raw_data.shape} vs {corrected.data.shape}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    day_label = corrected.start_utc.strftime("%Y%m%d")

    fig, axes = plt.subplots(
        len(prep.CHANNELS),
        2,
        figsize=(15, 10),
        sharex=True,
        squeeze=False,
    )

    for channel_index, channel in enumerate(prep.CHANNELS):
        seconds, raw_low, raw_high = min_max_envelope(
            raw_data[:, channel_index],
            prep.SAMPLE_RATE_HZ,
            PLOT_BIN_SECONDS,
        )
        _, corrected_low, corrected_high = min_max_envelope(
            corrected.data[:, channel_index],
            prep.SAMPLE_RATE_HZ,
            PLOT_BIN_SECONDS,
        )

        raw_axis = axes[channel_index, 0]
        raw_axis.fill_between(
            seconds / 3600.0,
            raw_low,
            raw_high,
            linewidth=0,
            alpha=0.75,
        )
        raw_axis.set_ylabel(f"{channel}\ncounts")
        raw_axis.grid(True, alpha=0.25)

        corrected_axis = axes[channel_index, 1]
        corrected_axis.fill_between(
            seconds / 3600.0,
            corrected_low,
            corrected_high,
            linewidth=0,
            alpha=0.75,
        )
        corrected_axis.set_ylabel(f"{channel}\nvelocity (m/s)")
        corrected_axis.grid(True, alpha=0.25)

    axes[0, 0].set_title("Raw recording")
    axes[0, 1].set_title(
        f"Response-corrected recording\n"
        f"padding={PADDING_S:g} s, "
        f"taper_fraction={corrected.taper_fraction:.6f}"
    )

    for axis in axes[-1, :]:
        axis.set_xlabel("Hours from start of UTC day")

    fig.suptitle(
        f"KKN full-day waveform overview: {corrected.start_utc.date} UTC\n"
        f"{PLOT_BIN_SECONDS:g}-second min/max envelopes"
    )
    fig.tight_layout()

    plot_path = OUTPUT_DIR / f"kkn_{day_label}_raw_and_corrected_full_day.png"
    fig.savefig(plot_path, dpi=150)

    print("Waveform comparison PASS")
    print(f"day_start_utc={corrected.start_utc.isoformat()}")
    print(f"data_shape={raw_data.shape}")
    print(f"channels={','.join(prep.CHANNELS)}")
    print(f"sampling_rate_hz={prep.SAMPLE_RATE_HZ}")
    print(f"padding_s={PADDING_S:g}")
    print(f"raw_duplicate_boundary_samples={raw_duplicates}")
    print(f"corrected_duplicate_boundary_samples="
          f"{corrected.duplicate_samples_by_channel}")
    print(f"all_raw_finite={bool(np.isfinite(raw_data).all())}")
    print(f"all_corrected_finite={bool(np.isfinite(corrected.data).all())}")
    print(f"plot={plot_path}")

    plt.show()


if __name__ == "__main__":
    main()