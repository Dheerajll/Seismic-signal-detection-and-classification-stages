from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from obspy import Trace, UTCDateTime, read, read_inventory
from obspy.signal.invsim import cosine_taper


# ---------- Editable configuration ----------

PROJECT_STAGES = Path(__file__).resolve().parents[2]
STAGE_TWO = PROJECT_STAGES / "stage_two"
STAGE_ONE_SCRIPTS = PROJECT_STAGES / "stage_one" / "scripts"

INVENTORY_FILE = (
    PROJECT_STAGES
    / "stage_zero"
    / "response"
    / "kkn_all_response_epochs.xml"
)

# Pick one UTC calendar day. This default follows the recent boundary test.
DAY_START_UTC = "2021-01-12T00:00:00Z"

# Set this to the calibration block containing the selected day.
DAILY_DATA_DIR = (
    PROJECT_STAGES
    / "stage_zero"
    / "response"
    / "cal_block_1"
)
DAILY_FILE_TEMPLATE = "kkn_{date}.mseed"

PADDING_S = 480.0
SAMPLE_RATE_HZ = 50.0
CHANNELS = ("BHZ", "BHN", "BHE")
FILTER_C = (0.005, 0.02, 15.0, 20.0)

# Compare the baseline taper against this common ObsPy setting.
COMPARISON_TAPER_FRACTION = 0.05

# Plot envelopes so short spikes remain visible without drawing 4.3 million
# points per channel.
PLOT_BIN_SECONDS = 60.0
EDGE_PLOT_SECONDS = 60.0

OUTPUT_DIR = STAGE_TWO / "outputs" / "recording_preparation"

# ---------- End editable configuration ----------


sys.path.insert(0, str(STAGE_ONE_SCRIPTS))

from test_time_protection import check_window, load_blocks, utc


@dataclass
class PreparedRecording:
    """Prepared one-day recording, ready for a detector script."""

    data: np.ndarray
    channels: tuple
    sampling_rate_hz: float
    start_utc: UTCDateTime
    end_utc_exclusive: UTCDateTime
    padded_start_utc: UTCDateTime
    padded_end_utc_exclusive: UTCDateTime
    taper_fraction: float
    duplicate_samples_by_channel: dict


def _as_utc_datetime(value):
    """Convert a UTC string or aware datetime to a timezone-aware UTC datetime."""
    if isinstance(value, str):
        return utc(value)
    if value.tzinfo is None:
        raise ValueError("Datetime must include a UTC offset")
    return value.astimezone(timezone.utc)


def _daily_files_for_window(padded_start, padded_end, data_dir, file_template):
    """Return daily files covering a padded interval, including both edge dates."""
    first_day = padded_start.date()
    last_day = (padded_end - timedelta(microseconds=1)).date()

    paths = []
    current_day = first_day
    while current_day <= last_day:
        day_text = current_day.strftime("%Y%m%d")
        paths.append(data_dir / file_template.format(date=day_text))
        current_day += timedelta(days=1)

    return paths


def _read_channel_across_files(
    channel,
    file_paths,
    padded_start,
    padded_end,
    sampling_rate_hz,
):
    """Join one channel from daily files; reject gaps and conflicting overlaps."""
    channel_id = f"NK.KKN..{channel}"
    window_start = UTCDateTime(padded_start)
    window_end = UTCDateTime(padded_end)

    expected_float = (
        (padded_end - padded_start).total_seconds() * sampling_rate_hz
    )
    expected_samples = round(expected_float)
    if abs(expected_float - expected_samples) > 1e-6:
        raise ValueError("Padded interval is off the sample grid")

    values = np.zeros(expected_samples, dtype=np.float64)
    present = np.zeros(expected_samples, dtype=bool)
    duplicate_samples = 0

    for filepath in file_paths:
        if not filepath.is_file():
            raise FileNotFoundError(filepath)

        # The requested end is exclusive; read through the prior sample.
        stream = read(
            str(filepath),
            starttime=window_start,
            endtime=window_end - (1.0 / sampling_rate_hz),
            nearest_sample=False,
        )

        for trace in stream.select(id=channel_id):
            if np.ma.is_masked(trace.data):
                raise ValueError(f"{channel} contains masked samples")
            if abs(trace.stats.sampling_rate - sampling_rate_hz) > 1e-6:
                raise ValueError(f"{channel} has the wrong sample rate")

            trace_values = np.asarray(trace.data, dtype=np.float64)
            if not np.isfinite(trace_values).all():
                raise ValueError(f"{channel} contains NaN or Inf")

            offset_float = (
                trace.stats.starttime - window_start
            ) * sampling_rate_hz
            offset = round(offset_float)
            if abs(offset_float - offset) > 1e-3:
                raise ValueError(f"{channel} is off the sample grid")

            source_first = max(0, -offset)
            destination_first = max(0, offset)

            if destination_first >= expected_samples:
                continue
            if source_first >= len(trace_values):
                continue

            count = min(
                len(trace_values) - source_first,
                expected_samples - destination_first,
            )
            if count <= 0:
                continue

            destination = slice(destination_first, destination_first + count)
            incoming = trace_values[source_first : source_first + count]
            existing = values[destination]
            overlap = present[destination]

            if np.any(overlap):
                if not np.allclose(
                    existing[overlap],
                    incoming[overlap],
                    rtol=0.0,
                    atol=1e-12,
                ):
                    raise ValueError(
                        f"Conflicting duplicate samples at a daily-file "
                        f"boundary for {channel}"
                    )
                duplicate_samples += int(overlap.sum())

            new_samples = ~overlap
            existing[new_samples] = incoming[new_samples]
            values[destination] = existing
            present[destination] = True

    if not present.all():
        first_missing = int(np.flatnonzero(~present)[0])
        missing_time = window_start + first_missing / sampling_rate_hz
        raise ValueError(f"{channel} has a gap near {missing_time.isoformat()}")

    return values, duplicate_samples


def _correct_channel(
    values,
    channel,
    padded_start,
    inventory,
    sampling_rate_hz,
    filter_corners,
    taper_fraction,
):
    """Remove the instrument response from one padded channel."""
    trace = Trace(
        data=np.asarray(values, dtype=np.float64).copy(),
        header={
            "network": "NK",
            "station": "KKN",
            "location": "",
            "channel": channel,
            "sampling_rate": sampling_rate_hz,
            "starttime": UTCDateTime(padded_start),
        },
    )

    trace.remove_response(
        inventory=inventory,
        output="VEL",
        pre_filt=filter_corners,
        water_level=None,
        zero_mean=True,
        taper=True,
        taper_fraction=taper_fraction,
    )

    corrected = np.asarray(trace.data, dtype=np.float64)
    if not np.isfinite(corrected).all():
        raise ValueError(f"Corrected {channel} contains NaN or Inf")

    return corrected


def prepare_recording(
    day_start_utc,
    inventory,
    blocks,
    data_dir=DAILY_DATA_DIR,
    padding_s=PADDING_S,
    sampling_rate_hz=SAMPLE_RATE_HZ,
    channels=CHANNELS,
    filter_corners=FILTER_C,
):
    """
    Read, correct, and return one complete UTC day.

    Import this function from another script and pass the day, inventory, and
    loaded calibration blocks. Returned data has shape (samples, channels).
    """
    day_start = _as_utc_datetime(day_start_utc)
    if day_start.time() != time(0, 0, 0):
        raise ValueError("day_start_utc must be exactly 00:00:00 UTC")
    if padding_s < 0:
        raise ValueError("padding_s cannot be negative")

    day_end = day_start + timedelta(days=1)
    padded_start = day_start - timedelta(seconds=padding_s)
    padded_end = day_end + timedelta(seconds=padding_s)

    # Enforce Stage 1's calibration and time-protection rules.
    check_window(
        day_start,
        day_end,
        "calibrate",
        blocks,
        padding_s=padding_s,
    )

    files = _daily_files_for_window(
        padded_start,
        padded_end,
        data_dir,
        DAILY_FILE_TEMPLATE,
    )

    duration_s = (padded_end - padded_start).total_seconds()
    # ObsPy splits the time taper between both ends. This fraction makes each
    # taper occupy the configured padding, so it finishes at the day boundary.
    taper_fraction = (2.0 * padding_s) / duration_s if duration_s else 0.0

    padding_float = padding_s * sampling_rate_hz
    padding_samples = round(padding_float)
    if abs(padding_float - padding_samples) > 1e-6:
        raise ValueError("Padding must align with the sample grid")

    day_samples_float = (day_end - day_start).total_seconds() * sampling_rate_hz
    day_samples = round(day_samples_float)
    if abs(day_samples_float - day_samples) > 1e-6:
        raise ValueError("One-day interval must align with the sample grid")

    arrays = []
    duplicates_by_channel = {}

    for channel in channels:
        raw_padded, duplicate_count = _read_channel_across_files(
            channel=channel,
            file_paths=files,
            padded_start=padded_start,
            padded_end=padded_end,
            sampling_rate_hz=sampling_rate_hz,
        )

        corrected_padded = _correct_channel(
            values=raw_padded,
            channel=channel,
            padded_start=padded_start,
            inventory=inventory,
            sampling_rate_hz=sampling_rate_hz,
            filter_corners=filter_corners,
            taper_fraction=taper_fraction,
        )

        first = padding_samples
        last = first + day_samples
        trimmed = corrected_padded[first:last]

        if len(trimmed) != day_samples:
            raise ValueError(f"Wrong one-day sample count for {channel}")

        arrays.append(trimmed)
        duplicates_by_channel[channel] = duplicate_count

    return PreparedRecording(
        data=np.column_stack(arrays),
        channels=tuple(channels),
        sampling_rate_hz=sampling_rate_hz,
        start_utc=UTCDateTime(day_start),
        end_utc_exclusive=UTCDateTime(day_end),
        padded_start_utc=UTCDateTime(padded_start),
        padded_end_utc_exclusive=UTCDateTime(padded_end),
        taper_fraction=taper_fraction,
        duplicate_samples_by_channel=duplicates_by_channel,
    )


def _min_max_envelope(values, sampling_rate_hz, bin_seconds):
    """Create a min/max envelope that preserves brief peaks in long plots."""
    samples_per_bin = max(1, round(sampling_rate_hz * bin_seconds))
    count = len(values) // samples_per_bin
    if count == 0:
        return np.array([]), np.array([]), np.array([])

    clipped = values[: count * samples_per_bin]
    bins = clipped.reshape(count, samples_per_bin)
    lows = bins.min(axis=1)
    highs = bins.max(axis=1)
    centers_s = (
        np.arange(count) * samples_per_bin + samples_per_bin / 2
    ) / sampling_rate_hz
    return centers_s, lows, highs


def _save_visuals(
    prepared,
    inventory,
    data_dir,
    padding_s,
    filter_corners,
    comparison_taper_fraction,
    output_dir,
):
    """Save and show a 24-hour overview plus a taper edge comparison."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Full-day overview for all three corrected channels.
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for index, (axis, channel) in enumerate(zip(axes, prepared.channels)):
        seconds, lows, highs = _min_max_envelope(
            prepared.data[:, index],
            prepared.sampling_rate_hz,
            PLOT_BIN_SECONDS,
        )
        axis.fill_between(
            seconds / 3600.0,
            lows,
            highs,
            linewidth=0,
            alpha=0.75,
        )
        axis.set_ylabel(f"{channel}\nvelocity")
        axis.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Hours from start of UTC day")
    fig.suptitle(
        f"KKN corrected recording: {prepared.start_utc.date} UTC\n"
        f"baseline taper_fraction={prepared.taper_fraction:.6f}"
    )
    fig.tight_layout()

    day_label = prepared.start_utc.strftime("%Y%m%d")
    overview_path = output_dir / f"kkn_{day_label}_corrected_overview.png"
    fig.savefig(overview_path, dpi=150)

    # Correct BHZ a second time using the common 0.05 taper for comparison.
    padded_start = prepared.padded_start_utc.datetime.replace(
        tzinfo=timezone.utc
    )
    padded_end = prepared.padded_end_utc_exclusive.datetime.replace(
        tzinfo=timezone.utc
    )
    files = _daily_files_for_window(
        padded_start,
        padded_end,
        data_dir,
        DAILY_FILE_TEMPLATE,
    )
    raw_bhz, _ = _read_channel_across_files(
        "BHZ",
        files,
        padded_start,
        padded_end,
        prepared.sampling_rate_hz,
    )
    comparison_padded = _correct_channel(
        values=raw_bhz,
        channel="BHZ",
        padded_start=padded_start,
        inventory=inventory,
        sampling_rate_hz=prepared.sampling_rate_hz,
        filter_corners=filter_corners,
        taper_fraction=comparison_taper_fraction,
    )

    padding_samples = round(padding_s * prepared.sampling_rate_hz)
    day_samples = prepared.data.shape[0]
    comparison_day = comparison_padded[
        padding_samples : padding_samples + day_samples
    ]
    baseline_bhz = prepared.data[:, prepared.channels.index("BHZ")]

    edge_samples = min(
        len(baseline_bhz),
        round(EDGE_PLOT_SECONDS * prepared.sampling_rate_hz),
    )
    if edge_samples < 1:
        raise ValueError("EDGE_PLOT_SECONDS must be positive")

    # Plot the first and last hour of requested-day BHZ, plus the actual
    # time-domain taper weights applied to those locations.
    total_input_samples = len(raw_bhz)
    baseline_weights = cosine_taper(
        total_input_samples,
        prepared.taper_fraction,
        sactaper=True,
        halfcosine=False,
    )
    comparison_weights = cosine_taper(
        total_input_samples,
        comparison_taper_fraction,
        sactaper=True,
        halfcosine=False,
    )

    # Data arrays here are already trimmed to the requested day,
    # so their indices start at zero. Taper weights still refer to
    # the padded input and keep the padding offset.
    first_slice = slice(0, edge_samples)
    last_slice = slice(day_samples - edge_samples, day_samples)

    edge_definitions = (
        ("Start of requested day", first_slice, padding_samples),
        (
            "End of requested day",
            last_slice,
            padding_samples + day_samples - edge_samples,
        ),
    )

    fig2, axes = plt.subplots(2, 2, figsize=(14, 9), sharex="col")

    for column, (title, data_slice, weight_start) in enumerate(edge_definitions):
        local_seconds = (
            np.arange(edge_samples) / prepared.sampling_rate_hz
        ) / 60.0

        axes[0, column].plot(
            local_seconds,
            baseline_bhz[data_slice],
            label=f"padding-matched taper ({prepared.taper_fraction:.4f})",
            linewidth=0.8,
        )
        axes[0, column].plot(
            local_seconds,
            comparison_day[data_slice],
            label=f"taper_fraction={comparison_taper_fraction:g}",
            linewidth=0.8,
            alpha=0.8,
        )
        axes[0, column].set_title(title)
        axes[0, column].set_ylabel("BHZ corrected velocity")
        axes[0, column].grid(True, alpha=0.25)
        axes[0, column].legend(fontsize=8)

        weights_slice = slice(weight_start, weight_start + edge_samples)
        axes[1, column].plot(
            local_seconds,
            baseline_weights[weights_slice],
            label="padding-matched taper",
        )
        axes[1, column].plot(
            local_seconds,
            comparison_weights[weights_slice],
            label=f"taper_fraction={comparison_taper_fraction:g}",
        )
        axes[1, column].set_xlabel("Minutes into edge")
        axes[1, column].set_ylabel("Taper weight (0 to 1)")
        axes[1, column].set_ylim(-0.05, 1.05)
        axes[1, column].grid(True, alpha=0.25)
        axes[1, column].legend(fontsize=8)

    fig2.suptitle(
        "BHZ response correction near day edges: taper effect"
    )
    fig2.tight_layout()

    taper_path = output_dir / f"kkn_{day_label}_taper_edge_comparison.png"
    fig2.savefig(taper_path, dpi=150)

    print(f"overview_plot={overview_path}")
    print(f"taper_comparison_plot={taper_path}")

    plt.show()


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this command from the stage_two folder")

    blocks = load_blocks()
    inventory = read_inventory(str(INVENTORY_FILE))

    prepared = prepare_recording(
        day_start_utc=DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
    )

    print("Preparation PASS")
    print(f"channels={','.join(prepared.channels)}")
    print(f"sampling_rate_hz={prepared.sampling_rate_hz}")
    print(f"data_shape={prepared.data.shape}")
    print(f"trimmed_start_utc={prepared.start_utc.isoformat()}")
    print(f"trimmed_end_utc_exclusive={prepared.end_utc_exclusive.isoformat()}")
    print(f"padded_read_start_utc={prepared.padded_start_utc.isoformat()}")
    print(
        "padded_read_end_utc_exclusive="
        f"{prepared.padded_end_utc_exclusive.isoformat()}"
    )
    print(f"baseline_taper_fraction={prepared.taper_fraction:.8f}")
    print(
        "duplicate_boundary_samples="
        f"{prepared.duplicate_samples_by_channel}"
    )
    print(f"all_finite={bool(np.isfinite(prepared.data).all())}")

    _save_visuals(
        prepared=prepared,
        inventory=inventory,
        data_dir=DAILY_DATA_DIR,
        padding_s=PADDING_S,
        filter_corners=FILTER_C,
        comparison_taper_fraction=COMPARISON_TAPER_FRACTION,
        output_dir=OUTPUT_DIR,
    )


if __name__ == "__main__":
    main()