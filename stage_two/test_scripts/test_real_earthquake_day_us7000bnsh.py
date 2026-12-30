"""Test fixed detectors on one real KKN earthquake day and plot the waveforms.

Selected event: USGS us7000bnsh, 2020-09-15 UTC.
Run from the stage_two directory:
    python3 test_scripts/test_real_earthquake_day_us7000bnsh.py
"""

from datetime import datetime, timezone
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import gps2dist_azimuth, kilometers2degrees
from obspy.taup import TauPyModel


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import candidate_detector as detector


EVENT = {
    "event_id": "us7000bnsh",
    "origin_utc": "2020-09-15T23:34:03.386Z",
    "magnitude": 5.3,
    "magnitude_type": "mb",
    "latitude": 27.8464,
    "longitude": 85.8765,
    "depth_km": 10.0,
}

NETWORK = "NK"
STATION = "KKN"
CHANNELS = ("BHZ", "BHN", "BHE")
FS = 50.0
PADDING_S = 480.0

# Optional reviewed end time. The supplied catalogue row has no end time.
MANUAL_EVENT_END_UTC = ""

METHODS = {
    "A": {
        "sta_s": 3.5, "lta_s": 65.0,
        "on": 2.990, "off": 0.48859,
        "color": "#e68632",
    },
    "B": {
        "sta_s": 4.5, "lta_s": 50.0,
        "on": 2.530, "off": 0.66334,
        "color": "#9271b5",
    },
    "C": {
        "sta_s": 2.5, "lta_s": 50.0,
        "on": 4.485, "off": 0.63929,
        "color": "#4aa84f",
    },
}

LOW_HZ = 0.5
HIGH_HZ = 4.0
C_BANDS = ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0))
MERGE_GAP_S = 60.0
SCORE_START_S = 120.0

FULL_DAY_BIN_S = 10.0
ZOOM_BIN_S = 1.0
ZOOM_BEFORE_P_S = 180.0
ZOOM_AFTER_P_S = 1800.0

OUTPUT_ROOT = (
    STAGE_TWO / "outputs" / "detector_tests"
    / "real_earthquake_day_review" / EVENT["event_id"]
)


def utc(text):
    return UTCDateTime(text)


def write_candidate_csv(path, rows):
    fields = [
        "event_id", "method", "candidate_number",
        "start_utc", "end_utc", "duration_s",
        "start_hour_utc", "end_hour_utc",
        "peak_amplitude_m_s", "snr_db", "ends_at_boundary",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fetch_raw_day(client, day_start):
    """Fetch the UTC day plus padding, split into three requests."""
    day_end = day_start + 86400.0
    padded_start = day_start - PADDING_S
    padded_end = day_end + PADDING_S
    dt = 1.0 / FS

    segments = (
        (padded_start, day_start),
        (day_start, day_end),
        (day_end, padded_end),
    )

    stream = Stream()
    for start, end_exclusive in segments:
        part = client.get_waveforms(
            network=NETWORK,
            station=STATION,
            location="",
            channel="BH?",
            starttime=UTCDateTime(start),
            endtime=UTCDateTime(end_exclusive - dt),
            attach_response=False,
        )
        stream += part

    expected = round((padded_end - padded_start) * FS)
    arrays = {}

    for channel in CHANNELS:
        traces = [
            tr for tr in stream
            if tr.stats.network == NETWORK
            and tr.stats.station == STATION
            and tr.stats.channel == channel
        ]
        if not traces:
            raise RuntimeError(
                f"No waveform returned for {NETWORK}.{STATION}..{channel}"
            )

        values = np.zeros(expected, dtype=np.float64)
        present = np.zeros(expected, dtype=bool)

        for tr in traces:
            if abs(tr.stats.sampling_rate - FS) > 1e-6:
                raise RuntimeError(
                    f"{channel}: sample rate {tr.stats.sampling_rate}, "
                    f"expected {FS}"
                )
            if np.ma.is_masked(tr.data):
                raise RuntimeError(f"{channel} contains masked samples")

            incoming = np.asarray(tr.data, dtype=np.float64)
            if not np.isfinite(incoming).all():
                raise RuntimeError(f"{channel} contains NaN or Inf")

            offset_float = (tr.stats.starttime - padded_start) * FS
            offset = round(offset_float)
            if abs(offset_float - offset) > 1e-3:
                raise RuntimeError(f"{channel} is off the sample grid")

            source_first = max(0, -offset)
            target_first = max(0, offset)
            if target_first >= expected or source_first >= len(incoming):
                continue

            count = min(
                len(incoming) - source_first,
                expected - target_first,
            )
            target = slice(target_first, target_first + count)
            source = incoming[source_first:source_first + count]
            overlap = present[target]

            if np.any(overlap):
                if not np.allclose(
                    values[target][overlap],
                    source[overlap],
                    rtol=0.0,
                    atol=1e-12,
                ):
                    raise RuntimeError(
                        f"Conflicting repeated samples in {channel}"
                    )

            destination = values[target]
            destination[~overlap] = source[~overlap]
            values[target] = destination
            present[target] = True

        if not present.all():
            missing = int(np.flatnonzero(~present)[0])
            missing_time = padded_start + missing / FS
            raise RuntimeError(
                f"Waveform gap in {channel} near "
                f"{UTCDateTime(missing_time)}"
            )

        arrays[channel] = values

    return arrays, UTCDateTime(padded_start)


def prepare_day(arrays, padded_start, day_start, inventory):
    """Apply the project's response correction and trim to one UTC day."""
    padded_duration = 86400.0 + 2 * PADDING_S
    taper_fraction = (2 * PADDING_S) / padded_duration
    pad_samples = round(PADDING_S * FS)
    day_samples = round(86400.0 * FS)

    columns = []
    for channel in CHANNELS:
        corrected = prep._correct_channel(
            values=arrays[channel],
            channel=channel,
            padded_start=padded_start.datetime,
            inventory=inventory,
            sampling_rate_hz=FS,
            filter_corners=prep.FILTER_C,
            taper_fraction=taper_fraction,
        )
        day_data = corrected[pad_samples:pad_samples + day_samples]
        if len(day_data) != day_samples:
            raise RuntimeError(f"Wrong day length for {channel}")
        columns.append(day_data)

    return np.column_stack(columns), day_start


def estimate_arrivals(inventory):
    origin = utc(EVENT["origin_utc"])
    coordinates = inventory.get_coordinates("NK.KKN..BHZ")

    distance_m, _, _ = gps2dist_azimuth(
        EVENT["latitude"], EVENT["longitude"],
        coordinates["latitude"], coordinates["longitude"],
    )
    distance_deg = kilometers2degrees(distance_m / 1000.0)

    model = TauPyModel(model="iasp91")
    arrivals = model.get_travel_times(
        source_depth_in_km=EVENT["depth_km"],
        distance_in_degree=distance_deg,
        phase_list=["P", "p", "Pg", "Pn", "S", "s", "Sg", "Sn"],
    )

    p = [
        a for a in arrivals
        if a.name in ("P", "p", "Pg", "Pn")
    ]
    s = [
        a for a in arrivals
        if a.name in ("S", "s", "Sg", "Sn")
    ]

    manual_end = (
        utc(MANUAL_EVENT_END_UTC)
        if MANUAL_EVENT_END_UTC.strip() else None
    )

    return {
        "origin": origin,
        "p": origin + min(a.time for a in p) if p else None,
        "s": origin + min(a.time for a in s) if s else None,
        "manual_end": manual_end,
        "distance_km": distance_m / 1000.0,
    }


def make_envelope(values, fs, bin_seconds):
    samples_per_bin = max(1, round(fs * bin_seconds))
    count = len(values) // samples_per_bin
    if count == 0:
        return np.array([]), np.array([]), np.array([])

    bins = values[:count * samples_per_bin].reshape(
        count, samples_per_bin
    )
    centers_s = (
        np.arange(count) * samples_per_bin + samples_per_bin / 2
    ) / fs
    return centers_s, bins.min(axis=1), bins.max(axis=1)


def robust_limit(lows, highs):
    values = np.concatenate((np.abs(lows), np.abs(highs)))
    values = values[np.isfinite(values)]
    if not len(values):
        return 1.0
    limit = float(np.percentile(values, 99.5) * 1.25)
    return limit if limit > 0 else 1.0


def hour_from_day(timestamp, day_start):
    return None if timestamp is None else (timestamp - day_start) / 3600.0


def draw_markers(axes, markers, day_start):
    specs = (
        ("origin", "black", "--"),
        ("p", "#b222a8", "-."),
        ("s", "#117a65", "-."),
        ("manual_end", "#c0392b", ":"),
    )
    for ax in axes:
        for key, color, style in specs:
            timestamp = markers[key]
            hour = hour_from_day(timestamp, day_start)
            if hour is not None:
                ax.axvline(
                    hour, color=color, linestyle=style,
                    linewidth=1.0, alpha=0.9,
                )


def add_candidate_shading(ax, intervals, method, fs):
    for first, last in intervals:
        ax.axvspan(
            first / fs / 3600.0,
            last / fs / 3600.0,
            color=METHODS[method]["color"],
            alpha=0.07,
            linewidth=0,
        )


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    day_start = utc(EVENT["origin_utc"][:10] + "T00:00:00Z")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    try:
        client = Client("https://service.earthscope.org", timeout=180)
        raw_arrays, padded_start = fetch_raw_day(client, day_start)
    except Exception as exc:
        raise RuntimeError(
            "Could not fetch a complete NK.KKN day from EarthScope. "
            "Check waveform availability, network access, and credentials. "
            f"Original error: {exc}"
        ) from exc

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    data, day_start = prepare_day(
        raw_arrays, padded_start, day_start, inventory
    )
    markers = estimate_arrivals(inventory)

    fs = FS
    scored_start = round(SCORE_START_S * fs)
    scored_seconds = 86400.0 - SCORE_START_S
    noise_reference = data[round(20 * fs):round(120 * fs)]

    intervals_by_method = {}
    candidate_rows = []
    method_summary = {}

    for method, values in METHODS.items():
        config = detector.DetectorConfig(
            fs=fs,
            sta_s=values["sta_s"],
            lta_s=values["lta_s"],
            low_hz=LOW_HZ,
            high_hz=HIGH_HZ,
            merge_gap_s=MERGE_GAP_S,
            bands=C_BANDS,
        )
        noise_power = detector.estimate_noise_power(
            noise_reference, config
        )
        filtered, ratios = detector.calculate_ratios(
            data, noise_power, config
        )

        raw = detector.find_triggers(
            ratios[method], values["on"], values["off"]
        )
        merged = detector.merge_triggers(raw, config)
        merged = [(a, b) for a, b in merged if a >= scored_start]
        intervals_by_method[method] = merged

        catalogue = detector.make_catalogue(
            merged, filtered, day_start.datetime, method, config
        )
        total_s = sum((b - a) / fs for a, b in merged)
        method_summary[method] = {
            "count": len(merged),
            "duration_s": total_s,
            "active_pct": 100.0 * total_s / scored_seconds,
        }

        for number, row in enumerate(catalogue, start=1):
            first, last = merged[number - 1]
            candidate_rows.append({
                "event_id": EVENT["event_id"],
                "method": method,
                "candidate_number": number,
                "start_utc": row["start_utc"],
                "end_utc": row["end_utc"],
                "duration_s": row["duration_s"],
                "start_hour_utc": first / fs / 3600.0,
                "end_hour_utc": last / fs / 3600.0,
                "peak_amplitude_m_s": row["peak_amplitude_m_s"],
                "snr_db": row["snr_db"],
                "ends_at_boundary": row["ends_at_boundary"],
            })

        del filtered, ratios, noise_power

    filtered_waveform = detector.filter_recording(
        data, LOW_HZ, HIGH_HZ, fs
    )

    # Full-day plot. The percentile limit stops a few spikes from flattening
    # the rest of the day; the waveform outside that limit is visually clipped.
    fig, axes = plt.subplots(
        4, 1, figsize=(17, 12), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 0.65]},
    )

    for channel_index, channel in enumerate(CHANNELS):
        ax = axes[channel_index]
        centers, lows, highs = make_envelope(
            filtered_waveform[:, channel_index],
            fs, FULL_DAY_BIN_S,
        )
        ax.fill_between(
            centers / 3600.0, lows, highs,
            color="black", linewidth=0, alpha=0.65,
        )
        ax.set_ylim(
            -robust_limit(lows, highs),
            robust_limit(lows, highs),
        )
        for method in ("A", "B", "C"):
            add_candidate_shading(
                ax, intervals_by_method[method], method, fs
            )
        ax.set_ylabel(f"{channel}\nvelocity")
        ax.grid(axis="x", alpha=0.2)

    candidate_ax = axes[3]
    for lane, method in enumerate(("A", "B", "C")):
        for first, last in intervals_by_method[method]:
            candidate_ax.broken_barh(
                [(first / fs / 3600.0, (last - first) / fs / 3600.0)],
                (lane - 0.3, 0.6),
                facecolors=METHODS[method]["color"],
                alpha=0.85,
            )
    candidate_ax.set_yticks([0, 1, 2], ["A", "B", "C"])
    candidate_ax.set_ylabel("Candidates")
    candidate_ax.grid(axis="x", alpha=0.2)

    draw_markers(axes, markers, day_start)
    axes[-1].set_xlim(0, 24)
    axes[-1].set_xticks(np.arange(0, 25, 1))
    axes[-1].set_xlabel("Hours from 2020-09-15 00:00 UTC")

    legend = [
        plt.Line2D([0], [0], color=METHODS[m]["color"],
                   linewidth=7, label=f"Method {m}")
        for m in ("A", "B", "C")
    ]
    legend += [
        plt.Line2D([0], [0], color="black", linestyle="--",
                   label="USGS origin"),
        plt.Line2D([0], [0], color="#b222a8", linestyle="-.",
                   label="Predicted P"),
        plt.Line2D([0], [0], color="#117a65", linestyle="-.",
                   label="Predicted S"),
    ]
    if markers["manual_end"] is not None:
        legend.append(
            plt.Line2D([0], [0], color="#c0392b", linestyle=":",
                       label="Manual event end")
        )

    fig.legend(handles=legend, loc="upper right", ncol=3, fontsize=8)
    fig.suptitle(
        f"{EVENT['event_id']} | M{EVENT['magnitude']} "
        f"{EVENT['magnitude_type']} | NK.KKN | 2020-09-15 UTC\n"
        "Corrected 0.5–4 Hz waveform; full-day y-range clipped at "
        "the 99.5th percentile",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    full_day_plot = output_dir / "full_day_waveform_and_candidates.png"
    fig.savefig(full_day_plot, dpi=160)
    plt.close(fig)

    # Zoom around predicted P so the event waveform is large enough to inspect.
    center = markers["p"] or markers["origin"]
    zoom_start = max(day_start, center - ZOOM_BEFORE_P_S)
    zoom_end = min(day_start + 86400.0, center + ZOOM_AFTER_P_S)
    first_sample = max(0, round((zoom_start - day_start) * fs))
    last_sample = min(len(data), round((zoom_end - day_start) * fs))

    fig, axes = plt.subplots(
        4, 1, figsize=(16, 12), sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 0.65]},
    )

    for channel_index, channel in enumerate(CHANNELS):
        ax = axes[channel_index]
        centers, lows, highs = make_envelope(
            filtered_waveform[first_sample:last_sample, channel_index],
            fs, ZOOM_BIN_S,
        )
        zoom_origin_offset_s = (zoom_start - day_start)
        centers_utc_s = centers + zoom_origin_offset_s
        ax.fill_between(
            centers_utc_s / 3600.0, lows, highs,
            color="black", linewidth=0, alpha=0.7,
        )
        limit = robust_limit(lows, highs)
        ax.set_ylim(-limit, limit)

        for method in ("A", "B", "C"):
            for first, last in intervals_by_method[method]:
                if last <= first_sample or first >= last_sample:
                    continue
                ax.axvspan(
                    first / fs / 3600.0,
                    last / fs / 3600.0,
                    color=METHODS[method]["color"],
                    alpha=0.10,
                    linewidth=0,
                )
        ax.set_ylabel(f"{channel}\nvelocity")
        ax.grid(axis="x", alpha=0.2)

    for lane, method in enumerate(("A", "B", "C")):
        for first, last in intervals_by_method[method]:
            if last <= first_sample or first >= last_sample:
                continue
            candidate_ax = axes[3]
            candidate_ax.broken_barh(
                [(first / fs / 3600.0, (last - first) / fs / 3600.0)],
                (lane - 0.3, 0.6),
                facecolors=METHODS[method]["color"],
                alpha=0.85,
            )

    axes[3].set_yticks([0, 1, 2], ["A", "B", "C"])
    axes[3].set_ylabel("Candidates")
    axes[3].grid(axis="x", alpha=0.2)

    draw_markers(axes, markers, day_start)
    axes[-1].set_xlim(
        (zoom_start - day_start) / 3600.0,
        (zoom_end - day_start) / 3600.0,
    )
    axes[-1].set_xlabel("Hours from 2020-09-15 00:00 UTC")
    fig.suptitle(
        f"{EVENT['event_id']} event-centered waveform view\n"
        "1 s min/max envelope; robust y-range; colored spans are candidates",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    zoom_plot = output_dir / "event_zoom_waveform_and_candidates.png"
    fig.savefig(zoom_plot, dpi=160)
    plt.close(fig)

    candidate_csv = output_dir / "detected_candidates.csv"
    write_candidate_csv(candidate_csv, candidate_rows)

    print(f"event_id={EVENT['event_id']}")
    print(f"day_start_utc={day_start}")
    print(f"usgs_origin_utc={markers['origin']}")
    print(f"predicted_p_arrival_utc={markers['p']}")
    print(f"predicted_s_arrival_utc={markers['s']}")
    print(f"manual_event_end_utc={markers['manual_end']}")
    print(f"distance_from_inventory_km={markers['distance_km']:.2f}")
    print(f"full_day_plot={full_day_plot}")
    print(f"event_zoom_plot={zoom_plot}")
    print(f"candidate_csv={candidate_csv}")

    for method in ("A", "B", "C"):
        row = method_summary[method]
        print(
            f"{method}: candidates={row['count']}, "
            f"sum_duration_h={row['duration_s'] / 3600:.2f}, "
            f"active_pct={row['active_pct']:.2f}%"
        )

    if markers["manual_end"] is None:
        print(
            "No catalogue event-end time was supplied; this run can check "
            "detection but cannot score duration recovery."
        )


if __name__ == "__main__":
    main()