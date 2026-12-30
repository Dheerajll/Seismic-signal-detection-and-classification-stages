from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np
from obspy import read


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
SYNTHETIC_ROOT = STAGE_TWO / "synthetic_screening_v2"
METADATA_DIR = SYNTHETIC_ROOT / "metadata"

RECORDINGS_CSV = METADATA_DIR / "recordings.csv"
EVENTS_CSV = METADATA_DIR / "events.csv"

OUTPUT_DIR = STAGE_TWO / "outputs" / "detector_tests"
CHANNELS = ("BHZ", "BHN", "BHE")
EXPECTED_SAMPLE_RATE_HZ = 50.0

# ---------- End editable configuration ----------


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    recordings = read_rows(RECORDINGS_CSV)
    events = read_rows(EVENTS_CSV)

    event_by_id = {
        row["recording_id"]: row
        for row in events
    }

    event_recordings = [
        row
        for row in recordings
        if row["cls"] in ("earthquake", "slope_collapse")
    ]

    if not event_recordings:
        raise ValueError("No EQ or SC recordings found in recordings.csv")

    audit_rows = []
    examples = {}

    for record in event_recordings:
        recording_id = record["recording_id"]
        event = event_by_id.get(recording_id)

        if event is None:
            raise ValueError(f"Missing event metadata for {recording_id}")

        clean_path_text = record.get("clean_path", "")
        if not clean_path_text:
            raise ValueError(f"No clean_path recorded for {recording_id}")

        clean_path = SYNTHETIC_ROOT / clean_path_text
        if not clean_path.is_file():
            raise FileNotFoundError(clean_path)

        stream = read(str(clean_path))

        arrival_s = float(event["arrival_s"])
        end_s = float(event["end_s"])

        arrays = {}
        starts = []

        for channel in CHANNELS:
            traces = stream.select(channel=channel)

            if len(traces) != 1:
                raise ValueError(
                    f"{recording_id} {channel}: expected one trace, "
                    f"found {len(traces)}"
                )

            trace = traces[0]

            if abs(
                trace.stats.sampling_rate - EXPECTED_SAMPLE_RATE_HZ
            ) > 1e-6:
                raise ValueError(
                    f"{recording_id} {channel}: sample rate is "
                    f"{trace.stats.sampling_rate}, expected "
                    f"{EXPECTED_SAMPLE_RATE_HZ}"
                )

            values = np.asarray(trace.data, dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"{recording_id} {channel}: NaN or Inf found")

            arrays[channel] = values
            starts.append(trace.stats.starttime)

        if len({start.timestamp for start in starts}) != 1:
            raise ValueError(f"{recording_id}: channel start times differ")

        lengths = {len(values) for values in arrays.values()}
        if len(lengths) != 1:
            raise ValueError(f"{recording_id}: channel sample counts differ")

        npts = lengths.pop()
        duration_s = npts / EXPECTED_SAMPLE_RATE_HZ

        if not (0 <= arrival_s < end_s <= duration_s):
            raise ValueError(
                f"{recording_id}: labeled event timing is outside "
                f"the waveform; arrival={arrival_s}s, end={end_s}s, "
                f"waveform duration={duration_s}s"
            )

        first = round(arrival_s * EXPECTED_SAMPLE_RATE_HZ)
        last = round(end_s * EXPECTED_SAMPLE_RATE_HZ)

        row = {
            "recording_id": recording_id,
            "event_type": event["event_type"],
            "model_name": event["model_name"],
            "onset_style": event["onset_style"],
            "units_from_metadata": record["units"],
            "sample_rate_hz": EXPECTED_SAMPLE_RATE_HZ,
            "npts": npts,
            "waveform_duration_s": duration_s,
            "arrival_s": arrival_s,
            "end_s": end_s,
        }

        for channel, values in arrays.items():
            event_values = values[first:last]
            row[f"{channel}_event_rms_m_s"] = float(
                np.sqrt(np.mean(event_values ** 2))
            )
            row[f"{channel}_event_peak_abs_m_s"] = float(
                np.max(np.abs(event_values))
            )

        audit_rows.append(row)

        event_type = event["event_type"]
        if event_type not in examples:
            examples[event_type] = (
                arrays["BHZ"],
                arrival_s,
                end_s,
                recording_id,
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audit_path = OUTPUT_DIR / "synthetic_clean_template_audit.csv"
    fields = list(audit_rows[0].keys())

    with audit_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(audit_rows)

    fig, axes = plt.subplots(
        len(examples),
        1,
        figsize=(12, 7),
        squeeze=False,
    )

    for axis, (event_type, example) in zip(
        axes[:, 0],
        sorted(examples.items()),
    ):
        values, arrival_s, end_s, recording_id = example

        plot_start_s = max(0.0, arrival_s - 10.0)
        plot_end_s = min(
            len(values) / EXPECTED_SAMPLE_RATE_HZ,
            end_s + 10.0,
        )

        first = round(plot_start_s * EXPECTED_SAMPLE_RATE_HZ)
        last = round(plot_end_s * EXPECTED_SAMPLE_RATE_HZ)

        times = (
            np.arange(first, last) / EXPECTED_SAMPLE_RATE_HZ - arrival_s
        )

        axis.plot(times, values[first:last], linewidth=0.7)
        axis.axvline(0.0, color="black", linestyle="--", linewidth=0.8)
        axis.axvline(
            end_s - arrival_s,
            color="gray",
            linestyle=":",
            linewidth=0.8,
        )
        axis.set_title(f"{event_type}: {recording_id}")
        axis.set_xlabel("Seconds relative to labeled arrival")
        axis.set_ylabel("BHZ clean signal (m/s)")
        axis.grid(True, alpha=0.25)

    fig.tight_layout()

    plot_path = OUTPUT_DIR / "synthetic_clean_template_examples.png"
    fig.savefig(plot_path, dpi=150)

    counts = {}
    for row in audit_rows:
        event_type = row["event_type"]
        counts[event_type] = counts.get(event_type, 0) + 1

    print("Synthetic template audit PASS")
    print(f"template_count={len(audit_rows)}")
    print(f"event_type_counts={counts}")
    print(f"sample_rate_hz={EXPECTED_SAMPLE_RATE_HZ}")
    print(f"audit_csv={audit_path}")
    print(f"example_plot={plot_path}")

    plt.show()


if __name__ == "__main__":
    main()