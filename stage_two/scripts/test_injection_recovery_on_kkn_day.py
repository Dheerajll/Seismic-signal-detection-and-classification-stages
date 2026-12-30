from pathlib import Path
import csv
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
from obspy import UTCDateTime, read


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"

SYNTHETIC_ROOT = STAGE_TWO / "synthetic_screening_v2"
RECORDINGS_CSV = SYNTHETIC_ROOT / "metadata" / "recordings.csv"
EVENTS_CSV = SYNTHETIC_ROOT / "metadata" / "events.csv"

SHORTLIST_CSV = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "synthetic_screening_top5_per_method.csv"
)

OUTPUT_DIR = STAGE_TWO / "outputs" / "detector_tests"

DAY_START_UTC = "2021-01-12T00:00:00Z"
PADDING_S = 480.0
SAMPLE_RATE_HZ = 50.0
CHANNELS = ("BHZ", "BHN", "BHE")

# Proposed pilot levels. SNR here is measured after a common 0.5–8 Hz
# filter, using 3-component RMS over the labeled event interval.
TARGET_SNR_DB = (-6.0, 0.0, 6.0, 12.0)
SNR_BAND_HZ = (0.5, 8.0)

# Put synthetic arrivals at regular, separated times throughout the day.
FIRST_ARRIVAL_S = 300.0
ARRIVAL_SPACING_S = 900.0
RANDOM_SEED = 20261229

# Include a little quiet template before arrival and after labeled event end.
TEMPLATE_LEAD_S = 5.0
TEMPLATE_TAIL_S = 10.0

# Same initial detector scoring exclusion used in the shortlist KKN test.
SCORE_START_S = 120.0

# Candidate counts in the untouched day are background triggers, not verified
# false alarms because the KKN day does not have event labels.
# ---------- End editable configuration ----------


sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import candidate_detector as detector


C_BANDS = {
    (0.5, 4.0): ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0)),
    (0.5, 8.0): ((0.5, 2.0), (2.0, 4.0), (4.0, 8.0)),
    (1.0, 5.0): ((1.0, 2.0), (2.0, 3.5), (3.5, 5.0)),
    (1.0, 8.0): ((1.0, 3.0), (3.0, 5.0), (5.0, 8.0)),
    (2.0, 8.0): ((2.0, 4.0), (4.0, 6.0), (6.0, 8.0)),
    (2.0, 12.0): ((2.0, 5.0), (5.0, 8.0), (8.0, 12.0)),
}


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_rank_one_settings():
    rows = read_rows(SHORTLIST_CSV)
    selected = {}

    for row in rows:
        method = row["method"]
        rank = int(row["rank_by_synthetic_noise_rate"])
        if rank == 1:
            selected[method] = row

    if set(selected) != {"A", "B", "C"}:
        raise ValueError("Expected rank-1 shortlist rows for A, B, and C")

    return selected


def load_templates():
    recordings = read_rows(RECORDINGS_CSV)
    events = read_rows(EVENTS_CSV)
    event_by_id = {row["recording_id"]: row for row in events}

    templates = []
    for record in recordings:
        if record["cls"] not in ("earthquake", "slope_collapse"):
            continue

        recording_id = record["recording_id"]
        event = event_by_id.get(recording_id)
        if event is None:
            raise ValueError(f"Missing event metadata for {recording_id}")

        clean_path_text = record.get("clean_path", "")
        if not clean_path_text:
            raise ValueError(f"Missing clean_path for {recording_id}")

        clean_path = SYNTHETIC_ROOT / clean_path_text
        if not clean_path.is_file():
            raise FileNotFoundError(clean_path)

        stream = read(str(clean_path))
        arrays = []

        for channel in CHANNELS:
            traces = stream.select(channel=channel)
            if len(traces) != 1:
                raise ValueError(
                    f"{recording_id} {channel}: expected one trace, "
                    f"found {len(traces)}"
                )

            trace = traces[0]
            if abs(trace.stats.sampling_rate - SAMPLE_RATE_HZ) > 1e-6:
                raise ValueError(
                    f"{recording_id} {channel}: wrong sample rate"
                )

            values = np.asarray(trace.data, dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"{recording_id} {channel}: NaN or Inf")

            arrays.append(values)

        if len({len(values) for values in arrays}) != 1:
            raise ValueError(f"{recording_id}: channel lengths differ")

        arrival_s = float(event["arrival_s"])
        end_s = float(event["end_s"])
        duration_s = len(arrays[0]) / SAMPLE_RATE_HZ
        if not (0 <= arrival_s < end_s <= duration_s):
            raise ValueError(f"{recording_id}: invalid event timing")

        units = record.get("units", "").strip().lower()
        if units and units not in ("m/s", "m s-1", "m s^-1", "m/sec"):
            raise ValueError(
                f"{recording_id}: expected velocity units, found {units!r}"
            )

        templates.append(
            {
                "recording_id": recording_id,
                "event_type": event["event_type"],
                "arrays": np.column_stack(arrays),
                "arrival_s": arrival_s,
                "end_s": end_s,
            }
        )

    if len(templates) != 24:
        raise ValueError(f"Expected 24 templates, found {len(templates)}")

    return templates


def make_schedule(templates, day_samples, fs):
    trials = [
        (template, snr_db)
        for template in templates
        for snr_db in TARGET_SNR_DB
    ]

    rng = random.Random(RANDOM_SEED)
    rng.shuffle(trials)

    schedule = []
    for slot, (template, snr_db) in enumerate(trials):
        arrival_s = FIRST_ARRIVAL_S + slot * ARRIVAL_SPACING_S
        arrival_sample = round(arrival_s * fs)

        if arrival_sample >= day_samples:
            raise ValueError("Injection schedule extends beyond the day")

        schedule.append(
            {
                "template": template,
                "target_snr_db": snr_db,
                "arrival_s": arrival_s,
                "arrival_sample": arrival_sample,
            }
        )

    return schedule


def rms_three_component(values):
    return float(np.sqrt(np.mean(np.sum(values ** 2, axis=1))))


def add_injections(data, schedule, fs):
    low, high = SNR_BAND_HZ
    background_filtered = detector.filter_recording(data, low, high, fs)

    injected = data.copy()
    trial_rows = []

    for trial_number, item in enumerate(schedule, start=1):
        template = item["template"]
        values = template["arrays"]
        arrival_s = template["arrival_s"]
        end_s = template["end_s"]
        arrival_sample = item["arrival_sample"]
        target_snr_db = item["target_snr_db"]

        source_arrival = round(arrival_s * fs)
        source_end = round(end_s * fs)
        source_first = max(0, source_arrival - round(TEMPLATE_LEAD_S * fs))
        source_last = min(
            len(values),
            source_end + round(TEMPLATE_TAIL_S * fs),
        )
        source_segment = values[source_first:source_last]

        lead_samples = source_arrival - source_first
        target_first = arrival_sample - lead_samples
        target_last = target_first + len(source_segment)

        if target_first < 0 or target_last > len(data):
            raise ValueError(
                f"{template['recording_id']} injection does not fit in day"
            )

        noise_first = arrival_sample - round(60.0 * fs)
        if noise_first < 0:
            raise ValueError("Not enough pre-event noise for SNR estimate")

        noise = background_filtered[noise_first:arrival_sample]
        noise_rms = rms_three_component(noise)

        padded_template = np.vstack(
            (
                np.zeros((round(60.0 * fs), 3), dtype=np.float64),
                source_segment,
            )
        )
        filtered_template = detector.filter_recording(
            padded_template, low, high, fs
        )
        event_first = round(60.0 * fs) + lead_samples
        event_last = event_first + (source_end - source_arrival)
        signal_rms = rms_three_component(
            filtered_template[event_first:event_last]
        )

        if noise_rms <= 0 or signal_rms <= 0:
            raise ValueError(
                f"Cannot calculate SNR for {template['recording_id']}"
            )

        scale = noise_rms * (10.0 ** (target_snr_db / 20.0)) / signal_rms
        injected[target_first:target_last] += scale * source_segment

        trial_rows.append(
            {
                "trial": trial_number,
                "recording_id": template["recording_id"],
                "event_type": template["event_type"],
                "target_snr_db": target_snr_db,
                "arrival_s": item["arrival_s"],
                "end_s": item["arrival_s"] + (end_s - arrival_s),
                "scale_factor": scale,
                "measured_template_rms_m_s": signal_rms,
                "local_background_rms_m_s": noise_rms,
            }
        )

    return injected, trial_rows


def detector_candidates(data, prepared, setting, noise_power):
    method = setting["method"]
    low = float(setting["low_hz"])
    high = float(setting["high_hz"])

    bands = C_BANDS.get((low, high), ())
    config = detector.DetectorConfig(
        fs=prepared.sampling_rate_hz,
        sta_s=float(setting["sta_s"]),
        lta_s=float(setting["lta_s"]),
        low_hz=low,
        high_hz=high,
        merge_gap_s=float(setting["merge_gap_s"]),
        bands=bands,
    )

    filtered = detector.filter_recording(
        data, low, high, prepared.sampling_rate_hz
    )

    if method == "A":
        energy = detector.calculate_energy(filtered)
        ratio = detector.calculate_sta_lta(energy, config)

    elif method == "B":
        energy = np.mean(
            filtered ** 2 / np.asarray(noise_power),
            axis=1,
        )
        ratio = detector.calculate_sta_lta(energy, config)

    elif method == "C":
        if not bands:
            raise ValueError(f"No C subbands for {low}-{high} Hz")

        band_ratios = []
        for band_low, band_high in bands:
            band_filtered = detector.filter_recording(
                data,
                band_low,
                band_high,
                prepared.sampling_rate_hz,
            )
            energy = detector.calculate_energy(band_filtered)
            band_ratios.append(detector.calculate_sta_lta(energy, config))

        ratio = np.max(np.stack(band_ratios), axis=0)

    else:
        raise ValueError(f"Unexpected method {method}")

    triggers = detector.find_triggers(
        ratio,
        float(setting["on"]),
        float(setting["off"]),
    )
    merged = detector.merge_triggers(triggers, config)

    first_scored_sample = round(SCORE_START_S * prepared.sampling_rate_hz)
    merged = [
        (start, end)
        for start, end in merged
        if start >= first_scored_sample
    ]

    return detector.make_catalogue(
        merged,
        filtered,
        prepared.start_utc.datetime,
        method,
        config,
    )


def candidate_hits_trial(candidates, trial, day_start):
    expected_start = day_start + trial["arrival_s"] - 5.0
    expected_end = day_start + trial["end_s"] + 20.0

    hits = []
    for candidate in candidates:
        start = UTCDateTime(candidate["start_utc"])
        end = UTCDateTime(candidate["end_utc"])
        if start <= expected_end and end >= expected_start:
            hits.append(candidate)

    return hits


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this command from the stage_two folder")

    settings = load_rank_one_settings()
    templates = load_templates()

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    blocks = prep.load_blocks()
    prepared = prep.prepare_recording(
        day_start_utc=DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=PADDING_S,
    )

    if abs(prepared.sampling_rate_hz - SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError("Prepared KKN sample rate is not 50 Hz")

    schedule = make_schedule(
        templates,
        len(prepared.data),
        prepared.sampling_rate_hz,
    )
    injected_data, trial_rows = add_injections(
        prepared.data,
        schedule,
        prepared.sampling_rate_hz,
    )

    summary_rows = []
    candidate_rows = []

    for method in ("A", "B", "C"):
        setting = settings[method]
        config = detector.DetectorConfig(
            fs=prepared.sampling_rate_hz,
            sta_s=float(setting["sta_s"]),
            lta_s=float(setting["lta_s"]),
            low_hz=float(setting["low_hz"]),
            high_hz=float(setting["high_hz"]),
            merge_gap_s=float(setting["merge_gap_s"]),
            bands=C_BANDS.get(
                (float(setting["low_hz"]), float(setting["high_hz"])),
                (),
            ),
        )

        # Method B uses unmodified KKN data for its noise reference.
        noise_power = detector.estimate_noise_power(
            prepared.data[round(20 * prepared.sampling_rate_hz):
                          round(120 * prepared.sampling_rate_hz)],
            config,
        )

        baseline_candidates = detector_candidates(
            prepared.data, prepared, setting, noise_power
        )
        injected_candidates = detector_candidates(
            injected_data, prepared, setting, noise_power
        )

        for run_name, candidates in (
            ("baseline", baseline_candidates),
            ("injected", injected_candidates),
        ):
            for candidate in candidates:
                candidate_rows.append(
                    {
                        "method": method,
                        "run": run_name,
                        **candidate,
                    }
                )

        for trial in trial_rows:
            baseline_hits = candidate_hits_trial(
                baseline_candidates,
                trial,
                prepared.start_utc,
            )
            injected_hits = candidate_hits_trial(
                injected_candidates,
                trial,
                prepared.start_utc,
            )

            summary_rows.append(
                {
                    "method": method,
                    "shortlist_rank": 1,
                    "recording_id": trial["recording_id"],
                    "event_type": trial["event_type"],
                    "target_snr_db": trial["target_snr_db"],
                    "arrival_utc": (
                        prepared.start_utc + trial["arrival_s"]
                    ).isoformat(),
                    "baseline_candidate_in_window": bool(baseline_hits),
                    "injected_candidate_in_window": bool(injected_hits),
                    "new_hit_after_injection": (
                        bool(injected_hits) and not bool(baseline_hits)
                    ),
                    "baseline_candidate_count": len(baseline_candidates),
                    "injected_candidate_count": len(injected_candidates),
                }
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    day_label = UTCDateTime(DAY_START_UTC).strftime("%Y%m%d")

    summary_path = (
        OUTPUT_DIR / f"kkn_{day_label}_injection_recovery_summary.csv"
    )
    candidates_path = (
        OUTPUT_DIR / f"kkn_{day_label}_injection_recovery_candidates.csv"
    )
    trials_path = (
        OUTPUT_DIR / f"kkn_{day_label}_injection_recovery_trials.csv"
    )
    plot_path = (
        OUTPUT_DIR / f"kkn_{day_label}_injection_recovery.png"
    )

    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    with candidates_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(candidate_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(candidate_rows)

    with trials_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(trial_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(trial_rows)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    for axis, method in zip(axes, ("A", "B", "C")):
        for event_type in ("earthquake", "slope_collapse"):
            points = []
            for snr_db in TARGET_SNR_DB:
                matching = [
                    row for row in summary_rows
                    if row["method"] == method
                    and row["event_type"] == event_type
                    and float(row["target_snr_db"]) == snr_db
                ]
                denominator = len(matching)
                recovered = sum(
                    bool(row["new_hit_after_injection"])
                    for row in matching
                )
                percent = 100.0 * recovered / denominator if denominator else 0
                points.append((snr_db, percent))

            axis.plot(
                [point[0] for point in points],
                [point[1] for point in points],
                marker="o",
                label=event_type,
            )

        axis.set_title(f"Method {method}, rank 1")
        axis.set_xlabel("Target SNR (dB)")
        axis.grid(True, alpha=0.25)
        axis.set_xticks(TARGET_SNR_DB)

    axes[0].set_ylabel("New detections after injection (%)")
    axes[-1].legend()
    fig.suptitle(
        f"KKN injection recovery: {UTCDateTime(DAY_START_UTC).date} UTC"
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.show()

    print("KKN injection recovery PASS")
    print(f"day_start_utc={DAY_START_UTC}")
    print(f"padding_s={PADDING_S:g}")
    print(f"template_count={len(templates)}")
    print(f"injection_trials={len(trial_rows)}")
    print(f"target_snr_db={TARGET_SNR_DB}")
    print(f"summary_csv={summary_path}")
    print(f"trial_csv={trials_path}")
    print(f"candidate_csv={candidates_path}")
    print(f"recovery_plot={plot_path}")

    print("\nRank-1 recovery by method, event type, and target SNR:")
    for method in ("A", "B", "C"):
        for event_type in ("earthquake", "slope_collapse"):
            for snr_db in TARGET_SNR_DB:
                matching = [
                    row for row in summary_rows
                    if row["method"] == method
                    and row["event_type"] == event_type
                    and float(row["target_snr_db"]) == snr_db
                ]
                recovered = sum(
                    bool(row["new_hit_after_injection"])
                    for row in matching
                )
                print(
                    f"{method} {event_type} {snr_db:g} dB: "
                    f"new hits={recovered}/{len(matching)}"
                )


if __name__ == "__main__":
    main()