from pathlib import Path
import argparse
import csv
import itertools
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

DAY_START_UTC = "2021-01-12T00:00:00Z"
PADDING_S = 480.0
SAMPLE_RATE_HZ = 50.0
CHANNELS = ("BHZ", "BHN", "BHE")

# The SNR is measured in this common band for every method.
SNR_BAND_HZ = (0.5, 8.0)
TARGET_SNR_DB = (-6.0, 0.0, 6.0, 12.0)

# Each template keeps the same arrival time across all four SNR runs.
FIRST_ARRIVAL_S = 300.0
ARRIVAL_SPACING_S = 3600.0
RANDOM_SEED = 20261229

TEMPLATE_LEAD_S = 5.0
TEMPLATE_TAIL_S = 10.0
SCORE_START_S = 120.0

# Search around each method's lowest-candidate-rate KKN setting.
A_STA_VALUES_S = (0.5, 1.0, 1.5)
B_STA_VALUES_S = (1.5, 2.0, 2.5)
C_STA_VALUES_S = (1.5, 2.0, 2.5)

LTA_VALUES_S = (45.0, 60.0, 75.0)
ON_SCALE_VALUES = (0.85, 1.0, 1.15)
OFF_FRACTION = 0.35

OUTPUT_DIR = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_all_methods_local_grid"
)

# ---------- End editable configuration ----------


sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import candidate_detector as detector


C_BANDS = ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0))


def read_rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"No rows to write to {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_shortlist_row(method, rank):
    for row in read_rows(SHORTLIST_CSV):
        if (
            row["method"] == method
            and int(row["rank_by_synthetic_noise_rate"]) == rank
        ):
            return row
    raise ValueError(f"Shortlist row not found: method={method}, rank={rank}")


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
        channel_arrays = []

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
            channel_arrays.append(values)

        if len({len(values) for values in channel_arrays}) != 1:
            raise ValueError(f"{recording_id}: channel lengths differ")

        arrival_s = float(event["arrival_s"])
        end_s = float(event["end_s"])
        waveform_duration_s = len(channel_arrays[0]) / SAMPLE_RATE_HZ

        if not (0 <= arrival_s < end_s <= waveform_duration_s):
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
                "arrays": np.column_stack(channel_arrays),
                "arrival_s": arrival_s,
                "end_s": end_s,
            }
        )

    if len(templates) != 24:
        raise ValueError(f"Expected 24 templates, found {len(templates)}")

    return templates


def build_schedule(templates, day_samples, fs):
    ordered_templates = list(templates)
    random.Random(RANDOM_SEED).shuffle(ordered_templates)

    schedule = []
    for slot, template in enumerate(ordered_templates):
        arrival_s = FIRST_ARRIVAL_S + slot * ARRIVAL_SPACING_S
        arrival_sample = round(arrival_s * fs)

        if arrival_sample >= day_samples:
            raise ValueError("Injection schedule extends beyond the day")

        schedule.append(
            {
                "template": template,
                "arrival_s": arrival_s,
                "arrival_sample": arrival_sample,
            }
        )

    return schedule


def rms_three_component(values):
    return float(np.sqrt(np.mean(np.sum(values ** 2, axis=1))))


def make_injected_day(background, schedule, target_snr_db, fs):
    low, high = SNR_BAND_HZ
    filtered_background = detector.filter_recording(
        background, low, high, fs
    )
    injected = background.copy()
    trial_rows = []

    for trial_number, item in enumerate(schedule, start=1):
        template = item["template"]
        values = template["arrays"]
        arrival_s = template["arrival_s"]
        end_s = template["end_s"]
        arrival_sample = item["arrival_sample"]

        source_arrival = round(arrival_s * fs)
        source_end = round(end_s * fs)
        source_first = max(
            0,
            source_arrival - round(TEMPLATE_LEAD_S * fs),
        )
        source_last = min(
            len(values),
            source_end + round(TEMPLATE_TAIL_S * fs),
        )
        source_segment = values[source_first:source_last]

        lead_samples = source_arrival - source_first
        target_first = arrival_sample - lead_samples
        target_last = target_first + len(source_segment)

        if target_first < 0 or target_last > len(background):
            raise ValueError(
                f"{template['recording_id']} does not fit in the day"
            )

        noise_first = arrival_sample - round(60.0 * fs)
        if noise_first < 0:
            raise ValueError("Not enough pre-event background for SNR")

        noise_rms = rms_three_component(
            filtered_background[noise_first:arrival_sample]
        )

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
        event_last = event_first + source_end - source_arrival
        signal_rms = rms_three_component(
            filtered_template[event_first:event_last]
        )

        if noise_rms <= 0 or signal_rms <= 0:
            raise ValueError(
                f"Cannot calculate SNR for {template['recording_id']}"
            )

        scale = (
            noise_rms
            * (10.0 ** (target_snr_db / 20.0))
            / signal_rms
        )
        injected[target_first:target_last] += scale * source_segment

        trial_rows.append(
            {
                "trial": trial_number,
                "recording_id": template["recording_id"],
                "event_type": template["event_type"],
                "target_snr_db": target_snr_db,
                "arrival_s": item["arrival_s"],
                "event_duration_s": end_s - arrival_s,
                "scale_factor": scale,
                "template_event_rms_m_s": signal_rms,
                "local_background_rms_m_s": noise_rms,
            }
        )

    return injected, trial_rows


def make_local_settings():
    anchors = {
        "A": load_shortlist_row("A", 3),
        "B": load_shortlist_row("B", 1),
        "C": load_shortlist_row("C", 1),
    }
    sta_values_by_method = {
        "A": A_STA_VALUES_S,
        "B": B_STA_VALUES_S,
        "C": C_STA_VALUES_S,
    }

    settings = []
    for method in ("A", "B", "C"):
        anchor = anchors[method]
        anchor_sta = float(anchor["sta_s"])
        anchor_lta = float(anchor["lta_s"])
        anchor_on = float(anchor["on"])
        on_scales = ON_SCALE_VALUES

        for sta_s, lta_s, on_scale in itertools.product(
            sta_values_by_method[method],
            LTA_VALUES_S,
            on_scales,
        ):
            on = anchor_on * on_scale
            off = 1.0 + OFF_FRACTION * (on - 1.0)

            is_anchor = (
                abs(sta_s - anchor_sta) < 1e-9
                and abs(lta_s - anchor_lta) < 1e-9
                and abs(on_scale - 1.0) < 1e-9
            )

            settings.append(
                {
                    "setting_id": (
                        f"{method}_sta{sta_s:g}_lta{lta_s:g}"
                        f"_on{on:.3f}"
                    ),
                    "method": method,
                    "sta_s": sta_s,
                    "lta_s": lta_s,
                    "low_hz": float(anchor["low_hz"]),
                    "high_hz": float(anchor["high_hz"]),
                    "on": on,
                    "off": off,
                    "merge_gap_s": float(anchor["merge_gap_s"]),
                    "anchor": f"{method} shortlist rank "
                              f"{3 if method == 'A' else 1}",
                    "is_anchor": is_anchor,
                }
            )

    return settings

def detect_for_setting(data, prepared, setting, noise_power):
    method = setting["method"]
    fs = prepared.sampling_rate_hz
    low = float(setting["low_hz"])
    high = float(setting["high_hz"])

    config = detector.DetectorConfig(
        fs=fs,
        sta_s=float(setting["sta_s"]),
        lta_s=float(setting["lta_s"]),
        low_hz=low,
        high_hz=high,
        merge_gap_s=float(setting["merge_gap_s"]),
        bands=C_BANDS if method == "C" else (),
    )

    filtered = detector.filter_recording(data, low, high, fs)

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
        band_ratios = []
        for band_low, band_high in C_BANDS:
            band_data = detector.filter_recording(
                data, band_low, band_high, fs
            )
            energy = detector.calculate_energy(band_data)
            band_ratios.append(
                detector.calculate_sta_lta(energy, config)
            )
        ratio = np.max(np.stack(band_ratios), axis=0)

    else:
        raise ValueError(f"Unexpected method {method}")

    intervals = detector.find_triggers(
        ratio,
        float(setting["on"]),
        float(setting["off"]),
    )
    intervals = detector.merge_triggers(intervals, config)

    first_scored_sample = round(SCORE_START_S * fs)
    intervals = [
        (start, end)
        for start, end in intervals
        if start >= first_scored_sample
    ]

    return detector.make_catalogue(
        intervals,
        filtered,
        prepared.start_utc.datetime,
        method,
        config,
    )


def candidate_hits_trial(candidates, trial, day_start):
    event_start = day_start + trial["arrival_s"] - 5.0
    event_end = (
        day_start
        + trial["arrival_s"]
        + trial["event_duration_s"]
        + 20.0
    )

    hits = []
    for candidate in candidates:
        candidate_start = UTCDateTime(candidate["start_utc"])
        candidate_end = UTCDateTime(candidate["end_utc"])
        if candidate_start <= event_end and candidate_end >= event_start:
            hits.append(candidate)

    return hits


def write_plot(summary_rows, settings, plot_path):
    aggregate = []

    for setting in settings:
        rows = [
            row
            for row in summary_rows
            if row["setting_id"] == setting["setting_id"]
        ]
        if not rows:
            continue

        total_trials = sum(int(row["trial_count"]) for row in rows)
        total_new_hits = sum(bool(row["new_hit"]) for row in rows)

        baseline_count = int(rows[0]["baseline_candidate_count"])
        exposure_h = float(rows[0]["scored_hours"])

        aggregate.append(
            {
                **setting,
                "candidate_rate": baseline_count / exposure_h,
                "new_hit_rate": (
                    100.0 * total_new_hits / total_trials
                    if total_trials > 0
                    else 0.0
                ),
            }
        )

    if not aggregate:
        raise ValueError("No setting results available to plot")

    fig, axis = plt.subplots(figsize=(11, 7))
    markers = {"A": "o", "B": "s", "C": "^"}

    for method in ("A", "B", "C"):
        method_rows = [
            row for row in aggregate if row["method"] == method
        ]
        if not method_rows:
            continue

        points = axis.scatter(
            [row["candidate_rate"] for row in method_rows],
            [row["new_hit_rate"] for row in method_rows],
            marker=markers[method],
            s=45,
            alpha=0.75,
            label=f"Method {method} local settings",
        )
        method_color = points.get_facecolors()[0]

        anchors = [
            row for row in method_rows if bool(row["is_anchor"])
        ]
        if anchors:
            axis.scatter(
                [row["candidate_rate"] for row in anchors],
                [row["new_hit_rate"] for row in anchors],
                marker="*",
                s=240,
                color=method_color,
                edgecolors="black",
                linewidths=0.8,
                label=f"Method {method} anchor",
                zorder=5,
            )

            for row in anchors:
                axis.annotate(
                    f"{method} anchor",
                    (row["candidate_rate"], row["new_hit_rate"]),
                    xytext=(7, 7),
                    textcoords="offset points",
                    fontsize=9,
                )

    axis.set_xlabel("Baseline candidate starts per hour")
    axis.set_ylabel("New injection hits across all trials (%)")
    axis.set_title(
        "Paired KKN injection comparison: candidate rate and recovery"
    )
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Run the paired local KKN injection grid")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--max-settings", type=int, default=None,
                        help="Optional smoke-run limit; default runs all 81 settings.")
    args = parser.parse_args()
    output_dir = args.output_dir
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this command from the stage_two folder")

    templates = load_templates()
    settings = make_local_settings()
    if args.max_settings is not None:
        if args.max_settings < 1:
            raise ValueError("--max-settings must be at least 1")
        settings = settings[:args.max_settings]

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

    schedule = build_schedule(
        templates,
        len(prepared.data),
        prepared.sampling_rate_hz,
    )

    snr_runs = {}
    trial_rows = []
    for snr_db in TARGET_SNR_DB:
        injected, trials = make_injected_day(
            prepared.data,
            schedule,
            snr_db,
            prepared.sampling_rate_hz,
        )
        snr_runs[snr_db] = injected
        trial_rows.extend(trials)

    scored_hours = (
        len(prepared.data) / prepared.sampling_rate_hz - SCORE_START_S
    ) / 3600.0

    summary_rows = []
    candidate_rows = []

    for setting in settings:
        config = detector.DetectorConfig(
            fs=prepared.sampling_rate_hz,
            sta_s=float(setting["sta_s"]),
            lta_s=float(setting["lta_s"]),
            low_hz=float(setting["low_hz"]),
            high_hz=float(setting["high_hz"]),
            merge_gap_s=float(setting["merge_gap_s"]),
            bands=C_BANDS if setting["method"] == "C" else (),
        )

        reference = prepared.data[
            round(20 * prepared.sampling_rate_hz):
            round(120 * prepared.sampling_rate_hz)
        ]
        noise_power = detector.estimate_noise_power(reference, config)

        baseline_candidates = detect_for_setting(
            prepared.data, prepared, setting, noise_power
        )

        for candidate in baseline_candidates:
            candidate_rows.append(
                {
                    "setting_id": setting["setting_id"],
                    "method": setting["method"],
                    "run": "baseline",
                    **candidate,
                }
            )

        for snr_db in TARGET_SNR_DB:
            injected_candidates = detect_for_setting(
                snr_runs[snr_db],
                prepared,
                setting,
                noise_power,
            )

            for candidate in injected_candidates:
                candidate_rows.append(
                    {
                        "setting_id": setting["setting_id"],
                        "method": setting["method"],
                        "run": f"snr_{snr_db:g}_db",
                        **candidate,
                    }
                )

            for trial in (
                row for row in trial_rows
                if float(row["target_snr_db"]) == snr_db
            ):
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
                        "setting_id": setting["setting_id"],
                        "method": setting["method"],
                        "anchor": setting["anchor"],
                        "is_anchor": setting["is_anchor"],
                        "sta_s": setting["sta_s"],
                        "lta_s": setting["lta_s"],
                        "low_hz": setting["low_hz"],
                        "high_hz": setting["high_hz"],
                        "on": setting["on"],
                        "off": setting["off"],
                        "merge_gap_s": setting["merge_gap_s"],
                        "event_type": trial["event_type"],
                        "target_snr_db": snr_db,
                        "trial_count": 1,
                        "baseline_hit": bool(baseline_hits),
                        "injected_hit": bool(injected_hits),
                        "new_hit": (
                            bool(injected_hits) and not bool(baseline_hits)
                        ),
                        "baseline_candidate_count": len(baseline_candidates),
                        "injected_candidate_count": len(injected_candidates),
                        "scored_hours": scored_hours,
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=False)

    settings_path = output_dir / "settings.csv"
    summary_path = output_dir / "paired_summary_by_trial.csv"
    candidates_path = output_dir / "candidate_catalogues.csv"
    trials_path = output_dir / "injection_trials.csv"
    plot_path = output_dir / "local_grid_tradeoff.png"

    settings_rows = [
        {key: value for key, value in setting.items()}
        for setting in settings
    ]
    write_rows(settings_path, settings_rows)
    write_rows(summary_path, summary_rows)
    write_rows(candidates_path, candidate_rows)
    write_rows(trials_path, trial_rows)
    write_plot(summary_rows, settings, plot_path)

    print("Paired local injection grid PASS")
    print(f"day_start_utc={DAY_START_UTC}")
    print(f"padding_s={PADDING_S:g}")
    print(f"template_count={len(templates)}")
    print(f"target_snr_db={TARGET_SNR_DB}")
    print(f"local_C_settings={len(settings) - 1}")
    print("comparison_settings=B rank 1")
    print(f"output_dir={output_dir}")
    print(f"settings_csv={settings_path}")
    print(f"summary_csv={summary_path}")
    print(f"trial_csv={trials_path}")
    print(f"candidate_csv={candidates_path}")
    print(f"tradeoff_plot={plot_path}")

    print("\nOverall new-hit rate and baseline candidate rate:")
    for setting in settings:
        rows = [
            row for row in summary_rows
            if row["setting_id"] == setting["setting_id"]
        ]
        new_hits = sum(bool(row["new_hit"]) for row in rows)
        injected_hits = sum(bool(row["injected_hit"]) for row in rows)
        baseline_count = int(rows[0]["baseline_candidate_count"])

        print(
            f"{setting['setting_id']}: "
            f"injected_window_hits={injected_hits}/{len(rows)}, "
            f"new_hits={new_hits}/{len(rows)}, "
            f"baseline_candidates_per_hour="
            f"{baseline_count / scored_hours:.3f}"
        )


if __name__ == "__main__":
    main()