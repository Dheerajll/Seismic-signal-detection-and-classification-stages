from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


CHANNELS = ("BHZ", "BHN", "BHE")
ENVELOPE_SECONDS = 10.0

EVENT_COLORS = {
    "earthquake": "tab:purple",
    "slope_collapse": "tab:red",
}
METHOD_COLORS = {
    "A": "tab:blue",
    "B": "tab:orange",
    "C": "tab:green",
}

# Best new-hit / lower-candidate settings from the previous paired grid.
SETTINGS = {
    "A": {
        "sta_s": 1.5,
        "lta_s": 60.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "off": 1.6965,
        "merge_gap_s": 20.0,
    },
    "B": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "off": 1.5355,
        "merge_gap_s": 20.0,
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 4.485,
        "off": 2.21975,
        "merge_gap_s": 20.0,
    },
}


def make_envelope(data, sample_rate_hz, bin_seconds):
    """Make min/max display envelopes without changing detector input data."""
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
    """Return full added-template and labeled-event windows in seconds."""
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
        target_last = target_first + source_last - source_first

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


def make_detector_setting(method):
    row = dict(SETTINGS[method])
    row["method"] = method
    row["setting_id"] = f"visual_review_{method}"
    row["bands"] = injection.C_BANDS if method == "C" else ()
    return row


def run_candidates(data, prepared, reference):
    """Run A, B, and C with the fixed settings above."""
    result = {}

    for method in ("A", "B", "C"):
        setting = make_detector_setting(method)

        config = injection.detector.DetectorConfig(
            fs=prepared.sampling_rate_hz,
            sta_s=setting["sta_s"],
            lta_s=setting["lta_s"],
            low_hz=setting["low_hz"],
            high_hz=setting["high_hz"],
            merge_gap_s=setting["merge_gap_s"],
            bands=injection.C_BANDS if method == "C" else (),
        )

        # Match the paired-grid method B reference: the original KKN day,
        # from 20 to 120 seconds after midnight.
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

    return result


def candidate_hours(candidate, day_start_utc):
    start = (UTCDateTime(candidate["start_utc"]) - day_start_utc) / 3600.0
    end = (UTCDateTime(candidate["end_utc"]) - day_start_utc) / 3600.0
    return start, end


def plot_comparison(
    background,
    injected_data,
    injected_candidates,
    baseline_candidates,
    injected_title,
    windows,
    prepared,
):
    sample_rate_hz = prepared.sampling_rate_hz
    day_start_utc = UTCDateTime(injection.DAY_START_UTC)

    fig, axes = plt.subplots(
        nrows=6,
        ncols=2,
        figsize=(18, 13),
        sharex=True,
        constrained_layout=True,
    )

    columns = [
        ("Original KKN day", background, baseline_candidates),
        (injected_title, injected_data, injected_candidates),
    ]

    for column, (title, data, candidates_by_method) in enumerate(columns):
        hours, minimum, maximum = make_envelope(
            data,
            sample_rate_hz,
            ENVELOPE_SECONDS,
        )

        for component, channel in enumerate(CHANNELS):
            ax = axes[component, column]
            ax.fill_between(
                hours,
                minimum[:, component],
                maximum[:, component],
                color="0.35" if column == 0 else "tab:blue",
                linewidth=0,
                alpha=0.72,
            )

            if column == 1:
                for window in windows:
                    color = EVENT_COLORS[window["event_type"]]

                    # Faint band: entire template segment added.
                    ax.axvspan(
                        window["added_start_s"] / 3600.0,
                        window["added_end_s"] / 3600.0,
                        color=color,
                        alpha=0.10,
                        linewidth=0,
                    )

                    # Stronger band: labeled event duration.
                    ax.axvspan(
                        window["event_start_s"] / 3600.0,
                        window["event_end_s"] / 3600.0,
                        color=color,
                        alpha=0.28,
                        linewidth=0,
                    )

            if column == 0:
                ax.set_ylabel(f"{channel}\nvelocity (m/s)")
            if component == 0:
                ax.set_title(title)

            ax.set_xlim(0, 24)
            ax.grid(True, alpha=0.22)

        # Candidate lanes share the waveform time axis.
        for method_index, method in enumerate(("A", "B", "C")):
            ax = axes[3 + method_index, column]
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_ylabel(f"Method {method}", rotation=0, labelpad=35)
            ax.grid(axis="x", alpha=0.22)

            for candidate in candidates_by_method[method]:
                start_h, end_h = candidate_hours(candidate, day_start_utc)
                start_h = max(0.0, start_h)
                end_h = min(24.0, end_h)
                if end_h <= start_h:
                    continue

                ax.broken_barh(
                    [(start_h, end_h - start_h)],
                    (0.2, 0.6),
                    facecolors=METHOD_COLORS[method],
                    edgecolors="none",
                    alpha=0.80,
                )

            if method_index == 2:
                ax.set_xlabel("Hours from start of UTC day")

            ax.set_xlim(0, 24)

    legend_items = [
        Patch(
            facecolor="tab:purple",
            alpha=0.28,
            label="Earthquake labeled duration",
        ),
        Patch(
            facecolor="tab:red",
            alpha=0.28,
            label="Slope-collapse labeled duration",
        ),
        Patch(
            facecolor=METHOD_COLORS["A"],
            label="A candidate interval",
        ),
        Patch(
            facecolor=METHOD_COLORS["B"],
            label="B candidate interval",
        ),
        Patch(
            facecolor=METHOD_COLORS["C"],
            label="C candidate interval",
        ),
    ]

    fig.legend(handles=legend_items, loc="upper center", ncol=5)
    fig.suptitle(
        "KKN 2021-01-12: waveform and detector candidates — "
        f"{injected_title}",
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

    reference = background[
        round(20 * sample_rate_hz):
        round(120 * sample_rate_hz)
    ]

    baseline_candidates = run_candidates(
        background,
        prepared,
        reference,
    )

    for snr_db in injection.TARGET_SNR_DB:
        injected_data, _trial_rows = injection.make_injected_day(
            background=background,
            schedule=schedule,
            target_snr_db=snr_db,
            fs=sample_rate_hz,
        )

        injected_candidates = run_candidates(
            injected_data,
            prepared,
            reference,
        )

        for method in ("A", "B", "C"):
            print(
                f"SNR={snr_db:g} dB, Method {method}: "
                f"original={len(baseline_candidates[method])} candidates, "
                f"injected={len(injected_candidates[method])} candidates"
            )

        plot_comparison(
            background=background,
            injected_data=injected_data,
            baseline_candidates=baseline_candidates,
            injected_candidates=injected_candidates,
            injected_title=f"Injected at {snr_db:g} dB",
            windows=windows,
            prepared=prepared,
        )

    # Show the four figures; no plot files are written.
    plt.show()


if __name__ == "__main__":
    main()