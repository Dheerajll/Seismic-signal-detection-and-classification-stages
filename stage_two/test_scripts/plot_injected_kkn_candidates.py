import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS = STAGE_TWO / "scripts"
RUN_DIR = (
    STAGE_TWO / "outputs/detector_tests/injection_recovery"
    / "20210112_lta_update_comparison_v1"
)
sys.path.insert(0, str(SCRIPTS))

import candidate_detector as detector
import recording_preparation as prep
import run_paired_local_injection_grid as grid


SELECTED_IDS = {"EQ11", "EQ05", "SC01"}
METHODS = ("A", "B", "C")
POLICIES = ("rolling", "frozen", "partial_bleed")
SNRS_DB = (0.0, 6.0)
POLICY_COLORS = {
    "rolling": "tab:blue",
    "frozen": "tab:red",
    "partial_bleed": "tab:green",
}


def read_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    candidates_csv = RUN_DIR / "candidate_catalogues.csv"
    summary_csv = RUN_DIR / "event_summary.csv"
    settings_csv = RUN_DIR / "settings.csv"

    candidate_rows = read_rows(candidates_csv)
    summary_rows = read_rows(summary_csv)
    settings_rows = read_rows(settings_csv)

    # Rebuild the same three-template schedule used for the comparison run.
    templates = [
        t for t in grid.load_templates()
        if t["recording_id"] in SELECTED_IDS
    ]
    if {t["recording_id"] for t in templates} != SELECTED_IDS:
        raise ValueError("Expected EQ11, EQ05, and SC01 templates")

    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    prepared = prep.prepare_recording(
        day_start_utc=grid.DAY_START_UTC,
        inventory=inventory,
        blocks=prep.load_blocks(),
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=grid.PADDING_S,
    )
    fs = prepared.sampling_rate_hz
    if abs(fs - grid.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(f"Expected 50 Hz; got {fs}")

    schedule = grid.build_schedule(templates, len(prepared.data), fs)
    settings = {
        (r["method"], r["policy"]): r for r in settings_rows
    }

    # One waveform panel plus one interval row per method/policy, for each SNR.
    fig, axes = plt.subplots(
        1 + len(METHODS) * len(POLICIES),
        len(SNRS_DB),
        figsize=(17, 15),
        sharex="col",
        gridspec_kw={"height_ratios": [1.7] + [1.0] * 9},
    )

    day_start = prepared.start_utc

    for col, snr_db in enumerate(SNRS_DB):
        injected, _ = grid.make_injected_day(
            prepared.data, schedule, snr_db, fs
        )

        # Display the vertical component in the detector's 0.5–4 Hz band.
        # Decimate to about 10 samples/s for a full-day overview.
        filtered_bhz = detector.filter_recording(
            injected, 0.5, 4.0, fs
        )[:, 0]
        step = max(1, round(fs / 10.0))
        sample_indices = np.arange(0, len(filtered_bhz), step)
        time_hours = sample_indices / fs / 3600.0
        axes[0, col].plot(
            time_hours,
            filtered_bhz[::step],
            color="black",
            linewidth=0.35,
        )
        axes[0, col].set_title(f"Injected KKN day — {snr_db:g} dB")
        axes[0, col].set_ylabel("BHZ filtered\nvelocity")

        # Use one copy of each event row; the event times are shared by methods.
        events = {}
        for row in summary_rows:
            if (
                float(row["target_snr_db"]) == snr_db
                and row["method"] == "A"
                and row["policy"] == "rolling"
            ):
                events[row["recording_id"]] = row

        for event in events.values():
            start_h = float(event["arrival_s"]) / 3600.0
            end_h = (
                float(event["arrival_s"])
                + float(event["event_duration_s"])
            ) / 3600.0
            for ax in axes[:, col]:
                ax.axvspan(start_h, end_h, color="gold", alpha=0.15)
                ax.axvline(start_h, color="darkgoldenrod",
                           linestyle="--", linewidth=0.8)
                ax.axvline(end_h, color="darkgoldenrod",
                           linestyle=":", linewidth=0.8)

        row_index = 1
        run_name = f"snr_{snr_db:g}_db"

        for method in METHODS:
            for policy in POLICIES:
                axis = axes[row_index, col]
                setting = settings[(method, policy)]

                selected = [
                    c for c in candidate_rows
                    if c["method"] == method
                    and c["policy"] == policy
                    and c["run"] == run_name
                ]

                for candidate in selected:
                    start_h = (
                        UTCDateTime(candidate["start_utc"]) - day_start
                    ) / 3600.0
                    end_h = (
                        UTCDateTime(candidate["end_utc"]) - day_start
                    ) / 3600.0
                    axis.barh(
                        0,
                        end_h - start_h,
                        left=start_h,
                        height=0.55,
                        color=POLICY_COLORS[policy],
                        edgecolor="black",
                        linewidth=0.25,
                    )
                    axis.plot(
                        [start_h, end_h], [0, 0],
                        linestyle="none",
                        marker="|",
                        markersize=10,
                        color="black",
                    )

                axis.set_yticks([])
                axis.set_ylabel(
                    f"{method} · {policy}\n"
                    f"STA {float(setting['sta_s']):g}s / "
                    f"LTA {float(setting['lta_s']):g}s",
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=55,
                    fontsize=8,
                )
                axis.grid(axis="x", alpha=0.2)
                row_index += 1

        for axis in axes[:, col]:
            axis.set_xlim(0, len(prepared.data) / fs / 3600.0)
            axis.set_xticks(np.arange(0, 25, 2))

    for axis in axes[-1, :]:
        axis.set_xlabel("Hours from prepared recording start (UTC)")

    legend = [
        Line2D([0], [0], color=POLICY_COLORS[p], lw=5, label=p)
        for p in POLICIES
    ]
    legend += [
        Line2D([0], [0], color="darkgoldenrod", linestyle="--",
               label="injected event start"),
        Line2D([0], [0], color="darkgoldenrod", linestyle=":",
               label="injected event end"),
    ]
    fig.legend(handles=legend, loc="upper center", ncol=5)
    fig.suptitle(
        "KKN injected-day waveform and detector candidate intervals",
        y=0.985,
    )
    fig.tight_layout(rect=(0.08, 0.02, 1, 0.96))
    plt.show()


if __name__ == "__main__":
    main()