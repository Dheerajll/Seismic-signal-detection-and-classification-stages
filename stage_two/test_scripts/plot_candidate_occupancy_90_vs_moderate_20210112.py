from datetime import datetime, timezone
from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import test_paired_local_injection_grid as injection


INPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_off_target90_probe"
)

# Leave as None to use the latest candidate_catalogue.csv under INPUT_ROOT.
CATALOGUE_CSV = None

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_candidate_occupancy_review"
)

SAMPLE_RATE_HZ = injection.SAMPLE_RATE_HZ
DAY_START = UTCDateTime(injection.DAY_START_UTC)
DAY_HOURS = 24.0

METHODS = {
    "A": {
        "moderate_off": 0.29315,
        "near_90_off": 0.05863,
    },
    "B": {
        "moderate_off": 0.30955,
        "near_90_off": 0.06191,
    },
    "C": {
        "moderate_off": 0.38357,
        "near_90_off": 0.076714,
    },
}

EVENT_COLORS = {
    "earthquake": "tab:purple",
    "slope_collapse": "tab:red",
}

CANDIDATE_COLORS = {
    "A": "tab:orange",
    "B": "tab:purple",
    "C": "tab:green",
}

INJECTION_START_COLOR = "tab:cyan"
INJECTION_END_COLOR = "tab:brown"


def latest_catalogue_path():
    if CATALOGUE_CSV is not None:
        path = Path(CATALOGUE_CSV)
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    paths = sorted(INPUT_ROOT.glob("*/candidate_catalogue.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No candidate_catalogue.csv found under {INPUT_ROOT}"
        )
    return paths[-1]


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def build_injection_windows():
    """Recreate the same fixed template schedule used for the run."""
    templates = injection.load_templates()
    day_samples = round(24 * 60 * 60 * SAMPLE_RATE_HZ)
    schedule = injection.build_schedule(
        templates,
        day_samples,
        SAMPLE_RATE_HZ,
    )

    windows = []
    for item in schedule:
        template = item["template"]
        start_s = item["arrival_sample"] / SAMPLE_RATE_HZ
        duration_s = template["end_s"] - template["arrival_s"]
        windows.append({
            "event_type": template["event_type"],
            "start_s": start_s,
            "end_s": start_s + duration_s,
        })

    return windows


def close_enough(value, target, tolerance=1e-7):
    return abs(float(value) - float(target)) <= tolerance


def candidate_intervals(rows, method, off, recording_type, snr_db=None):
    selected = []

    for row in rows:
        if row["method"] != method:
            continue
        if not close_enough(row["off"], off):
            continue
        if row["recording_type"] != recording_type:
            continue

        if recording_type == "baseline":
            if row["target_snr_db"] != "":
                continue
        else:
            if (
                row["target_snr_db"] == ""
                or not close_enough(row["target_snr_db"], snr_db)
            ):
                continue

        start = UTCDateTime(row["start_utc"])
        end = UTCDateTime(row["end_utc"])

        start_h = max(0.0, (start - DAY_START) / 3600.0)
        end_h = min(DAY_HOURS, (end - DAY_START) / 3600.0)

        if end_h > start_h:
            selected.append((start_h, end_h - start_h))

    return selected


def plot_method(method, rows, windows):
    settings = METHODS[method]
    columns = (
        ("Moderate OFF", settings["moderate_off"]),
        ("Near-90% OFF", settings["near_90_off"]),
    )
    row_specs = (
        ("Baseline", "baseline", None),
        ("Injected, 0 dB", "injected", 0.0),
        ("Injected, 6 dB", "injected", 6.0),
    )

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(16, 9),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    for row_index, (row_label, recording_type, snr_db) in enumerate(row_specs):
        for col_index, (setting_label, off) in enumerate(columns):
            ax = axes[row_index, col_index]

            intervals = candidate_intervals(
                rows,
                method,
                off,
                recording_type,
                snr_db,
            )

            total_candidate_hours = sum(width for _, width in intervals)

            # Show every candidate interval on one occupancy lane.
            if intervals:
                ax.broken_barh(
                    intervals,
                    (0.36, 0.28),
                    facecolors=CANDIDATE_COLORS[method],
                    edgecolors="none",
                    alpha=0.85,
                    zorder=3,
                )

            # Shade labeled injection durations and mark their boundaries.
            for window in windows:
                start_h = window["start_s"] / 3600.0
                end_h = window["end_s"] / 3600.0

                ax.axvspan(
                    start_h,
                    end_h,
                    color=EVENT_COLORS[window["event_type"]],
                    alpha=0.17,
                    linewidth=0,
                    zorder=1,
                )
                ax.axvline(
                    start_h,
                    color=INJECTION_START_COLOR,
                    linestyle=":",
                    linewidth=0.65,
                    alpha=0.75,
                    zorder=2,
                )
                ax.axvline(
                    end_h,
                    color=INJECTION_END_COLOR,
                    linestyle="-.",
                    linewidth=0.65,
                    alpha=0.75,
                    zorder=2,
                )

            ax.set_xlim(0, DAY_HOURS)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.set_xticks(range(0, 25, 2))
            ax.grid(axis="x", alpha=0.25, zorder=0)

            ax.set_title(
                f"{row_label} | {setting_label} "
                f"(OFF={off:g})\n"
                f"{len(intervals)} candidates; "
                f"sum of durations={total_candidate_hours:.2f} h"
            )

            if col_index == 0:
                ax.set_ylabel("Candidate intervals")

            if row_index == 2:
                ax.set_xlabel("Hours from 2021-01-12 00:00 UTC")

    legend = [
        Patch(
            facecolor=CANDIDATE_COLORS[method],
            alpha=0.85,
            label=f"Method {method} candidate interval",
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
    ]

    fig.legend(handles=legend, loc="upper center", ncol=3)
    fig.suptitle(
        f"Method {method}: candidate occupancy across the full UTC day",
        fontsize=15,
    )
    return fig


def main():
    catalogue_path = latest_catalogue_path()
    rows = read_rows(catalogue_path)
    windows = build_injection_windows()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    pdf_path = output_dir / "candidate_occupancy_comparison.pdf"

    with PdfPages(pdf_path) as pdf:
        for method in ("A", "B", "C"):
            fig = plot_method(method, rows, windows)
            png_path = output_dir / f"method_{method}_occupancy.png"
            fig.savefig(png_path, dpi=160)
            pdf.savefig(fig)
            plt.close(fig)
            print(f"plot={png_path}")

    print(f"source_catalogue={catalogue_path}")
    print(f"combined_pdf={pdf_path}")


if __name__ == "__main__":
    main()