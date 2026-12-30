from datetime import datetime, timezone
from pathlib import Path
import csv
import gc
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from obspy import UTCDateTime


STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import recording_preparation as prep
import test_paired_local_injection_grid as injection


SNR_VALUES_DB = (0.0, 6.0)
MERGE_GAP_S = 30.0
PLOT_PADDING_S = 120.0
PLOT_DECIMATION = 5
EVENTS_PER_PAGE = 12

# Highest observed duration coverage among settings retaining
# each method's maximum new-hit count.
SETTINGS = {
    "A": {
        "sta_s": 1.5,
        "lta_s": 60.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.990,
        "off": 0.48859,
    },
    "B": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 2.530,
        "off": 0.66334,
    },
    "C": {
        "sta_s": 2.5,
        "lta_s": 45.0,
        "low_hz": 0.5,
        "high_hz": 4.0,
        "on": 4.485,
        "off": 0.63929,
    },
}

METHOD_COLORS = {
    "A": "tab:orange",
    "B": "tab:purple",
    "C": "tab:green",
}

OUTPUT_ROOT = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_selected_settings_event_review"
)


def make_setting(method):
    setting = dict(SETTINGS[method])
    setting.update({
        "method": method,
        "merge_gap_s": MERGE_GAP_S,
    })
    return setting


def run_candidates(data, prepared, reference, method):
    setting = make_setting(method)
    config = injection.detector.DetectorConfig(
        fs=prepared.sampling_rate_hz,
        sta_s=setting["sta_s"],
        lta_s=setting["lta_s"],
        low_hz=setting["low_hz"],
        high_hz=setting["high_hz"],
        merge_gap_s=MERGE_GAP_S,
        bands=injection.C_BANDS if method == "C" else (),
    )

    noise_power = injection.detector.estimate_noise_power(
        reference,
        config,
    )

    candidates = injection.detect_for_setting(
        data,
        prepared,
        setting,
        noise_power,
    )

    return candidates


def candidate_intersections(candidates, event_start, event_end):
    """Candidates overlapping the hit-scoring window."""
    search_start = event_start - 5.0
    search_end = event_end + 20.0
    matches = []

    for candidate in candidates:
        start = UTCDateTime(candidate["start_utc"])
        end = UTCDateTime(candidate["end_utc"])

        if start <= search_end and end >= search_start:
            matches.append(candidate)

    return sorted(matches, key=lambda row: UTCDateTime(row["start_utc"]))


def duration_coverage_pct(candidates, event_start, event_end):
    overlaps = []

    for candidate in candidates:
        start = max(
            event_start,
            UTCDateTime(candidate["start_utc"]),
        )
        end = min(
            event_end,
            UTCDateTime(candidate["end_utc"]),
        )
        if end > start:
            overlaps.append((start, end))

    if not overlaps:
        return 0.0

    overlaps.sort(key=lambda pair: pair[0])
    covered = 0.0
    current_start, current_end = overlaps[0]

    for start, end in overlaps[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            covered += current_end - current_start
            current_start, current_end = start, end

    covered += current_end - current_start
    return 100.0 * covered / (event_end - event_start)


def candidate_boundary_errors(matches, event_start, event_end):
    if not matches:
        return "", "", "", ""

    first = matches[0]
    candidate_start = UTCDateTime(first["start_utc"])
    candidate_end = UTCDateTime(first["end_utc"])

    return (
        first["start_utc"],
        first["end_utc"],
        candidate_start - event_start,
        candidate_end - event_end,
    )


def make_event_rows(method, snr_db, trials, baseline, injected, day_start):
    rows = []

    for trial in trials:
        event_start = day_start + float(trial["arrival_s"])
        event_end = event_start + float(trial["event_duration_s"])

        baseline_matches = candidate_intersections(
            baseline,
            event_start,
            event_end,
        )
        injected_matches = candidate_intersections(
            injected,
            event_start,
            event_end,
        )

        baseline_hit = bool(baseline_matches)
        injected_hit = bool(injected_matches)

        base_start, base_end, base_start_error, base_end_error = (
            candidate_boundary_errors(
                baseline_matches,
                event_start,
                event_end,
            )
        )
        inj_start, inj_end, inj_start_error, inj_end_error = (
            candidate_boundary_errors(
                injected_matches,
                event_start,
                event_end,
            )
        )

        rows.append({
            "method": method,
            "target_snr_db": snr_db,
            "on": SETTINGS[method]["on"],
            "off": SETTINGS[method]["off"],
            "trial": trial["trial"],
            "recording_id": trial["recording_id"],
            "event_type": trial["event_type"],
            "event_start_utc": event_start.isoformat(),
            "event_end_utc": event_end.isoformat(),
            "event_duration_s": trial["event_duration_s"],
            "baseline_hit": baseline_hit,
            "injected_hit": injected_hit,
            "new_hit_over_baseline": injected_hit and not baseline_hit,
            "baseline_candidates_in_hit_window": len(baseline_matches),
            "injected_candidates_in_hit_window": len(injected_matches),
            "baseline_first_candidate_start_utc": base_start,
            "baseline_first_candidate_end_utc": base_end,
            "baseline_start_error_s": base_start_error,
            "baseline_end_error_s": base_end_error,
            "injected_first_candidate_start_utc": inj_start,
            "injected_first_candidate_end_utc": inj_end,
            "injected_start_error_s": inj_start_error,
            "injected_end_error_s": inj_end_error,
            "baseline_duration_coverage_pct": duration_coverage_pct(
                baseline, event_start, event_end
            ),
            "injected_duration_coverage_pct": duration_coverage_pct(
                injected, event_start, event_end
            ),
        })

    return rows


def plot_candidate_boundaries(
    ax,
    candidates,
    event_start_s,
    plot_start_s,
    plot_end_s,
    color,
    alpha,
):
    for candidate in candidates:
        start_s = (
            UTCDateTime(candidate["start_utc"])
            - DAY_START
        )
        end_s = (
            UTCDateTime(candidate["end_utc"])
            - DAY_START
        )

        if end_s < plot_start_s or start_s > plot_end_s:
            continue

        clipped_start = max(start_s, plot_start_s)
        clipped_end = min(end_s, plot_end_s)

        ax.axvspan(
            (clipped_start - event_start_s) / 60.0,
            (clipped_end - event_start_s) / 60.0,
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=1,
        )
        ax.axvline(
            (start_s - event_start_s) / 60.0,
            color=color,
            linestyle=":",
            linewidth=0.65,
            alpha=0.8,
            zorder=4,
        )
        ax.axvline(
            (end_s - event_start_s) / 60.0,
            color=color,
            linestyle="--",
            linewidth=0.65,
            alpha=0.8,
            zorder=4,
        )


def plot_event_panel(
    ax,
    trial,
    background,
    injected_data,
    baseline_candidates,
    injected_candidates,
    fs,
    method,
    snr_db,
):
    event_start_s = float(trial["arrival_s"])
    event_duration_s = float(trial["event_duration_s"])
    event_end_s = event_start_s + event_duration_s

    plot_start_s = max(0.0, event_start_s - PLOT_PADDING_S)
    plot_end_s = min(
        len(background) / fs,
        event_end_s + PLOT_PADDING_S,
    )

    first = int(plot_start_s * fs)
    last = int(plot_end_s * fs)
    sample_indices = np.arange(first, last, PLOT_DECIMATION)
    x_minutes = (sample_indices / fs - event_start_s) / 60.0

    base_amp = np.sqrt(
        np.sum(background[sample_indices] ** 2, axis=1)
    )
    injected_amp = np.sqrt(
        np.sum(injected_data[sample_indices] ** 2, axis=1)
    )

    ax.plot(
        x_minutes,
        base_amp,
        color="0.45",
        linewidth=0.45,
        alpha=0.8,
        label="Baseline vector amplitude",
        zorder=2,
    )
    ax.plot(
        x_minutes,
        injected_amp,
        color=METHOD_COLORS[method],
        linewidth=0.55,
        alpha=0.9,
        label="Injected vector amplitude",
        zorder=3,
    )

    plot_candidate_boundaries(
        ax,
        baseline_candidates,
        event_start_s,
        plot_start_s,
        plot_end_s,
        color="tab:blue",
        alpha=0.08,
    )
    plot_candidate_boundaries(
        ax,
        injected_candidates,
        event_start_s,
        plot_start_s,
        plot_end_s,
        color=METHOD_COLORS[method],
        alpha=0.10,
    )

    # Labeled event interval: x=0 is the labeled event start.
    ax.axvspan(
        0.0,
        event_duration_s / 60.0,
        color="tab:green",
        alpha=0.10,
        linewidth=0,
        zorder=0,
    )
    ax.axvline(
        0.0,
        color="tab:cyan",
        linestyle="-",
        linewidth=0.9,
        zorder=5,
    )
    ax.axvline(
        event_duration_s / 60.0,
        color="tab:brown",
        linestyle="-.",
        linewidth=0.9,
        zorder=5,
    )

    baseline_matches = candidate_intersections(
        baseline_candidates,
        DAY_START + event_start_s,
        DAY_START + event_end_s,
    )
    injected_matches = candidate_intersections(
        injected_candidates,
        DAY_START + event_start_s,
        DAY_START + event_end_s,
    )

    baseline_coverage = duration_coverage_pct(
        baseline_candidates,
        DAY_START + event_start_s,
        DAY_START + event_end_s,
    )
    injected_coverage = duration_coverage_pct(
        injected_candidates,
        DAY_START + event_start_s,
        DAY_START + event_end_s,
    )

    ax.set_title(
        f"{trial['recording_id']} ({trial['event_type']}) | "
        f"base/inj candidates={len(baseline_matches)}/"
        f"{len(injected_matches)} | "
        f"coverage={baseline_coverage:.0f}%/"
        f"{injected_coverage:.0f}%",
        fontsize=8,
    )
    ax.set_xlim(
        (plot_start_s - event_start_s) / 60.0,
        (plot_end_s - event_start_s) / 60.0,
    )
    ax.grid(True, alpha=0.2)
    ax.tick_params(axis="both", labelsize=7)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this script from the stage_two folder")

    templates = injection.load_templates()
    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))
    prepared = prep.prepare_recording(
        day_start_utc=injection.DAY_START_UTC,
        inventory=inventory,
        blocks=prep.load_blocks(),
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=injection.PADDING_S,
    )

    fs = prepared.sampling_rate_hz
    if abs(fs - injection.SAMPLE_RATE_HZ) > 1e-6:
        raise ValueError(f"Expected 50 Hz, got {fs} Hz")

    global DAY_START
    DAY_START = UTCDateTime(injection.DAY_START_UTC)

    reference = prepared.data[
        round(20 * fs):round(120 * fs)
    ]

    baseline_by_method = {
        method: run_candidates(
            prepared.data,
            prepared,
            reference,
            method,
        )
        for method in ("A", "B", "C")
    }

    event_rows = []
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = OUTPUT_ROOT / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    pdf_path = output_dir / "selected_settings_event_windows.pdf"

    with PdfPages(pdf_path) as pdf:
        for snr_db in SNR_VALUES_DB:
            injected_data, trials = injection.make_injected_day(
                background=prepared.data,
                schedule=injection.build_schedule(
                    templates,
                    len(prepared.data),
                    fs,
                ),
                target_snr_db=snr_db,
                fs=fs,
            )

            for method in ("A", "B", "C"):
                injected_candidates = run_candidates(
                    injected_data,
                    prepared,
                    reference,
                    method,
                )

                event_rows = make_event_rows(
                    method,
                    snr_db,
                    trials,
                    baseline_by_method[method],
                    injected_candidates,
                    DAY_START,
                )
                event_rows.sort(key=lambda row: int(row["trial"]))
                event_rows = [
                    row
                    for row in event_rows
                    if row["target_snr_db"] == snr_db
                ]
                event_rows_all = event_rows

                # Keep the event-level table rows from this method/SNR.
                event_rows_output = event_rows_all
                event_rows.extend([])

                # Plot 12 trials per page, two pages per method/SNR.
                for page_start in range(0, len(trials), EVENTS_PER_PAGE):
                    page_trials = trials[
                        page_start:page_start + EVENTS_PER_PAGE
                    ]
                    fig, axes = plt.subplots(
                        nrows=4,
                        ncols=3,
                        figsize=(17, 12),
                        constrained_layout=True,
                    )
                    axes_flat = axes.flatten()

                    for panel, trial in zip(axes_flat, page_trials):
                        plot_event_panel(
                            panel,
                            trial,
                            prepared.data,
                            injected_data,
                            baseline_by_method[method],
                            injected_candidates,
                            fs,
                            method,
                            snr_db,
                        )

                    for panel in axes_flat[len(page_trials):]:
                        panel.set_visible(False)

                    legend_items = [
                        Line2D(
                            [0], [0],
                            color="0.45",
                            label="Baseline vector amplitude",
                        ),
                        Line2D(
                            [0], [0],
                            color=METHOD_COLORS[method],
                            label="Injected vector amplitude",
                        ),
                        Patch(
                            facecolor="tab:green",
                            alpha=0.2,
                            label="Labeled event duration",
                        ),
                        Line2D(
                            [0], [0],
                            color="tab:blue",
                            linestyle=":",
                            label="Baseline candidate start",
                        ),
                        Line2D(
                            [0], [0],
                            color="tab:blue",
                            linestyle="--",
                            label="Baseline candidate end",
                        ),
                        Line2D(
                            [0], [0],
                            color=METHOD_COLORS[method],
                            linestyle=":",
                            label="Injected candidate start",
                        ),
                        Line2D(
                            [0], [0],
                            color=METHOD_COLORS[method],
                            linestyle="--",
                            label="Injected candidate end",
                        ),
                    ]

                    fig.legend(
                        handles=legend_items,
                        loc="upper center",
                        ncol=4,
                        fontsize=8,
                    )
                    fig.suptitle(
                        f"Method {method}, SNR {snr_db:g} dB | "
                        f"ON={SETTINGS[method]['on']:.5f}, "
                        f"OFF={SETTINGS[method]['off']:.5f}, "
                        f"merge={MERGE_GAP_S:g} s",
                        fontsize=13,
                    )
                    pdf.savefig(fig)
                    plt.close(fig)

                del injected_candidates
                gc.collect()

            event_rows.extend(event_rows_output)
            del injected_data
            gc.collect()

    # Rebuild the event table cleanly from each SNR/method.
    # The rows are gathered in a separate deterministic pass.
    event_rows = []
    for snr_db in SNR_VALUES_DB:
        injected_data, trials = injection.make_injected_day(
            background=prepared.data,
            schedule=injection.build_schedule(
                templates,
                len(prepared.data),
                fs,
            ),
            target_snr_db=snr_db,
            fs=fs,
        )

        for method in ("A", "B", "C"):
            injected_candidates = run_candidates(
                injected_data,
                prepared,
                reference,
                method,
            )
            event_rows.extend(
                make_event_rows(
                    method,
                    snr_db,
                    trials,
                    baseline_by_method[method],
                    injected_candidates,
                    DAY_START,
                )
            )

        del injected_data
        gc.collect()

    csv_path = output_dir / "selected_settings_event_metrics.csv"
    write_csv(csv_path, event_rows)

    print(f"event_metrics_csv={csv_path}")
    print(f"event_window_pdf={pdf_path}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()