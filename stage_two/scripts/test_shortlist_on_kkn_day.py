from pathlib import Path
import csv
import sys

import matplotlib.pyplot as plt
import numpy as np


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = STAGE_TWO / "scripts"

SHORTLIST_CSV = (
    STAGE_TWO
    / "outputs"
    / "detector_tests"
    / "synthetic_screening_top5_per_method.csv"
)

OUTPUT_DIR = STAGE_TWO / "outputs" / "detector_tests"
SCORE_START_S = 120.0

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


def read_shortlist(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Synthetic shortlist is empty")
    return rows


def run_one_setting(data, start_utc, row, fs):
    method = row["method"]
    low = float(row["low_hz"])
    high = float(row["high_hz"])

    bands = C_BANDS.get((low, high), ())
    config = detector.DetectorConfig(
        fs=fs,
        sta_s=float(row["sta_s"]),
        lta_s=float(row["lta_s"]),
        low_hz=low,
        high_hz=high,
        merge_gap_s=float(row["merge_gap_s"]),
        bands=bands,
    )

    # All methods use this filtered signal for catalogue amplitude and SNR.
    filtered = detector.filter_recording(data, low, high, fs)

    if method == "A":
        energy = detector.calculate_energy(filtered)
        ratio = detector.calculate_sta_lta(energy, config)

    elif method == "B":
        # Mirrors the synthetic screen's 20–120 second reference interval.
        first = round(20.0 * fs)
        last = round(120.0 * fs)
        reference = data[first:last]

        noise_power = detector.estimate_noise_power(reference, config)
        energy = np.mean(filtered ** 2 / noise_power, axis=1)
        ratio = detector.calculate_sta_lta(energy, config)

    elif method == "C":
        if not bands:
            raise ValueError(f"No subband mapping for {low}-{high} Hz")

        band_ratios = []
        for band_low, band_high in bands:
            band_filtered = detector.filter_recording(
                data,
                band_low,
                band_high,
                fs,
            )
            band_energy = detector.calculate_energy(band_filtered)
            band_ratios.append(
                detector.calculate_sta_lta(band_energy, config)
            )

        ratio = np.max(np.stack(band_ratios), axis=0)

    else:
        raise ValueError(f"Unexpected detector method: {method}")

    on = float(row["on"])
    off = float(row["off"])

    triggers = detector.find_triggers(ratio, on, off)
    merged = detector.merge_triggers(triggers, config)

    # Keep the same initial scoring exclusion used by the synthetic screen.
    score_start_sample = round(SCORE_START_S * fs)
    scored_intervals = [
        (start, end)
        for start, end in merged
        if start >= score_start_sample
    ]

    candidates = detector.make_catalogue(
        scored_intervals,
        filtered,
        start_utc.datetime,
        method,
        config,
    )

    return candidates


def main():
    if Path.cwd().resolve() != STAGE_TWO.resolve():
        raise RuntimeError("Run this command from the stage_two folder")

    shortlist = read_shortlist(SHORTLIST_CSV)
    blocks = prep.load_blocks()
    inventory = prep.read_inventory(str(prep.INVENTORY_FILE))

    prepared = prep.prepare_recording(
        day_start_utc=prep.DAY_START_UTC,
        inventory=inventory,
        blocks=blocks,
        data_dir=prep.DAILY_DATA_DIR,
        padding_s=480.0,
    )

    data = prepared.data
    fs = prepared.sampling_rate_hz
    scored_hours = (len(data) / fs - SCORE_START_S) / 3600.0
    if scored_hours <= 0:
        raise ValueError("Scored exposure is not positive")

    all_candidates = []
    summary_rows = []

    for row in shortlist:
        candidates = run_one_setting(
            data=data,
            start_utc=prepared.start_utc,
            row=row,
            fs=fs,
        )

        for candidate in candidates:
            all_candidates.append(
                {
                    "method": row["method"],
                    "shortlist_rank": row["rank_by_synthetic_noise_rate"],
                    "sta_s": row["sta_s"],
                    "lta_s": row["lta_s"],
                    "low_hz": row["low_hz"],
                    "high_hz": row["high_hz"],
                    "on": row["on"],
                    "off": row["off"],
                    "merge_gap_s": row["merge_gap_s"],
                    **candidate,
                }
            )

        summary_rows.append(
            {
                "day_start_utc": prepared.start_utc.isoformat(),
                "method": row["method"],
                "shortlist_rank": row["rank_by_synthetic_noise_rate"],
                "sta_s": row["sta_s"],
                "lta_s": row["lta_s"],
                "low_hz": row["low_hz"],
                "high_hz": row["high_hz"],
                "c_subbands_hz": row["c_subbands_hz"],
                "on": row["on"],
                "off": row["off"],
                "merge_gap_s": row["merge_gap_s"],
                "synthetic_noise_per_hour": row[
                    "synthetic_noise_per_hour"
                ],
                "synthetic_median_delay_s": row[
                    "synthetic_median_delay_s"
                ],
                "kkn_candidate_count": len(candidates),
                "kkn_candidate_starts_per_scored_hour": (
                    len(candidates) / scored_hours
                ),
                "scored_hours": scored_hours,
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    day_label = prepared.start_utc.strftime("%Y%m%d")

    summary_path = (
        OUTPUT_DIR / f"kkn_{day_label}_synthetic_shortlist_summary.csv"
    )
    candidates_path = (
        OUTPUT_DIR / f"kkn_{day_label}_synthetic_shortlist_candidates.csv"
    )
    plot_path = (
        OUTPUT_DIR / f"kkn_{day_label}_synthetic_shortlist_rates.png"
    )

    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    candidate_fields = list(all_candidates[0].keys()) if all_candidates else [
        "method",
        "shortlist_rank",
    ]
    with candidates_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        writer.writerows(all_candidates)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for axis, method in zip(axes, ("A", "B", "C")):
        method_rows = [
            row for row in summary_rows if row["method"] == method
        ]
        ranks = [int(row["shortlist_rank"]) for row in method_rows]
        rates = [
            float(row["kkn_candidate_starts_per_scored_hour"])
            for row in method_rows
        ]

        axis.bar(ranks, rates)
        axis.set_ylabel(f"Method {method}\ncandidates/hour")
        axis.set_xticks((1, 2, 3, 4, 5))
        axis.grid(True, axis="y", alpha=0.25)

    axes[-1].set_xlabel("Rank in synthetic shortlist")
    fig.suptitle(
        f"KKN candidate rates by synthetic-screened setting: "
        f"{prepared.start_utc.date} UTC"
    )
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)

    print("Synthetic shortlist KKN test PASS")
    print(f"day_start_utc={prepared.start_utc.isoformat()}")
    print(f"padding_s=480")
    print(f"scored_hours={scored_hours:.6f}")
    print("method_B_noise_reference=2021-01-12 first 20–120 seconds")
    print(f"summary_csv={summary_path}")
    print(f"candidate_csv={candidates_path}")
    print(f"rate_plot={plot_path}")

    print("\nKKN candidates by shortlisted setting:")
    for row in summary_rows:
        print(
            f"{row['method']} rank {row['shortlist_rank']}: "
            f"candidates={row['kkn_candidate_count']}, "
            f"starts/hour="
            f"{row['kkn_candidate_starts_per_scored_hour']:.4f}"
        )

    plt.show()


if __name__ == "__main__":
    main()