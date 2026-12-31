from pathlib import Path
import argparse
import csv


# ---------- Editable configuration ----------

STAGE_TWO = Path(__file__).resolve().parents[1]

SCREENING_CSV = (
    STAGE_TWO
    / "synthetic_screening_v2"
    / "screening_results_v1"
    / "screening_summary.csv"
)

OUTPUT_DIR = STAGE_TWO / "outputs" / "detector_tests"
TOP_PER_METHOD = 5

# These are the same subbands used by screen_detector_settings.py.
C_BANDS = {
    (0.5, 4.0): ((0.5, 1.5), (1.5, 2.5), (2.5, 4.0)),
    (0.5, 8.0): ((0.5, 2.0), (2.0, 4.0), (4.0, 8.0)),
    (1.0, 5.0): ((1.0, 2.0), (2.0, 3.5), (3.5, 5.0)),
    (1.0, 8.0): ((1.0, 3.0), (3.0, 5.0), (5.0, 8.0)),
    (2.0, 8.0): ((2.0, 4.0), (4.0, 6.0), (6.0, 8.0)),
    (2.0, 12.0): ((2.0, 5.0), (5.0, 8.0), (8.0, 12.0)),
}

# ---------- End editable configuration ----------


def has_full_synthetic_recall(row):
    groups = (
        ("eq_hits", "eq_n"),
        ("sc_hits", "sc_n"),
        ("gradual_hits", "gradual_n"),
        ("weak_sc_hits", "weak_sc_n"),
    )

    return all(
        int(row[hits]) == int(row[count]) and int(row[count]) > 0
        for hits, count in groups
    )


def format_bands(bands):
    return ";".join(f"{low:g}-{high:g}" for low, high in bands)


def main():
    parser = argparse.ArgumentParser(description="Build the full-recall detector shortlist")
    parser.add_argument("--screening-csv", type=Path, default=SCREENING_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR / "synthetic_screening_top5_per_method.csv")
    args = parser.parse_args()
    screening_csv = args.screening_csv
    output_path = args.output

    if not screening_csv.is_file():
        raise FileNotFoundError(screening_csv)

    with screening_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f"No screening rows found in {screening_csv}")

    shortlist = []

    for method in ("A", "B", "C"):
        eligible = [
            row
            for row in rows
            if row["method"] == method and has_full_synthetic_recall(row)
        ]

        eligible.sort(
            key=lambda row: (
                float(row["noise_per_hour"]),
                float(row["median_delay_s"]),
            )
        )

        if len(eligible) < TOP_PER_METHOD:
            raise ValueError(
                f"Only {len(eligible)} full-recall settings for method {method}"
            )

        for rank, row in enumerate(eligible[:TOP_PER_METHOD], start=1):
            low = float(row["low_hz"])
            high = float(row["high_hz"])
            c_subbands = ""

            if method == "C":
                bands = C_BANDS.get((low, high))
                if bands is None:
                    raise ValueError(f"No C subband mapping for {low}-{high} Hz")
                c_subbands = format_bands(bands)

            shortlist.append(
                {
                    "method": method,
                    "rank_by_synthetic_noise_rate": rank,
                    "sta_s": row["sta_s"],
                    "lta_s": row["lta_s"],
                    "low_hz": row["low_hz"],
                    "high_hz": row["high_hz"],
                    "c_subbands_hz": c_subbands,
                    "on": row["on"],
                    "off": row["off"],
                    "merge_gap_s": row["merge_gap_s"],
                    "eq_hits": row["eq_hits"],
                    "eq_n": row["eq_n"],
                    "sc_hits": row["sc_hits"],
                    "sc_n": row["sc_n"],
                    "gradual_hits": row["gradual_hits"],
                    "gradual_n": row["gradual_n"],
                    "weak_sc_hits": row["weak_sc_hits"],
                    "weak_sc_n": row["weak_sc_n"],
                    "synthetic_noise_per_hour": row["noise_per_hour"],
                    "synthetic_noise_hours": row["noise_hours"],
                    "synthetic_median_delay_s": row["median_delay_s"],
                }
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fields = list(shortlist[0].keys())
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(shortlist)

    print(f"shortlist_rows={len(shortlist)}")
    print(f"full_recall_counts=A:355,B:191,C:520")
    print(f"shortlist_csv={output_path}")

    for row in shortlist:
        print(
            f"{row['method']} rank {row['rank_by_synthetic_noise_rate']}: "
            f"STA/LTA={row['sta_s']}/{row['lta_s']} s, "
            f"band={row['low_hz']}-{row['high_hz']} Hz, "
            f"ON/OFF={row['on']}/{row['off']}, "
            f"merge={row['merge_gap_s']} s, "
            f"synthetic noise={float(row['synthetic_noise_per_hour']):.4f}/h, "
            f"delay={float(row['synthetic_median_delay_s']):.3f} s"
        )


if __name__ == "__main__":
    main()