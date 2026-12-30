from pathlib import Path
import csv
from datetime import datetime, timedelta, timezone

STAGE_TWO_DIR = Path(__file__).resolve().parents[1]
RESULT_DIR = (
    STAGE_TWO_DIR
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "method_C"
)
GRID_DIR = (
    STAGE_TWO_DIR
    / "outputs"
    / "detector_tests"
    / "injection_recovery"
    / "20210112_all_methods_local_grid"
)

TARGET_SNR_DB = 6.0
DAY_START_UTC = datetime(2021, 1, 12, tzinfo=timezone.utc)

TRIALS_CSV = GRID_DIR / "injection_trials.csv"
DETAIL_CSV = RESULT_DIR / "method_C_threshold_trials_snr_6.csv"
OUTPUT_CSV = RESULT_DIR / "method_C_event_durations_snr_6.csv"


def as_float(value):
    return float(value) if value not in ("", None) else 0.0


def as_bool(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def main():
    with TRIALS_CSV.open(newline="") as f:
        trials = list(csv.DictReader(f))

    with DETAIL_CSV.open(newline="") as f:
        details = list(csv.DictReader(f))

    # The injection schedule gives each event's labeled arrival time.
    trial_lookup = {}
    for row in trials:
        key = (
            row["trial"],
            row["recording_id"],
            round(as_float(row["target_snr_db"]), 6),
        )
        trial_lookup[key] = row

    output_rows = []

    for row in details:
        snr = as_float(row["target_snr_db"])
        if abs(snr - TARGET_SNR_DB) > 1e-6:
            continue

        key = (row["trial"], row["recording_id"], round(snr, 6))
        trial = trial_lookup.get(key)
        if trial is None:
            raise ValueError(f"No matching injection-trial row for {key}")

        event_duration_s = as_float(trial["event_duration_s"])
        arrival_s = as_float(trial["arrival_s"])
        event_start = DAY_START_UTC + timedelta(seconds=arrival_s)
        event_end = event_start + timedelta(seconds=event_duration_s)

        baseline_pct = as_float(row["baseline_coverage_pct"])
        injected_pct = as_float(row["injected_coverage_pct"])

        baseline_recovered_s = event_duration_s * baseline_pct / 100.0
        injected_recovered_s = event_duration_s * injected_pct / 100.0

        output_rows.append({
            "method": row["method"],
            "on": row["on"],
            "off": row["off"],
            "target_snr_db": snr,
            "trial": row["trial"],
            "recording_id": row["recording_id"],
            "event_type": row["event_type"],
            "event_start_utc": event_start.isoformat().replace("+00:00", "Z"),
            "event_end_utc_exclusive": event_end.isoformat().replace("+00:00", "Z"),
            "event_duration_s": event_duration_s,
            "baseline_hit": row["baseline_hit"],
            "injected_hit": row["injected_hit"],
            "new_hit": row["new_hit"],
            "baseline_coverage_pct": baseline_pct,
            "baseline_recovered_duration_s": baseline_recovered_s,
            "injected_coverage_pct": injected_pct,
            "injected_recovered_duration_s": injected_recovered_s,
            "added_recovered_duration_s": injected_recovered_s - baseline_recovered_s,
        })

    if not output_rows:
        raise ValueError(f"No rows found at target SNR {TARGET_SNR_DB} dB")

    fieldnames = list(output_rows[0])
    with OUTPUT_CSV.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    # Show every event's labeled duration and detector-covered duration,
    # grouped by threshold pair.
    settings = sorted({
        (float(row["on"]), float(row["off"]))
        for row in output_rows
    })

    for on, off in settings:
        print(f"\nON={on:.3f}, OFF={off:.3f}")
        matching = [
            row for row in output_rows
            if abs(float(row["on"]) - on) < 1e-9
            and abs(float(row["off"]) - off) < 1e-9
        ]
        for row in sorted(matching, key=lambda x: int(x["trial"])):
            print(
                f"  trial={row['trial']} "
                f"{row['event_type']} {row['recording_id']}: "
                f"event={float(row['event_duration_s']):.2f}s, "
                f"baseline covered="
                f"{float(row['baseline_recovered_duration_s']):.2f}s, "
                f"injected covered="
                f"{float(row['injected_recovered_duration_s']):.2f}s, "
                f"added="
                f"{float(row['added_recovered_duration_s']):.2f}s, "
                f"new_hit={row['new_hit']}"
            )

    print(f"\nDetailed CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()