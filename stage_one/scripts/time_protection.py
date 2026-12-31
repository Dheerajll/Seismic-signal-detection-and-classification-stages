import csv
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path


def utc(text):
    dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("UTC offset required")
    return dt.astimezone(timezone.utc)


# Conservative cutoff for training and calibration.
CUTOFF = utc("2026-07-20T00:00:00Z")


def load_blocks():
    path = Path("../stage_zero/outputs/joint_checks/current/consolidated/blocks_summary.csv")

    with path.open() as f:
        return [
            (
                row["partition"],
                utc(row["start_utc"] + "T00:00:00Z"),
                utc(row["end_utc_exclusive"] + "T00:00:00Z"),
            )
            for row in csv.DictReader(f)
        ]


def check_window(start, end, purpose, blocks, padding_s=0):
    if padding_s < 0 or end <= start:
        raise ValueError("Invalid window")

    start -= timedelta(seconds=padding_s)
    end += timedelta(seconds=padding_s)

    if end > CUTOFF:
        raise ValueError("Embargo violation")

    overlapping = [
        role for role, a, b in blocks
        if start < b and end > a
    ]

    if purpose == "train":
        if overlapping:
            raise ValueError("Held-out block violation")

    elif purpose == "calibrate":
        inside_calibration = any(
            role == "calibration" and a <= start and end <= b
            for role, a, b in blocks
        )
        if not inside_calibration or "report_only" in overlapping:
            raise ValueError("Calibration scope violation")

    else:
        raise ValueError("Unknown purpose")


class TimeProtectionTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.blocks = load_blocks()

    def test_training_outside_held_out(self):
        check_window(
            utc("2021-06-01T12:00:00Z"),
            utc("2021-06-01T12:01:00Z"),
            "train", self.blocks
        )

    def test_calibration_block_allowed_for_calibration(self):
        check_window(
            utc("2022-10-11T12:00:00Z"),
            utc("2022-10-11T12:01:00Z"),
            "calibrate", self.blocks
        )

    def test_calibration_block_rejected_for_training(self):
        with self.assertRaises(ValueError):
            check_window(
                utc("2022-10-11T12:00:00Z"),
                utc("2022-10-11T12:01:00Z"),
                "train", self.blocks
            )

    def test_report_only_rejected_for_calibration(self):
        with self.assertRaises(ValueError):
            check_window(
                utc("2023-03-21T12:00:00Z"),
                utc("2023-03-21T12:01:00Z"),
                "calibrate", self.blocks
            )

    def test_embargo_rejected(self):
        with self.assertRaises(ValueError):
            check_window(
                utc("2026-07-21T12:00:00Z"),
                utc("2026-07-21T12:01:00Z"),
                "train", self.blocks
            )

    def test_boundary_crossing_rejected(self):
        with self.assertRaises(ValueError):
            check_window(
                utc("2026-07-19T23:59:59Z"),
                utc("2026-07-20T00:00:01Z"),
                "train", self.blocks
            )

    def test_padding_crossing_rejected(self):
        with self.assertRaises(ValueError):
            check_window(
                utc("2026-07-19T23:59:50Z"),
                utc("2026-07-20T00:00:00Z"),
                "train", self.blocks, padding_s=1
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)