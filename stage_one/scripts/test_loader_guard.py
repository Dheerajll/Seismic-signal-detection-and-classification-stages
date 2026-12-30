import unittest
from datetime import timedelta
from unittest.mock import Mock
from test_time_protection import utc, check_window


def load_calibration_window(start, end, blocks, reader, padding_s=0):
    check_window(start, end, "calibrate", blocks, padding_s)

    padding = timedelta(seconds=padding_s)
    return reader(start - padding, end + padding)


class LoaderGuardTests(unittest.TestCase):

    def test_padding_blocks_read(self):
        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
            ("report_only", utc("2022-01-01T01:00:00Z"),
                            utc("2022-01-01T02:00:00Z")),
        ]
        reader = Mock()

        with self.assertRaises(ValueError):
            load_calibration_window(
                utc("2022-01-01T00:50:00Z"),
                utc("2022-01-01T01:00:00Z"),
                blocks, reader, padding_s=30
            )

        reader.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)