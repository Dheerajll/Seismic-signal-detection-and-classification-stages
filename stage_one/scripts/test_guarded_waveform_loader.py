import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_time_protection import utc
from guarded_waveform_loader import load_calibration_window
import numpy as np
from obspy import Stream, Trace, UTCDateTime

class GuardedLoaderTests(unittest.TestCase):

    @patch("guarded_waveform_loader.read")
    def test_report_only_padding_rejected(self, mock_read):

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
            ("report_only", utc("2022-01-01T01:00:00Z"),
                            utc("2022-01-01T02:00:00Z")),
        ]

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            with self.assertRaisesRegex(
                ValueError, "Calibration scope violation"
            ):
                load_calibration_window(
                    filepath=filepath,
                    channel_id="NK.KKN..BHZ",
                    start=utc("2022-01-01T00:50:00Z"),
                    end=utc("2022-01-01T01:00:00Z"),
                    blocks=blocks,
                    padding_s=30,
                )

        mock_read.assert_not_called()

    @patch("guarded_waveform_loader.read")
    def test_calibration_window_allowed(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        # Create a synthetic 1-second trace at 50 Hz.
        trace = Trace(
            data=np.zeros(50, dtype=np.float64),
            header={
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channel": "BHZ",
                "starttime": UTCDateTime(start),
                "sampling_rate": 50.0,
            },
        )

        mock_read.return_value = Stream([trace])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            result = load_calibration_window(
                filepath=filepath,
                channel_id="NK.KKN..BHZ",
                start=start,
                end=end,
                blocks=blocks,
            )

        mock_read.assert_called_once()
        self.assertEqual(result.id, "NK.KKN..BHZ")
        self.assertEqual(result.stats.npts, 50)

    @patch("guarded_waveform_loader.read")
    def test_wrong_sample_rate_rejected(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        trace = Trace(
            data=np.zeros(40, dtype=np.float64),
            header={
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channel": "BHZ",
                "starttime": UTCDateTime(start),
                "sampling_rate": 40.0,
            },
        )

        mock_read.return_value = Stream([trace])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            with self.assertRaisesRegex(
                ValueError, "Unexpected sample rate"
            ):
                load_calibration_window(
                    filepath=filepath,
                    channel_id="NK.KKN..BHZ",
                    start=start,
                    end=end,
                    blocks=blocks,
                )

        mock_read.assert_called_once()

    @patch("guarded_waveform_loader.read")
    def test_padded_read_interval(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        trace = Trace(
            data=np.zeros(150, dtype=np.float64),
            header={
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channel": "BHZ",
                "starttime": UTCDateTime(start) - 1,
                "sampling_rate": 50.0,
            },
        )

        mock_read.return_value = Stream([trace])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            load_calibration_window(
                filepath=filepath,
                channel_id="NK.KKN..BHZ",
                start=start,
                end=end,
                blocks=blocks,
                padding_s=1,
            )

        args, kwargs = mock_read.call_args

        self.assertEqual(kwargs["starttime"], UTCDateTime(start) - 1)
        self.assertAlmostEqual(
            kwargs["endtime"] - UTCDateTime(end),
            0.999999,
            places=6,
        )
    @patch("guarded_waveform_loader.read")
    def test_incomplete_window_rejected(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        trace = Trace(
            data=np.zeros(25, dtype=np.float64),
            header={
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channel": "BHZ",
                "starttime": UTCDateTime(start),
                "sampling_rate": 50.0,
            },
        )

        mock_read.return_value = Stream([trace])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            with self.assertRaisesRegex(
                ValueError, "Missing samples at window end"
            ):
                load_calibration_window(
                    filepath=filepath,
                    channel_id="NK.KKN..BHZ",
                    start=start,
                    end=end,
                    blocks=blocks,
                )

    @patch("guarded_waveform_loader.read")
    def test_missing_first_sample_rejected(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        # At 50 Hz, one sample spans 0.02 seconds.
        trace = Trace(
            data=np.zeros(49, dtype=np.float64),
            header={
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channel": "BHZ",
                "starttime": UTCDateTime(start) + 0.02,
                "sampling_rate": 50.0,
            },
        )

        mock_read.return_value = Stream([trace])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            with self.assertRaisesRegex(
                ValueError, "Missing samples at window start"
            ):
                load_calibration_window(
                    filepath=filepath,
                    channel_id="NK.KKN..BHZ",
                    start=start,
                    end=end,
                    blocks=blocks,
                )
    @patch("guarded_waveform_loader.read")
    def test_masked_sample_rejected(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        data = np.ma.array(np.zeros(50, dtype=np.float64))
        data[25] = np.ma.masked

        trace = Trace(
            data=data,
            header={
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channel": "BHZ",
                "starttime": UTCDateTime(start),
                "sampling_rate": 50.0,
            },
        )

        mock_read.return_value = Stream([trace])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            with self.assertRaisesRegex(
                ValueError, "Trace contains masked samples"
            ):
                load_calibration_window(
                    filepath=filepath,
                    channel_id="NK.KKN..BHZ",
                    start=start,
                    end=end,
                    blocks=blocks,
                )
    @patch("guarded_waveform_loader.read")
    def test_split_trace_rejected(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        header = {
            "network": "NK",
            "station": "KKN",
            "location": "",
            "channel": "BHZ",
            "starttime": UTCDateTime(start),
            "sampling_rate": 50.0,
        }

        first = Trace(data=np.zeros(24), header=header)

        second = Trace(
            data=np.zeros(25),
            header={
                **header,
                "starttime": UTCDateTime(start) + 0.5,
            },
        )

        mock_read.return_value = Stream([first, second])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            with self.assertRaisesRegex(
                ValueError, "Expected one continuous trace"
            ):
                load_calibration_window(
                    filepath=filepath,
                    channel_id="NK.KKN..BHZ",
                    start=start,
                    end=end,
                    blocks=blocks,
                )
    @patch("guarded_waveform_loader.read")
    def test_off_grid_duration_rejected(self, mock_read):
        start = utc("2022-01-01T00:10:00Z")
        end = utc("2022-01-01T00:10:01.010000Z")

        blocks = [
            ("calibration", utc("2022-01-01T00:00:00Z"),
                            utc("2022-01-01T01:00:00Z")),
        ]

        trace = Trace(
            data=np.zeros(51),
            header={
                "network": "NK",
                "station": "KKN",
                "location": "",
                "channel": "BHZ",
                "starttime": UTCDateTime(start),
                "sampling_rate": 50.0,
            },
        )

        mock_read.return_value = Stream([trace])

        with TemporaryDirectory() as tmp:
            filepath = Path(tmp) / "synthetic.mseed"
            filepath.touch()

            with self.assertRaisesRegex(
                ValueError, "Window duration must align with sample grid"
            ):
                load_calibration_window(
                    filepath=filepath,
                    channel_id="NK.KKN..BHZ",
                    start=start,
                    end=end,
                    blocks=blocks,
                )
if __name__ == "__main__":
    unittest.main(verbosity=2)