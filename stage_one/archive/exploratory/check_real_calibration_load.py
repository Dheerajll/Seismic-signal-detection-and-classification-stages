from pathlib import Path

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window


blocks = load_blocks()

filepath = Path(
    "../stage_zero/response/cal_block_5/kkn_20200706.mseed"
)

from datetime import timedelta

for timestamp in [
    "2020-07-06T00:00:00Z",
    "2020-07-06T01:00:00Z",
]:
    start = utc(timestamp)
    end = start + timedelta(minutes=1)

    for channel in ["BHZ", "BHN", "BHE"]:
        trace = load_calibration_window(
            filepath=filepath,
            channel_id=f"NK.KKN..{channel}",
            start=start,
            end=end,
            blocks=blocks,
            padding_s=0,
            expected_rate=50.0,
        )

        print(
            timestamp,
            trace.id,
            trace.stats.sampling_rate,
            trace.stats.npts,
        )