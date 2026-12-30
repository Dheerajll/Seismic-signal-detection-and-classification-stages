from datetime import timedelta
from pathlib import Path
import numpy as np
from obspy import read, UTCDateTime
from test_time_protection import check_window


def load_calibration_window(
    filepath,
    channel_id,
    start,
    end,
    blocks,
    padding_s=0,
    expected_rate=50.0,
):
    # Check the full interval before reading anything.
    check_window(
        start, end, "calibrate", blocks, padding_s=padding_s
    )

    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(path)

    padding = timedelta(seconds=padding_s)
    t0 = UTCDateTime(start - padding)
    t1 = UTCDateTime(end + padding)

    # ObsPy's end time is inclusive. Exclude the boundary.
    stream = read(
        str(path),
        starttime=t0,
        endtime=t1 - 0.000001,
        nearest_sample=False,
    )

    stream = stream.select(id=channel_id)

    if len(stream) != 1:
        raise ValueError(
            "Expected one continuous trace for the requested channel"
        )

    trace = stream[0]

    if np.ma.is_masked(trace.data):
        raise ValueError("Trace contains masked samples")

    if abs(trace.stats.sampling_rate - expected_rate) > 1e-6:
        raise ValueError("Unexpected sample rate")

    # Require coverage of the requested interval within one sample.
    dt = trace.stats.delta
    duration = t1 - t0
    expected_npts = round(duration / dt)

    if abs(duration - expected_npts * dt) > 1e-6:
        raise ValueError("Window duration must align with sample grid")
    
    if abs(trace.stats.starttime - t0) > 1e-6:
        raise ValueError("Missing samples at window start")

    if t1 - trace.stats.endtime > dt + 1e-6:
        raise ValueError("Missing samples at window end")

    if trace.stats.npts != expected_npts:
        raise ValueError("Unexpected sample count")
    
    return trace