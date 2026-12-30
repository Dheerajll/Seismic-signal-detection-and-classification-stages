from pathlib import Path
from datetime import timedelta
from obspy import read_inventory, UTCDateTime

from test_time_protection import load_blocks

blocks = load_blocks()
inv = read_inventory(
    Path("../stage_zero/response/kkn_all_response_epochs.xml")
)

dates = sorted(
    start for role, start, end in blocks
    if role == "calibration"
)

for day in dates:
    start = UTCDateTime(day)
    end = start + 90 * 60

    selected = inv.select(
        network="NK", station="KKN",
        location="", channel="BHZ", time=start,
    )

    channels = [
        ch for net in selected
        for sta in net
        for ch in sta
        if ch.end_date is None or ch.end_date >= end
    ]

    if len(channels) != 1:
        print(day.date(), "CHECK: ambiguous or missing epoch")
        continue

    ch = channels[0]
    sensitivity = (
        ch.response.instrument_sensitivity
        if ch.response else None
    )

    print(
        day.date(),
        "| epoch:", ch.start_date,
        "| rate:", ch.sample_rate,
        "| sensitivity:", sensitivity.value if sensitivity else None,
    )