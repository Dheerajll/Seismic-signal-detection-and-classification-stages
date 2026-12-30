from datetime import timedelta
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

blocks = load_blocks()

windows = [
    (
        "2020-07-06T00:00:00Z",
        "../stage_zero/response/cal_block_5/kkn_20200706.mseed",
    ),
    (
        "2020-12-07T00:00:00Z",
        "../stage_zero/response/cal_block_7/kkn_20201207.mseed",
    ),
]
band_powers = {}
windows.extend([
    (
        "2020-07-06T01:00:00Z",
        "../stage_zero/response/cal_block_5/kkn_20200706.mseed",
    ),
    (
        "2020-12-07T01:00:00Z",
        "../stage_zero/response/cal_block_7/kkn_20201207.mseed",
    ),
])
for timestamp, filepath in windows:
    start = utc(timestamp)
    end = start + timedelta(minutes=30)

    trace = load_calibration_window(
        filepath=Path(filepath),
        channel_id="NK.KKN..BHZ",
        start=start,
        end=end,
        blocks=blocks,
        expected_rate=50.0,
    )

    x = trace.data.astype(float)
    x -= x.mean()

    f, psd = welch(
        x,
        fs=50,
        nperseg=20000,
        noverlap=10000,
    )
    df = f[1] - f[0]

    bands = [(10, 15), (15, 20)]

    band_powers[timestamp] = {}

    for low, high in bands:
        mask = (f >= low) & (f < high)
        power = np.sum(psd[mask]) * df

        band_powers[timestamp][(low, high)] = power

        print(f"{timestamp} | {low}–{high} Hz | {power:.3f} counts²")

    plt.loglog(f[1:], psd[1:], label=timestamp)
    print(timestamp, trace.id, trace.stats.npts)

for hour in ["00", "01"]:
    july = band_powers[f"2020-07-06T{hour}:00:00Z"]
    december = band_powers[f"2020-12-07T{hour}:00:00Z"]

    for band in [(10, 15), (15, 20)]:
        ratio = december[band] / july[band]
        print(f"{hour}:00 UTC | {band} Hz | December/July = {ratio:.2f}x")

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (counts²/Hz)")
plt.title("July vs December calibration PSD — BHZ")
plt.legend()
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.show()