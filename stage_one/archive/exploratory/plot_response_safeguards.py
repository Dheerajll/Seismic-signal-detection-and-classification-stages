from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from obspy import read_inventory, UTCDateTime

from test_time_protection import utc, load_blocks
from guarded_waveform_loader import load_calibration_window

blocks = load_blocks()

filepath = Path("../stage_zero/response/cal_block_5/kkn_20200706.mseed")

inv = read_inventory(
    "../stage_zero/response/kkn_all_response_epochs.xml"
)

fig, axes = plt.subplots(2, 1, figsize=(9, 8))

# Previously examined calibration windows
for hour in ["00", "01"]:
    start = utc(f"2020-07-06T{hour}:00:00Z")
    end = utc(f"2020-07-06T{hour}:30:00Z")

    trace = load_calibration_window(
        filepath=filepath,
        channel_id="NK.KKN..BHZ",
        start=start,
        end=end,
        blocks=blocks,
    )

    x = trace.data.astype(float)
    x -= x.mean()

    f, psd = welch(
        x, fs=50, nperseg=20000, noverlap=10000
    )

    axes[0].loglog(f[1:], psd[1:], label=f"{hour}:00 UTC")

response = inv.get_response(
    "NK.KKN..BHZ", UTCDateTime("2020-07-06T00:00:00Z")
)

f = np.geomspace(0.0025, 20, 500)
h = response.get_evalresp_response_for_frequencies(f, output="VEL")
h_ref = response.get_evalresp_response_for_frequencies(
    np.array([0.05]), output="VEL"
)[0]


axes[1].loglog(f, abs(h_ref) / abs(h))
# Illustrative corners only
f1, f2, f3, f4 = 0.005, 0.02, 5, 10

weight = np.zeros_like(f)

low = (f >= f1) & (f < f2)
weight[low] = 0.5 * (
    1 - np.cos(np.pi * (f[low] - f1) / (f2 - f1))
)

weight[(f >= f2) & (f <= f3)] = 1

high = (f > f3) & (f <= f4)
weight[high] = 0.5 * (
    1 + np.cos(np.pi * (f[high] - f3) / (f4 - f3))
)

effective_gain = weight * abs(h_ref) / abs(h)
# Alternative illustrative filter
weight_b = weight.copy()

# Retain frequencies through 10 Hz
weight_b[(f >= 5) & (f <= 10)] = 1

# Taper from 10 to 15 Hz
transition = (f > 10) & (f < 15)
weight_b[transition] = 0.5 * (
    1 + np.cos(np.pi * (f[transition] - 10) / 5)
)

weight_b[f >= 15] = 0

gain_b = weight_b * abs(h_ref) / abs(h)

axes[1].loglog(
    f,
    np.where(gain_b > 0, gain_b, np.nan),
    label="Filter B: 10–15 Hz taper",
)
axes[1].legend()

for target in [0.005, 0.01, 0.02, 0.05, 1, 5, 7.5, 10]:
    i = np.argmin(abs(f - target))

    print(
        f"{f[i]:.4f} Hz | "
        f"inverse={abs(h_ref) / abs(h[i]):.3f} | "
        f"weight={weight[i]:.3f} | "
        f"effective={effective_gain[i]:.3f} |"
        f"power retained={100 * weight[i]**2:.2f}%"
    )

axes[1].loglog(
    f,
    np.where(effective_gain > 0, effective_gain, np.nan),
    label="With illustrative pre-filter",
)
axes[1].legend()
axes[0].set_ylabel("PSD (counts²/Hz)")
axes[0].set_title("Raw calibration PSD")
axes[0].legend()

axes[1].set_ylabel("Relative inverse gain")
axes[1].set_title("BHZ inverse response")

for ax in axes:
    ax.set_xlabel("Frequency (Hz)")
    ax.grid(True, which="both", alpha=0.3)

plt.tight_layout()
plt.show()